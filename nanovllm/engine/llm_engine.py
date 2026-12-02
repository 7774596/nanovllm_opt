import atexit
from contextlib import contextmanager
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.allow_greedy = config.opt_greedy_sampler
        self.overlap_enabled = config.opt_async_overlap and config.tensor_parallel_size == 1
        self.batch_open = False
        self.pending_decode = None
        self.overlapped_steps = 0
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if sampling_params.temperature == 0 and not self.allow_greedy:
            raise ValueError("temperature=0 requires opt_greedy_sampler")
        if self.pending_decode is not None:
            raise RuntimeError("Finish the queued decode before adding requests")
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        if self.pending_decode is not None:
            assert not is_prefill and seqs == self.pending_decode
            token_ids = self.model_runner.read_decode(1, len(seqs))
            self.pending_decode = None
        elif (self.overlap_enabled and self.batch_open and not is_prefill
              and self.scheduler.can_overlap_decode(seqs)):
            previous = self.model_runner.submit_decode(seqs, 0)
            self.model_runner.submit_decode(seqs, 1, ahead=1, previous=previous)
            self.pending_decode = seqs
            self.overlapped_steps += 1
            token_ids = self.model_runner.read_decode(0, len(seqs))
        else:
            token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    @contextmanager
    def decode_pipeline(self):
        """Allow one lookahead in a closed batch whose admission is complete."""
        old = self.batch_open
        self.batch_open = True
        try:
            yield
        finally:
            self.batch_open = old

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        with self.decode_pipeline():
            while not self.is_finished():
                t = perf_counter()
                output, num_tokens = self.step()
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
                for seq_id, token_ids in output:
                    outputs[seq_id] = token_ids
                    pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
