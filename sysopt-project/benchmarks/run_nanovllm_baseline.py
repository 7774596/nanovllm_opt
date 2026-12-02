"""Run the pinned nano-vLLM engine and time its original step boundaries."""

import atexit
import contextlib
import cProfile
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from common import (
    BASELINE, NANO_SOURCE, SEED, TEMPERATURE, MemorySampler, arguments,
    perf_window, read_workload, report_run, save_rounds, settings, write_json,
)


def profiled_model_runner(config, rank, event):
    import torch.distributed as dist
    from nanovllm.engine.model_runner import ModelRunner

    def start(self, name):
        dist.barrier()
        if self.rank:
            self.phase1_profile = cProfile.Profile()
            self.phase1_profile.enable()

    def stop(self, name):
        if self.rank:
            self.phase1_profile.disable()
            path = Path(os.environ["PHASE1_CPROFILE"]) / f"rank{self.rank}_{name}.prof"
            self.phase1_profile.dump_stats(str(path))
        dist.barrier()

    ModelRunner.phase1_start_profile = start
    ModelRunner.phase1_stop_profile = stop
    return ModelRunner(config, rank, event)


class StepTimer:
    def __init__(self, engine, eager, nvtx):
        self.steps = []
        self.current = None
        self.step = engine.step
        self.eager = eager
        self.nvtx = nvtx
        self.graph_sizes = getattr(engine.model_runner, "graph_bs", ())
        self.schedule = engine.scheduler.schedule
        engine.scheduler.schedule = self.timed_schedule
        engine.model_runner.call = self.wrap(engine.model_runner.call, "model_runner")
        engine.scheduler.postprocess = self.wrap(engine.scheduler.postprocess, "postprocess")

    def timed_schedule(self):
        start = perf_counter()
        seqs, prefill = self.schedule()
        self.current["schedule"] = perf_counter() - start
        count = len(seqs)
        graph_size = (next(size for size in self.graph_sizes if size >= count)
                      if not (prefill or self.eager or count > 512) else None)
        self.current.update(
            phase="prefill" if prefill else "decode",
            prefill_tokens=sum(seq.num_scheduled_tokens for seq in seqs) if prefill else 0,
            decode_tokens=count if not prefill else 0,
            prefill_cached_tokens=sum(seq.num_cached_tokens for seq in seqs) if prefill else 0,
            sequences=count,
            context_tokens=sum(map(len, seqs)) if not prefill else None,
            graph_batch_size=graph_size,
        )
        return seqs, prefill

    def wrap(self, original, name):
        def timed(*args):
            if self.current is None:
                return original(*args)
            start = perf_counter()
            output = original(*args)
            self.current[name] = perf_counter() - start
            return output
        return timed

    def run(self):
        self.current = {}
        with self.nvtx("nano_step"):
            start = perf_counter()
            output, _ = self.step()
            self.current["seconds"] = perf_counter() - start
        self.steps.append(self.current)
        self.current = None
        return output


@contextlib.contextmanager
def cuda_capture(torch, enabled):
    if not enabled:
        yield
        return
    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    try:
        with torch.cuda.nvtx.range("phase1_measurement"):
            yield
    finally:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())


def require_clean_baseline():
    commit = subprocess.check_output(["git", "-C", NANO_SOURCE, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", NANO_SOURCE, "status", "--porcelain"], text=True)
    if commit != BASELINE or dirty:
        raise RuntimeError(f"Expected clean nano-vLLM {BASELINE}, found {commit} and status {dirty!r}")
    sys.path.insert(0, str(NANO_SOURCE))


def main():
    parser = arguments(__doc__)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cprofile", type=Path)
    parser.add_argument("--nsys", action="store_true")
    args = parser.parse_args()
    require_clean_baseline()
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine import llm_engine

    requests, workload_hash = read_workload(args.workload, args.limit)
    metadata = settings(args, "nano-vllm", workload_hash, commit=BASELINE,
                        enforce_eager=args.eager, limit=args.limit,
                        nsys=args.nsys, cprofile=bool(args.cprofile),
                        max_num_seqs=512, max_num_batched_tokens=16384, prefix_block_size=256)
    write_json(args.output / "metadata.json", metadata)
    if args.tp == 2 and (args.nsys or args.cprofile):
        os.environ.setdefault("NCCL_DEBUG", "INFO")
        os.environ.setdefault("NCCL_DEBUG_SUBSYS", "INIT,GRAPH,P2P")
        os.environ.setdefault("NCCL_DEBUG_FILE", str(args.output.resolve() / "nccl.%p.log"))
    if args.cprofile:
        args.cprofile.mkdir(parents=True, exist_ok=True)
        os.environ["PHASE1_CPROFILE"] = str(args.cprofile.resolve())
        llm_engine.ModelRunner = profiled_model_runner
    torch.manual_seed(SEED)
    engine = LLM(args.model, tensor_parallel_size=args.tp, enforce_eager=args.eager,
                 max_model_len=4096, gpu_memory_utilization=0.9)
    atexit.unregister(engine.exit)
    try:
        assert engine.model_runner.config.hf_config.dtype == torch.bfloat16
        metadata["kv_cache_blocks"] = engine.model_runner.config.num_kvcache_blocks
        parameters = {param.data_ptr(): param for param in engine.model_runner.model.parameters()}
        metadata["model_parameter_count_unique"] = sum(param.numel() for param in parameters.values())
        metadata["model_parameter_bytes_rank0"] = sum(
            param.numel() * param.element_size() for param in parameters.values()
        )
        write_json(args.output / "metadata.json", metadata)
        nvtx = torch.cuda.nvtx.range if args.nsys else lambda _: contextlib.nullcontext()
        timer = StepTimer(engine, args.eager, nvtx)
        params = [SamplingParams(temperature=TEMPERATURE, ignore_eos=True,
                                 max_tokens=req["max_tokens"]) for req in requests]
        cache = engine.scheduler.block_manager
        timed_runs = []
        for i in range(-args.warmups, args.runs):
            assert engine.is_finished() and not cache.used_block_ids
            cache.hash_to_block_id.clear()
            torch.manual_seed(SEED)
            torch.cuda.reset_peak_memory_stats()
            timer.steps = []
            outputs = {}
            name = f"warmup_{i + args.warmups + 1}" if i < 0 else f"run_{i + 1}"
            profiler = cProfile.Profile() if args.cprofile and i >= 0 else contextlib.nullcontext()
            child_profile = args.cprofile and i >= 0 and args.tp > 1
            if child_profile:
                engine.model_runner.call("phase1_start_profile", name)
            with MemorySampler(metadata["gpus"]) as memory:
                with perf_window() if i >= 0 else contextlib.nullcontext():
                    with cuda_capture(torch, args.nsys and i >= 0), profiler:
                        start = perf_counter()
                        for request, sp in zip(requests, params):
                            engine.add_request(request["prompt_token_ids"], sp)
                        enqueue_s = perf_counter() - start
                        while not engine.is_finished():
                            outputs.update(timer.run())
                        elapsed = perf_counter() - start
            if child_profile:
                engine.model_runner.call("phase1_stop_profile", name)
            result = report_run(requests, elapsed, timer.steps, memory.peak(),
                                [len(outputs[key]) for key in sorted(outputs)])
            result.update(
                enqueue_s=enqueue_s, nvml_samples=memory.samples,
                rank0_peak_pytorch_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                rank0_peak_pytorch_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            )
            write_json(args.output / f"{name}.json", result)
            if i >= 0:
                timed_runs.append(result)
                save_rounds(args.output, metadata, timed_runs)
                if args.cprofile:
                    profiler.dump_stats(str(args.cprofile / f"rank0_{name}.prof"))
            print(f"{args.workload.stem} {name}: {elapsed:.3f}s, "
                  f"{result['output_tok_s']:.1f} generated tok/s", flush=True)
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
