"""CPU invariants and guarded GPU parity checks for the Phase 2A branch."""

import argparse
import atexit
from collections import Counter
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import sys
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.getenv("SYSOPT_ENGINE_REPO", "/data/sza/nanovllm/src/nano-vllm"))
sys.path[:0] = [str(SOURCE), str(ROOT / "benchmarks")]
from common import write_json
from run_phase2a_ablation import STAGES
from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.topology import cpu_list
from nanovllm.engine.tp_ipc import capacity, read_frame, write_frame
from nanovllm import LLM, SamplingParams


FLAGS = [field.name for field in fields(Config) if field.name.startswith("opt_")]
QWEN = os.getenv("SYSOPT_QWEN_MODEL", "/data/sza/model/Qwen3-0.6B")
LLAMA = os.getenv("SYSOPT_LLAMA_MODEL", "/data/sza/model/Meta-Llama-3.1-8B")
WORKLOADS = ("W1_shared_prefix", "W2_mixed_varlen", "W3_long_decode")


def workload(name):
    directory = ROOT / "workloads"
    if name.endswith("_llama8b"):
        directory /= "llama"
    return json.loads((directory / f"{name}.json").read_text())


def scheduler(prefix=False, fast=False):
    return Scheduler(SimpleNamespace(
        max_num_seqs=512, max_num_batched_tokens=16384, eos=74, kvcache_block_size=256,
        num_kvcache_blocks=2200, opt_prefix_aware_schedule=prefix, opt_fast_block_manager=fast,
    ))


class CpuTests(unittest.TestCase):
    def test_all_flags_are_opt_in(self):
        self.assertTrue(set().union(*STAGES.values()) <= set(FLAGS))
        self.assertTrue(all(field.default is False for field in fields(Config) if field.name in FLAGS))

    def test_prefill_dedup_and_invariants(self):
        for prefix, fast, expected in ((False, False, 32222), (False, True, 32222),
                                       (True, False, 22494), (True, True, 22494)):
            with self.subTest(prefix=prefix, fast=fast):
                schedule = scheduler(prefix, fast)
                for row in workload(WORKLOADS[0]):
                    schedule.add(Sequence(row["prompt_token_ids"], SamplingParams(max_tokens=4, ignore_eos=True)))
                prefill = 0
                while not schedule.is_finished():
                    seqs, is_prefill = schedule.schedule()
                    if is_prefill:
                        prefill += sum(seq.num_scheduled_tokens for seq in seqs)
                    schedule.postprocess(seqs, [71] * len(seqs), is_prefill)
                    manager = schedule.block_manager
                    free = list(manager.free_block_ids)
                    self.assertEqual(len(free), len(set(free)))
                    refs = Counter(block_id for seq in list(schedule.running) + list(schedule.waiting)
                                   for block_id in seq.block_table)
                    self.assertEqual(set(refs), manager.used_block_ids)
                    self.assertEqual(set(free) | set(refs), set(range(len(manager.blocks))))
                    self.assertFalse(set(free) & set(refs))
                    for i, n in refs.items():
                        self.assertEqual(manager.blocks[i].ref_count, n)
                self.assertEqual(prefill, expected)

    def test_resurrection_reuses_rolling_hashes(self):
        manager = BlockManager(32, 256, fast=True)
        tokens = list(range(512)) + [7, 9]
        first = Sequence(tokens)
        manager.allocate(first, manager.can_allocate(first))
        first.num_scheduled_tokens = len(tokens)
        manager.hash_blocks(first)
        manager.deallocate(first)
        second = Sequence(tokens)
        self.assertEqual(manager.can_allocate(second), 2)
        with patch.object(manager, "compute_hash", side_effect=AssertionError("rolling hash recomputed")):
            manager.allocate(second, 2)
        self.assertEqual(second.num_cached_tokens, 512)
        self.assertEqual(second.block_table[:2], [0, 1])
        manager.deallocate(second)

    def test_eos_and_lookahead_guards(self):
        schedule = scheduler()
        eos_request = Sequence([8, 9], SamplingParams(max_tokens=3, ignore_eos=False))
        fixed_request = Sequence([8, 9], SamplingParams(max_tokens=3, ignore_eos=True))
        for seq in (eos_request, fixed_request):
            schedule.add(seq)
        seqs, prefill = schedule.schedule()
        schedule.postprocess(seqs, [74, 74], prefill)
        self.assertTrue(eos_request.is_finished)
        self.assertFalse(fixed_request.is_finished)
        seqs, prefill = schedule.schedule()
        self.assertTrue(schedule.can_overlap_decode(seqs))
        schedule.postprocess(seqs, [74], prefill)
        seqs, prefill = schedule.schedule()
        self.assertFalse(schedule.can_overlap_decode(seqs))
        schedule.postprocess(seqs, [74], prefill)
        self.assertEqual(fixed_request.completion_token_ids, [74, 74, 74])

    def test_tp_wire_frames(self):
        engine_config = SimpleNamespace(max_model_len=4096, kvcache_block_size=256, max_num_seqs=512,
                                        max_num_batched_tokens=16384)
        buf = bytearray(capacity(engine_config))
        first = Sequence(list(range(259)))
        first.num_cached_tokens, first.num_scheduled_tokens = 256, 3
        first.block_table = [5, 8]
        write_frame(buf, "run", ([first], True), 256)
        method, (prompts, prefill) = read_frame(buf)
        self.assertEqual((method, prefill), ("run", True))
        self.assertEqual(prompts[0][256:259], [256, 257, 258])
        self.assertEqual(prompts[0].block_table, [5, 8])
        second = Sequence([17, 22])
        second.block_table = [3]
        write_frame(buf, "run", ([first, second], False), 256)
        method, (frame, prefill) = read_frame(buf)
        self.assertEqual((method, prefill), ("run", False))
        self.assertEqual([col.tolist() for col in frame.columns(frame.packed)],
                         [[258, 22], [258, 1], [2050, 769], [259, 2], [[5, 8], [3, -1]]])
        del frame
        write_frame(buf, "exit", (), 256)
        self.assertEqual(read_frame(buf), ("exit", ()))

    def test_cpu_mask_and_nccl_nonpeer_policy(self):
        from nanovllm.layers.tp_reduce import configure_transport
        self.assertEqual(cpu_list("0-2,4,7-8\n"), {0, 1, 2, 4, 7, 8})
        with patch.dict(os.environ, {}, clear=True), patch("torch.cuda.can_device_access_peer", return_value=False):
            self.assertFalse(configure_transport(0, 2))
            self.assertEqual(os.environ["NCCL_PROTO"], "LL")
            self.assertEqual(os.environ["NCCL_ALGO"], "Ring")
        with patch.dict(os.environ, {}, clear=True), patch("torch.cuda.can_device_access_peer", return_value=True):
            self.assertTrue(configure_transport(1, 2))
            self.assertNotIn("NCCL_PROTO", os.environ)


def tokens_for(engine, requests, eos=None):
    if eos is not None:
        engine.scheduler.eos = eos
    engine.scheduler.block_manager.hash_to_block_id.clear()
    results = {}
    with engine.decode_pipeline():
        for prompt, params in requests:
            engine.add_request(prompt, params)
        while not engine.is_finished():
            completed, _ = engine.step()
            results.update(completed)
    return [results[key] for key in sorted(results)]


def qwen_parity(out, all_combinations):
    from nanovllm.engine import model_runner
    from nanovllm.layers.sampler import Sampler
    import torch

    batches = {
        name: [(row["prompt_token_ids"], SamplingParams(
            temperature=1e-4, max_tokens=12 + i % 3, ignore_eos=True,
        )) for i, row in enumerate(workload(name)[:8])]
        for name in WORKLOADS
    }
    greedy = lambda logits, _: logits.argmax(dim=-1)
    forward = lambda self, logits, temperatures: greedy(logits, temperatures)
    records, references = {}, {}
    cases = dict(STAGES)
    if all_combinations:
        cases.update({name: (name,) for name in FLAGS})
    affinity = os.sched_getaffinity(0)
    with patch.object(Sampler, "forward", forward), patch.object(model_runner, "graph_sample", greedy):
        for case, flags in cases.items():
            engine = LLM(QWEN, max_num_seqs=8, max_num_batched_tokens=2048,
                         gpu_memory_utilization=0.28, **dict.fromkeys(flags, True))
            atexit.unregister(engine.exit)
            try:
                results = {name: tokens_for(engine, requests) for name, requests in batches.items()}
                prompt = batches[WORKLOADS[1]][0][0]
                probe = results[WORKLOADS[1]][0]
                stop = next(i for i in range(1, 8) if probe[i] not in probe[:i])
                eos = probe[stop]
                eos_cases = [(prompt, SamplingParams(temperature=1e-4, max_tokens=9, ignore_eos=ignore))
                             for ignore in (False, True)]
                results["eos"] = tokens_for(engine, eos_cases, eos=eos)
                assert len(results["eos"][0]) == stop + 1 and len(results["eos"][1]) == 9
                overlaps = engine.overlapped_steps
                if "opt_async_overlap" in flags:
                    assert overlaps > 0
                if not references:
                    references = results
                mismatches = {
                    name: [i for i, (actual, ref) in enumerate(zip(value, references[name])) if actual != ref]
                    for name, value in results.items()
                }
                digest = hashlib.sha256(json.dumps(results).encode()).hexdigest()
                records[case] = {"mismatches": mismatches, "sha256": digest, "overlapped_pairs": overlaps}
                write_json(out, records)
                print(case, mismatches, overlaps, flush=True)
            finally:
                engine.exit()
                del engine
                torch.cuda.empty_cache()
                os.sched_setaffinity(0, affinity)
    assert not any(i for case in records.values() for i in case["mismatches"].values()), records


def llama_parity(out):
    import torch
    from transformers import AutoModelForCausalLM

    engine = LLM(LLAMA, enforce_eager=True, opt_greedy_sampler=True, max_num_batched_tokens=1024,
                 max_num_seqs=4, gpu_memory_utilization=0.32)
    atexit.unregister(engine.exit)
    runner = engine.model_runner
    observed = []
    sample = runner.sample

    def record(logits, temperatures, seqs):
        observed.append(logits.float().cpu())
        return sample(logits, temperatures, seqs)

    runner.sample = record
    prompts = [
        engine.tokenizer.encode("The capital city of France is"),
        workload("W2_llama8b")[0]["prompt_token_ids"],
        workload("W3_llama8b")[0]["prompt_token_ids"][:512],
    ]
    try:
        baseline = []
        for prompt in prompts:
            observed.clear()
            generated = tokens_for(engine, [(prompt, SamplingParams(temperature=0, max_tokens=4,
                                                                   ignore_eos=True))])[0]
            baseline.append((generated, torch.cat(observed)))
    finally:
        engine.exit()
        del engine, runner, sample
        torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(LLAMA, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                local_files_only=True).cuda().eval()
    results = []
    with torch.inference_mode():
        for prompt, (nano_tokens, nano_logits) in zip(prompts, baseline):
            ids = torch.tensor([prompt], device="cuda")
            cache, ref_tokens, diffs = None, [], []
            for i in range(len(nano_tokens)):
                output = model(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1)
                cache = output.past_key_values
                logits = output.logits[0, -1].float().cpu()
                diffs.append((logits - nano_logits[i]).abs().max().item())
                ref_tokens.append(logits.argmax().item())
                ids = torch.tensor([[nano_tokens[i]]], device="cuda")
            results.append({"prompt_len": len(prompt), "nano_token_ids": nano_tokens,
                            "hf_token_ids_on_same_context": ref_tokens, "max_abs_logit_diff": max(diffs),
                            "per_step_max_abs_logit_diff": diffs})
    write_json(out, results)
    print(results, flush=True)
    assert all(row["nano_token_ids"] == row["hf_token_ids_on_same_context"] for row in results)


def full_prefix_parity(out):
    from nanovllm.layers.sampler import Sampler
    import torch

    requests = [(row["prompt_token_ids"], SamplingParams(
        temperature=1e-4, max_tokens=row["max_tokens"], ignore_eos=True,
    )) for row in workload(WORKLOADS[0])]
    records = {}
    with patch.object(Sampler, "forward", lambda self, logits, temperatures: logits.argmax(dim=-1)):
        for prefix in (False, True):
            engine = LLM(QWEN, gpu_memory_utilization=0.28, max_num_seqs=128,
                         opt_prefix_aware_schedule=prefix, opt_fast_block_manager=prefix)
            atexit.unregister(engine.exit)
            try:
                records[prefix] = tokens_for(engine, requests)
            finally:
                engine.exit()
                del engine
                torch.cuda.empty_cache()
    count = sum(a != b for a, b in zip(records[False], records[True]))
    mismatches = [{
        "request": i, "first_difference": next(j for j, (x, y) in enumerate(zip(a, b)) if x != y),
        "baseline": a, "prefix_dedup": b,
    } for i, (a, b) in enumerate(zip(records[False], records[True])) if a != b]
    write_json(out, {"requests": len(requests), "mismatched_requests": count, "differences": mismatches})
    print(f"W1 full greedy parity: {len(requests) - count}/{len(requests)} request outputs", flush=True)
    assert count == 0


def prefix_diagnostic(out):
    import torch

    prior = json.loads((out.parent / "full_prefix.json").read_text())
    points = {
        (row["request"], row["first_difference"]): (
            row["baseline"][row["first_difference"]], row["prefix_dedup"][row["first_difference"]],
        ) for row in prior["differences"]
    }
    requests = [(row["prompt_token_ids"], SamplingParams(
        temperature=1e-4, max_tokens=row["max_tokens"], ignore_eos=True,
    )) for row in workload(WORKLOADS[0])]
    results = {}
    reference = None
    for name, flags in (("S0", {}), ("fast", {"opt_fast_block_manager": True}),
                        ("dedup", {"opt_prefix_aware_schedule": True})):
        engine = LLM(QWEN, gpu_memory_utilization=0.28, max_num_seqs=128, **flags)
        atexit.unregister(engine.exit)
        observed = []
        seq_origin = None

        def score(logits, temperatures, seqs):
            nonlocal seq_origin
            if seq_origin is None:
                seq_origin = min(seq.seq_id for seq in seqs)
            for i, seq in enumerate(seqs):
                point = seq.seq_id - seq_origin, seq.num_completion_tokens
                if point in points:
                    top = logits[i].float().topk(2).values.tolist()
                    selected = [float(logits[i, token]) for token in points[point]]
                    observed.append({"request": point[0], "token_index": point[1],
                                     "compared_token_ids": points[point], "logits": selected,
                                     "top2_values": top})
            return logits.argmax(dim=-1)

        engine.model_runner.sample = score
        try:
            values = tokens_for(engine, requests)
            if reference is None:
                reference = values
            results[name] = {"mismatched_indices": [i for i, (a, b) in enumerate(zip(reference, values)) if a != b],
                             "logit_samples": observed}
        finally:
            engine.exit()
            del engine
            torch.cuda.empty_cache()
    write_json(out, results)
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=("qwen", "llama", "full-prefix", "prefix-diagnostic"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ladder-only", action="store_true")
    args = parser.parse_args()
    if args.gpu:
        assert args.output and "PHASE1_GPU_METADATA" in os.environ
        if args.gpu == "qwen":
            qwen_parity(args.output, not args.ladder_only)
        elif args.gpu == "llama":
            llama_parity(args.output)
        elif args.gpu == "full-prefix":
            full_prefix_parity(args.output)
        else:
            prefix_diagnostic(args.output)
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
