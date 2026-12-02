"""Phase 2B kernel and model parity tests on a guarded H800."""

import argparse
import atexit
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import torch
from common import MODEL, read_workload, write_json
from phase2b_ops import DecodeCase, EDGE_LENS, PackedCase, guarded_gpu, pointwise_cases, pointwise_verify
from run_phase2a_ablation import STAGES
from nanovllm import LLM, SamplingParams
from nanovllm.layers.triton_decode_attn import DecodeConfig

LLAMA = os.getenv("SYSOPT_LLAMA_MODEL", "/data/sza/model/Meta-Llama-3.1-8B")


class KernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_paged_decode(self):
        for group in (2, 4):
            case = DecodeCase(group, EDGE_LENS)
            ref = case.torch_reference()
            for candidate in ("head-n32-s8-w4-p1-default", "group-n32-s8-w4-p1-default", "auto"):
                with self.subTest(group=group, candidate=candidate):
                    config = DecodeConfig.resolve(candidate, group)
                    print("paged", group, candidate, case.verify(lambda: case.triton(config), ref))

    @torch.inference_mode()
    def test_packed_rope(self):
        for model in ("qwen", "llama"):
            for dense, rows in ((False, 17), (True, 513)):
                with self.subTest(model=model, dense=dense):
                    case = PackedCase(model, rows, dense, padded=True)
                    print("packed", model, dense, case.verify("auto"))

    @torch.inference_mode()
    def test_pointwise(self):
        for model in ("qwen", "llama"):
            with self.subTest(model=model):
                for name, pair in pointwise_cases(model, 23).items():
                    print(name, model, pointwise_verify(*pair))


def completions(engine, requests):
    engine.scheduler.block_manager.hash_to_block_id.clear()
    output = {}
    with engine.decode_pipeline():
        for prompt, params in requests:
            engine.add_request(prompt, params)
        while not engine.is_finished():
            completed, _ = engine.step()
            output.update(completed)
    tokens = [output[key] for key in sorted(output)]
    if [len(row) for row in tokens] != [params.max_tokens for _, params in requests]:
        raise AssertionError("A completion is missing or stopped before the fixed output length")
    return tokens


def model_parity(name, out):
    path = MODEL if name == "qwen" else LLAMA
    stems = ("W1_shared_prefix", "W2_mixed_varlen", "W3_long_decode") if name == "qwen" else (
        "llama/W2_llama8b", "llama/W3_llama8b")
    batches = {}
    for stem in stems:
        rows, _ = read_workload(ROOT / "workloads" / (stem + ".json"), 8)
        batches[stem] = [(row["prompt_token_ids"], SamplingParams(
            temperature=0.0, max_tokens=12 + i % 3, ignore_eos=True,
        )) for i, row in enumerate(rows)]
    base = STAGES["S4_greedy_parity"]
    records = {}
    reference = None
    for tag, flags in (("S4", base), ("S5", base + ("opt_triton_fused_ops",)),
                       ("S6", base + ("opt_triton_fused_ops", "opt_triton_decode_attn"))):
        engine = LLM(path, max_num_seqs=8, max_num_batched_tokens=2048,
                     gpu_memory_utilization=0.42, **dict.fromkeys(flags, True))
        atexit.unregister(engine.exit)
        try:
            results = {stem: completions(engine, rows) for stem, rows in batches.items()}
            if reference is None:
                reference = results
            mismatches = {stem: [
                {"request": i, "first_difference": next((j for j, (a, b) in enumerate(zip(actual, ref))
                                                         if a != b), None),
                 "actual": actual, "reference": ref}
                for i, (actual, ref) in enumerate(zip(tokens, reference[stem])) if actual != ref
            ] for stem, tokens in results.items()}
            records[tag] = {
                "mismatches": mismatches, "generated_tokens": sum(len(x) for z in results.values() for x in z),
                "completion_sha256": hashlib.sha256(json.dumps(results).encode()).hexdigest(),
            }
            write_json(out, records)
            print(tag, records[tag], flush=True)
        finally:
            engine.exit()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    return not any(i for case in records.values() for i in case["mismatches"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "llama"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    guarded_gpu()
    if args.model:
        if args.output is None:
            parser.error("--model requires --output")
        return 0 if model_parity(args.model, args.output) else 1
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(KernelTests)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
