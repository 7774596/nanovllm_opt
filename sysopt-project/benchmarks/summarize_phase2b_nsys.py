"""Classify the two Phase 2B operator groups and compute effective decode traffic."""

import argparse
import json
from pathlib import Path
import re
import sys

from common import write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profiling"))
import parse_nsys


DECODE = "Paged decode attention"
NORMALIZATION = "Norm / RoPE / activation / KV store"
LAYER_SHAPES = {"qwen": (28, 8, 128), "llama": (32, 8, 128)}
original_category = parse_nsys.category


def category(name):
    lowered = name.lower()
    if "flash_fwd_splitkv" in lowered or "_paged_decode_" in lowered:
        return DECODE
    if re.search(r"packed_qkv_kernel|_add_rms_norm|_silu_mul|store_kvcache", lowered):
        return NORMALIZATION
    if re.search(r"rmsnorm|rms_norm|rsqrt|_silu|_cat_|catarraybatchedcopy|"
                 r"bfloat16_copy_kernel_cuda", lowered):
        return NORMALIZATION
    if "bfloat16" in lowered and re.search(
            r"cudafunctor(?:onself)?_(add|mul|sub)|binary_internal::(add|mul|sub)functor", lowered):
        return NORMALIZATION
    return original_category(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    parse_nsys.category = category
    sys.argv = [sys.argv[0], str(directory)]
    parse_nsys.main()
    summary = json.loads((directory / "nsys_summary.json").read_text())
    run = json.loads((directory / "run_1.json").read_text())
    metadata = json.loads((directory / "metadata.json").read_text())
    model = "llama" if "llama" in metadata["model"].lower() else "qwen"
    layers, kv_heads, head_dim = LAYER_SHAPES[model]
    decode = next(r for r in summary["categories"] if r["category"] == DECODE)
    # Effective logical KV bytes assume one BF16 K and V read per sequence
    # position and native KV head. Shared pages can reuse actual HBM reads.
    contexts = sum(step["context_tokens"] for step in run["steps"] if step["phase"] == "decode")
    logical_bytes = contexts * layers * kv_heads * head_dim * 4
    tbs = logical_bytes / decode["time_ns"] / 1000
    write_json(directory / "phase2b_profile.json", {
        "model": model, "stage": metadata["stage"], "workload": directory.name,
        "total_kernel_ns": summary["report_total_kernel_ns_all_ranks"],
        "decode": {**decode, "logical_context_tokens": contexts, "effective_kv_bytes": logical_bytes,
                   "effective_tbs": tbs, "hbm_peak_percent": 100 * tbs / 3.35},
        "norm_rope_activation_store": next(r for r in summary["categories"] if r["category"] == NORMALIZATION),
    })


if __name__ == "__main__":
    main()
