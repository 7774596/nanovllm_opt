"""Consolidate guarded Phase 2B throughput and run-to-run variation."""

import csv
import json
from pathlib import Path
from statistics import median
import sys

from common import read_workload

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase2b"
STEMS = {
    "qwen": ("W1_shared_prefix", "W2_mixed_varlen", "W3_long_decode"),
    "llama": ("W2_llama8b", "W3_llama8b"),
    "qwen_tp2": ("W2_mixed_varlen", "W3_long_decode"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(results):
    for model, stems in STEMS.items():
        for stage_path in sorted((results / model).glob("*")):
            for stem in stems:
                run_dir = stage_path / stem
                path = run_dir / "summary.json"
                if not path.exists():
                    continue
                measurement = load(path)
                metadata = measurement["metadata"]
                workload = ROOT / "workloads" / ("llama" if model == "llama" else "") / (stem + ".json")
                _, digest = read_workload(workload)
                if measurement["timed_runs"] != 3 or metadata["warmups"] != 1:
                    continue
                if metadata["workload_sha256"] != digest or metadata["tp"] != (2 if model == "qwen_tp2" else 1):
                    raise ValueError(f"Workload or TP mismatch in {path}")
                rounds = [load(run_dir / f"run_{i}.json") for i in range(1, 4)]
                rates = [r["output_tok_s"] for r in rounds]
                elapsed = [r["elapsed_s"] for r in rounds]
                yield {
                    "model": model, "stage": stage_path.name, "workload": stem,
                    "median_output_tok_s": median(rates), "min_output_tok_s": min(rates),
                    "max_output_tok_s": max(rates), "median_wall_s": median(elapsed),
                    "median_decode_p50_ms": median(r["phase_stats"]["decode"]["latency_ms"]["p50"] for r in rounds)
                    if all(r["phase_stats"]["decode"]["latency_ms"] for r in rounds) else None,
                    "gpu_indices": ",".join(g["index"] for g in metadata["gpus"]),
                    "completion_hashes": ",".join(r.get("completion_sha256", "") for r in rounds),
                }


def main():
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    rows = list(aggregate(results))
    if not rows:
        raise RuntimeError("No three-round measurements to summarize")
    with (results / "end_to_end_summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
