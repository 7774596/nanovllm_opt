"""Collect completed Phase 2A cases and baseline-relative comparisons."""

import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase2a"


def read(path):
    return json.loads(path.read_text())


def main():
    rows = []
    for path in sorted(RESULTS.rglob("summary.json")):
        relative = path.relative_to(RESULTS)
        if relative.parts[0] not in ("qwen", "llama", "numa", "tp2", "llama_tp2"):
            continue
        result = read(path)
        if result["timed_runs"] != 3:
            continue
        metadata = result["metadata"]
        work = Path(metadata["workload"]).stem
        gpu = read(Path(metadata["gpu_run_metadata"]))
        if gpu.get("returncode") != 0:
            continue
        occupied = {app["gpu_uuid"] for app in gpu["before"]["compute_apps"]}
        assert all(
            "H800" in card["name"] and int(card["memory_used_mib"]) < 1000 and card["uuid"] not in occupied
            for card in gpu["selected"]
        )
        med = result["summary"]
        repeats = [read(path.parent / f"run_{i}.json") for i in range(1, 4)]
        decode = med["phase_stats"]["decode"]["latency_ms"]
        rows.append({
            "suite": relative.parts[0],
            "configuration": "/".join(relative.parts[1:-1]),
            "stage": metadata.get("stage", "vllm"),
            "workload": work,
            "tp": metadata["tp"],
            "gpus": ",".join(card["index"] for card in gpu["selected"]),
            "numa_node": (metadata.get("numa") or {}).get("pinned_numa"),
            "temperature": metadata["temperature"],
            "elapsed_s": med["elapsed_s"]["median"],
            "output_tok_s": med["output_tok_s"]["median"],
            "output_tok_s_min": med["output_tok_s"]["min"],
            "output_tok_s_max": med["output_tok_s"]["max"],
            "prefill_tok_s": med["prefill_tok_s"]["median"],
            "decode_tok_s": med["decode_tok_s"]["median"],
            "total_tok_s": med["total_tok_s"]["median"],
            "decode_step_p50_ms": decode["p50"]["median"],
            "decode_step_p95_ms": decode["p95"]["median"],
            "computed_prefill_tokens": med["computed_prefill_tokens"]["median"],
            "overlapped_decode_pairs": statistics.median(
                run.get("overlapped_decode_pairs", 0) for run in repeats
            ),
            "peak_largest_rank_gib": max(v["median"] for v in med["peak_gpu_memory_mib"].values()) / 1024,
        })
    with (RESULTS / "summary.csv").open("w", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    print(f"Collected {len(rows)} completed workload/configuration pairs.")


if __name__ == "__main__":
    main()
