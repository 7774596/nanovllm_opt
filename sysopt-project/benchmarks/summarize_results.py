"""Validate the Phase 1 matrix and export comparable results and a decode roofline."""

import csv
import os
import hashlib
import json
from pathlib import Path

from common import BASELINE, distribution, write_json


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WORKLOADS = ("W1_shared_prefix", "W2_mixed_varlen", "W3_long_decode")
HBM_PEAK_BYTES_PER_S = 3.35e12


def read(path):
    return json.loads(path.read_text())


def csv_output(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cases():
    for engine, configs in (
        ("nano", ("eager", "cudagraph", "tp2_cudagraph")),
        ("vllm", ("cudagraph", "tp2_cudagraph")),
    ):
        for mode in configs:
            for workload in WORKLOADS:
                if mode == "tp2_cudagraph" and (workload == WORKLOADS[0] or os.getenv("SYSOPT_TP2_GPUS") == ""):
                    continue
                yield engine, mode, workload


def roofline(run, weight_bytes, kv_bytes, tp):
    steps = [step for step in run["steps"] if step["phase"] == "decode"]
    steps_count = len(steps)
    active = sum(step["decode_tokens"] for step in steps)
    context = sum(step["context_tokens"] for step in steps)
    seconds = sum(step["seconds"] for step in steps)
    weights = steps_count * weight_bytes
    cache = context * kv_bytes
    stores = active * kv_bytes
    total = weights + cache + stores
    return {
        "decode_steps": steps_count,
        "mean_active_batch": active / steps_count,
        "mean_context_length": context / active,
        "weight_bytes_per_token": weights / active,
        "kv_read_bytes_per_token": cache / active,
        "kv_write_bytes_per_token": kv_bytes,
        "effective_bytes_per_token": total / active,
        "effective_hbm_tb_s_aggregate": total / seconds / 1e12,
        "effective_fraction_of_hbm_peak": total / seconds / (tp * HBM_PEAK_BYTES_PER_S),
        "peak_hbm_roof_output_tokens_s": active * tp * HBM_PEAK_BYTES_PER_S / total,
        "graph_padding_fraction_of_slots": (
            1 - active / sum(step["graph_batch_size"] for step in steps)
            if steps[0]["graph_batch_size"] else None
        ),
    }


def baseline_row(engine, mode, workload, summary, metadata, runs):
    def stat(name, field="median"):
        result = summary[name]
        return result[field] if result else None

    row = {
        "engine": engine,
        "mode": mode,
        "workload": workload[:2],
        "tp": metadata["tp"],
        "timed_runs": len(runs),
        "prompt_tokens": runs[0]["logical_prompt_tokens"],
        "output_tokens": runs[0]["generated_tokens"],
        "prefill_tokens_computed_median": stat("computed_prefill_tokens"),
        "decode_step_tokens_median": stat("decode_step_tokens"),
        "elapsed_s_median": stat("elapsed_s"),
        "elapsed_s_min": stat("elapsed_s", "min"),
        "elapsed_s_max": stat("elapsed_s", "max"),
        "output_tok_s_median": stat("output_tok_s"),
        "output_tok_s_min": stat("output_tok_s", "min"),
        "output_tok_s_max": stat("output_tok_s", "max"),
        "total_tok_s_median": stat("total_tok_s"),
        "prefill_tok_s_median": stat("prefill_tok_s"),
        "decode_tok_s_median": stat("decode_tok_s"),
        "peak_gpu_mib_median_per_rank_max": max(
            values["median"] for values in summary["peak_gpu_memory_mib"].values()
        ),
        "step_count_median": stat("step_count"),
    }
    for phase in ("prefill", "decode", "mixed"):
        details = summary["phase_stats"][phase]
        row[f"{phase}_steps_median"] = details["steps"]["median"]
        for metric in ("mean", "p50", "p95"):
            values = details["latency_ms"][metric]
            row[f"{phase}_step_{metric}_ms"] = values["median"] if values else None
        for component in ("schedule", "model_runner", "postprocess"):
            row[f"{phase}_{component}_s_median"] = (
                distribution([run["phase_stats"][phase]["components_seconds"][component] for run in runs])["median"]
                if engine == "nano" else None
            )
    return row


def main():
    environment = read(RESULTS / "manifest" / "environment.json")
    qwen = environment["model_configs"]["Qwen3-0.6B"]
    kv_bytes = 2 * qwen["num_hidden_layers"] * qwen["num_key_value_heads"] * qwen["head_dim"] * 2
    full_weight_bytes = environment["qwen_weights"]["tied_model_weight_bytes"]
    rows = []
    estimates = []
    incomplete = []
    for engine, mode, workload in cases():
        directory = RESULTS / "baseline" / engine / mode / workload
        path = directory / "summary.json"
        if (not path.exists() or read(path)["timed_runs"] != 3
                or read(directory / "gpu.json").get("returncode") != 0):
            incomplete.append(str(directory.relative_to(ROOT)))
            continue
        data = read(path)
        meta = data["metadata"]
        requests_path = ROOT / "workloads" / f"{workload}.json"
        requests = read(requests_path)
        assert meta["workload_sha256"] == hashlib.sha256(requests_path.read_bytes()).hexdigest()
        gpu_run = read(directory / "gpu.json")
        assert gpu_run["returncode"] == 0
        expected_gpus = (os.getenv("SYSOPT_TP2_GPUS", "0,4").split(",") if meta["tp"] == 2
                         else [os.getenv("SYSOPT_SINGLE_GPU", "0")])
        assert [gpu["index"] for gpu in gpu_run["selected"]] == expected_gpus
        for gpu in gpu_run["selected"]:
            assert "H800" in gpu["name"] and int(gpu["memory_used_mib"]) < 1000
            assert gpu["numa_affinity"] in ("0", "1")
        if engine == "nano":
            assert meta["commit"] == BASELINE
            assert meta["enforce_eager"] == (mode == "eager")
        expected_prompt = sum(len(request["prompt_token_ids"]) for request in requests)
        expected_tokens = sum(request["max_tokens"] for request in requests)
        all_runs = [read(directory / "warmup_1.json")]
        all_runs.extend(read(directory / f"run_{index}.json") for index in (1, 2, 3))
        for run in all_runs:
            assert run["logical_prompt_tokens"] == expected_prompt
            assert run["generated_tokens"] == expected_tokens
            assert run["request_count"] == len(requests)
            assert run["step_count"] == len(run["steps"])
        runs = all_runs[1:]
        rows.append(baseline_row(engine, mode, workload, data["summary"], meta, runs))
        if engine == "nano":
            rank0_weight_bytes = meta.get("model_parameter_bytes_rank0")
            weights = rank0_weight_bytes * meta["tp"] if meta["tp"] == 2 else full_weight_bytes
            measurements = [roofline(run, weights, kv_bytes, meta["tp"]) for run in runs]
            estimates.append({
                "mode": mode, "workload": workload[:2], "tp": meta["tp"],
                "model_weight_bytes_all_ranks": weights, "kv_bytes_per_cached_token_all_ranks": kv_bytes,
                **{key: distribution([d[key] for d in measurements])["median"] if value is not None else None
                   for key, value in measurements[0].items()},
            })
    if rows:
        csv_output(RESULTS / "baseline_summary.csv", rows)
    if estimates:
        csv_output(RESULTS / "decode_roofline.csv", estimates)
    write_json(RESULTS / "matrix_status.json", {
        "completed_configurations": len(rows), "missing_configurations": incomplete,
        "hbm_peak_assumed_bytes_per_s_per_gpu": HBM_PEAK_BYTES_PER_S,
    })
    print(f"{len(rows)} completed, {len(incomplete)} missing")


if __name__ == "__main__":
    main()
