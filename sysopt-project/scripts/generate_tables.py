#!/usr/bin/env python3
"""Generate the consolidated research tables from archived or rerun measurements."""

import argparse
from pathlib import Path

from evidence import (CASES, CASE_LABELS, Evidence, FA2_SPLITS, KINDS, MODULE_LABELS, MODULES,
                      PROFILE_CASES, PROFILE_STAGES, QWEN, ROOT, STAGES, change)


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"
    return "\n".join([line(columns), line(["---"] + ["---:"] * (len(columns) - 1)),
                      *(line(row) for row in rows)])


def integer(value):
    return f"{float(value):,.0f}"


def percent(value):
    return f"{value:+.1f}%"


def stages(data):
    rows = [("Phase 1 Eager", *(integer(data.baseline["nano", "eager", w[:2]]) for w in QWEN),
             "–", "–")]
    labels = ("S0 · Graph baseline", "S1 · Scheduling and block management", "S2 · Staging and graph replay",
              "S3 · Lookahead and NUMA", "S4 · Greedy", "S5 · Fused operators",
              "S6 · Fused operators and paged decode", "vLLM 0.30.0 · Greedy")
    for label, stage in zip(labels, (*STAGES, "vllm")):
        rows.append((label, *(integer(data.throughput(c, stage)) for c in CASES)))
    for label, stage in (("S6 vs. S0", STAGES[0]), ("S6 vs. S4", STAGES[4]), ("S6 vs. vLLM", "vllm")):
        rows.append((label, *(percent(change(data.throughput(c, stage), data.throughput(c, STAGES[6])))
                              for c in CASES)))
    return table(("Configuration", *CASE_LABELS), rows)


def stochastic(data):
    rows = []
    for label, case in zip(CASE_LABELS, CASES):
        s3 = data.throughput(case, STAGES[3])
        triton = data.throughput(case, "S6_stochastic")
        rows.append((label, integer(s3), integer(triton), percent(change(s3, triton))))
    return table(("Workload", "S3", "S3 + Triton", "Change"), rows)


def phase1(data):
    modes = {"eager": "nano Eager", "cudagraph": "Graph / TP=1", "tp2_cudagraph": "Graph / TP=2"}
    rows = []
    for r in sorted(data.baseline_rows, key=lambda row: row["workload"]):
        label = modes[r["mode"]]
        if r["engine"] == "vllm":
            label = "vLLM " + label
        elif r["mode"] != "eager":
            label = "nano " + label
        rows.append((f'{r["workload"]} · {label}', f'{float(r["elapsed_s_median"]):.3f}',
                     integer(r["output_tok_s_median"]), integer(r["prefill_tok_s_median"]),
                     integer(r["decode_tok_s_median"]),
                     f'{float(r["decode_step_p50_ms"]):.2f} / {float(r["decode_step_p95_ms"]):.2f}',
                     f'{float(r["peak_gpu_mib_median_per_rank_max"]) / 1024:.2f}'))
    return table(("Workload and engine", "Wall (s)", "Output tok/s", "Prefill tok/s", "Decode tok/s",
                  "Decode p50 / p95 (ms)", "NVML GiB / GPU"), rows)


def phase2a(data):
    index = {(r["suite"], r["stage"], r["workload"]): r for r in data.phase2a_rows}
    rows = []
    for stage in (*STAGES[:5], "vllm"):
        fields = []
        for model, w in CASES:
            if model == "qwen" and stage == "vllm":
                fields.append(integer(data.baseline["vllm", "cudagraph", w[:2]]))
            elif row := index.get((model, stage, w)):
                fields.append(integer(row["output_tok_s"]))
            else:
                fields.append("–")
        rows.append((stage.split("_")[0], *fields))
    return table(("Phase 2A configuration", *CASE_LABELS), rows)


def roofline(data):
    rows = []
    for r in data.roofline:
        rows.append((f'{r["workload"]} · {r["mode"]} · TP={r["tp"]}', f'{float(r["mean_active_batch"]):.1f}',
                     f'{float(r["mean_context_length"]):,.1f}', f'{float(r["effective_bytes_per_token"]) / 1e6:.2f}',
                     f'{float(r["effective_hbm_tb_s_aggregate"]):.3f}',
                     f'{float(r["effective_fraction_of_hbm_peak"]):.1%}'))
    return table(("Configuration", "Active batch size", "Mean context length", "Logical MB/token",
                  "Logical TB/s", "Fraction of peak"), rows)


def timeline(data):
    rows = []
    for w in QWEN[1:]:
        values = [data.timeline(w, stage) for stage in ("Phase 1", "S4")]
        decode = [data.timeline(w, stage, "decode")[0] for stage in ("Phase 1", "S4")]
        rows.append((w[:2], " → ".join(f"{p:.2f}%" for p, _ in values),
                     " → ".join(f"{p:.2f}%" for p in decode),
                     " → ".join(f"{n:,}" for _, n in values)))
    return table(("Qwen", "GPU idle during generation", "GPU idle during decode", "H2D transfers"), rows)


def profiles(data):
    def duration(key, a, b):
        t0, t1 = (p[key]["time_ns"] / 1e6 for p in (a, b))
        return f"{t0:,.2f} → {t1:,.2f} ({percent(change(t0, t1))})"

    rows = []
    for (model, w) in PROFILE_CASES:
        a, b = [data.profile((model, w), stage) for stage in PROFILE_STAGES]
        rows.append((f"{model.title()} {w[:2]}", duration("decode", a, b),
                     duration("norm_rope_activation_store", a, b),
                     " → ".join(f'{p["decode"]["kernel_time_share"]:.1%}' for p in (a, b)),
                     " → ".join(f'{p["norm_rope_activation_store"]["kernel_time_share"]:.1%}' for p in (a, b)),
                     " → ".join(f'{p["decode"]["effective_tbs"]:.3f}' for p in (a, b))))
    return table(("S4 → S6", "Decode (ms)", "Norm / RoPE / SiLU / KV (ms)",
                  "Decode share", "Fused group share", "Logical KV TB/s"), rows)


def decode(data):
    rows = []
    for split in (*FA2_SPLITS, None):
        values = []
        for model in ("qwen", "llama"):
            candidate = data.best["models"][model]["decode"] if split is None else split
            kind = "decode" if split is None else "fa2"
            values += [f'{float(data.tune(model, kind, candidate, shape)["latency_us"]):.2f}'
                       for shape in ("w2_middle", "w2_tail", "w3")]
        label = "Triton (selected)" if split is None else f"FA2 · {split if split != '0' else 'auto'}"
        rows.append((label, *values))
    return table(("Operator (µs)", "Qwen W2-mid", "Qwen W2-tail", "Qwen W3", "Llama W2-mid",
                  "Llama W2-tail", "Llama W3"), rows)


def packed(data):
    rows = []
    for case in ("decode_small", "decode", "decode_large", "prefill"):
        values = []
        for model in ("qwen", "llama"):
            configs = data.best["models"][model]["packed_qkv"]
            candidate = configs["prefill" if case == "prefill" else "decode"]
            row = data.tune(model, "packed_qkv", candidate, case)
            values.append(f'{float(row["reference_us"]):.2f} → {float(row["latency_us"]):.2f}')
        rows.append((f'{row["batch"]} · {case}', *values))
    return table(("Rows and shape", "Qwen (µs)", "Llama (µs)"), rows)


def pointwise(data):
    rows = []
    for model in ("qwen", "llama"):
        for shape in ("16", "64", "168", "4096"):
            values = []
            for kind in ("add_rms_norm", "silu_and_mul"):
                row, = (r for r in data.tuning if (r["model"], r["kind"], r["case"]) == (model, kind, shape))
                for ref, measured in (("reference_us", "latency_us"), ("reference_graph_us", "graph_us")):
                    values.append(f'{float(row[ref]):.2f} → {float(row[measured]):.2f}')
            rows.append((f'{model.title()} · {row["batch"]}', *values))
    return table(("Model and row count", "Add-RMSNorm Eager", "Add-RMSNorm Graph", "SiLU × Gate Eager",
                  "SiLU × Gate Graph"), rows)


def tuning_rounds(data):
    rows = []
    labels = ("SIMT head-parallel", "MMA N64 / S8", "MMA N64 / S4", "Selected configuration in full replay")
    for number, label in enumerate(labels, 1):
        q, l = [data.tune_round(model, number) for model in ("qwen", "llama")]
        rows.append((f"{number} · {label}", integer(q["effective_gbs"]), integer(l["effective_gbs"])))
    return table(("Search round", "Qwen W3 (GB/s)", "Llama W3 (GB/s)"), rows)


def tp(data):
    rows = []
    for w, (a, b, c) in zip(QWEN[1:], data.tp_rows()):
        rows.append((w[:2], integer(a), integer(b), integer(c), percent(change(a, b)),
                     percent(change(c, b))))
    return (table(("Qwen TP=2", "S0", "S6 + FastIPC / NUMA (NCCL)", "Phase 1 vLLM TP=2", "vs. S0",
                   "vs. vLLM"), rows) if rows else "This run omitted TP=2.")


def formal(data):
    rows = [(label, *(data.z3_counts[module, kind] for kind in KINDS))
            for label, module in zip(MODULE_LABELS, MODULES)]
    return table(("Module", "UNSAT proofs", "SAT mutations", "SAT FIFO boundary cases", "SAT reachability"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/summary_tables.md")
    args = parser.parse_args()
    data = Evidence(args.results)
    sections = (("Phase 1 baseline", phase1), ("Decode roofline", roofline), ("Phase 2A ablation", phase2a),
                ("GPU idle time and H2D transfers during generation", timeline),
                ("Single-GPU end-to-end ablation", stages), ("Ablation with fixed stochastic sampling", stochastic),
                ("Nsight comparison of S4 and S6", profiles), ("Decode microbenchmark", decode),
                ("Packed QKV microbenchmark", packed), ("Pointwise operator microbenchmark (µs)", pointwise),
                ("AI search trajectory", tuning_rounds), ("TP=2 end-to-end throughput", tp),
                ("Z3 results by module", formal))
    text = "# Summary experiment tables\n\n`scripts/generate_tables.py` generates these tables from archived measurements. Throughput is reported as the median.\n"
    for label, render in sections:
        text += f"\n## {label}\n\n{render(data)}\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"Generated {args.output}")


if __name__ == "__main__":
    main()
