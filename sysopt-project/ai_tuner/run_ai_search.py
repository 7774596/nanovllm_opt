"""Replay the Phase 2B tuning rounds or run one API-proposed round."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import geometric_mean
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from common import write_json
from phase2b_ops import DECODE_CASES, EDGE_LENS, PEAK_GBS, DecodeCase, PackedCase
from phase2b_ops import guarded_gpu, measure, measure_graph, pointwise_cases, pointwise_verify, torch
from candidates_registry import candidate_ids, load_rounds
from nanovllm.layers.triton_decode_attn import DecodeConfig

HARDWARE = {"gpu": "NVIDIA H800", "compute_capability": "9.0", "sms": 132, "peak_hbm_gbs": PEAK_GBS,
            "dtype": "bfloat16", "head_dim": 128, "page_size": 256, "gqa": [2, 4]}
HOTSPOTS = ROOT / "results" / "phase2a" / "profiling" / "S4_greedy_parity"
PACKED_CASES = [("decode_small", 16, False, True), ("decode", 64, False, False),
                ("decode_large", 168, False, False), ("prefill", 4096, True, False)]
POINTWISE_ROWS = [16, 64, 168, 4096]
FIELDS = ("round", "kind", "candidate", "model", "case", "batch", "logical_bytes", "latency_us",
          "reference_us", "graph_us", "reference_graph_us", "effective_gbs", "peak_percent", "max_abs_diff", "cosine_similarity",
          "torch_max_abs_diff", "torch_cosine", "correctness", "graph", "error")


def load_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as io:
        return list(csv.DictReader(io))


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as io:
        writer = csv.DictWriter(io, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_hotspots(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {p.parent.name: {
        "categories": (x := json.loads(p.read_text(encoding="utf-8")))["categories"],
        "total_kernel_ns": x["report_total_kernel_ns_all_ranks"],
    } for p in sorted(path.glob("*/nsys_summary.json"))}


def propose(args, rounds, previous):
    key = os.environ["OPENAI_API_KEY"]
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    prompt = Path(__file__).with_name("prompt_template.md").read_text(encoding="utf-8")
    inputs = {"HARDWARE": HARDWARE, "HOTSPOTS": read_hotspots(args.hotspots),
              "PRIOR_ROUNDS": rounds, "FEEDBACK": previous}
    for name, data in inputs.items():
        prompt = prompt.replace("{{" + name + "}}", json.dumps(data, indent=2))
    payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
               "response_format": {"type": "json_object"}}
    req = Request(base + "/chat/completions", json.dumps(payload).encode("utf-8"),
                  {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        reply = json.load(response)
    proposal = json.loads(reply["choices"][0]["message"]["content"])
    list(candidate_ids(rounds + [proposal]))
    write_json(args.output / f"live_round_{proposal['round']}.json", {
        "proposal": proposal, "model": reply.get("model", args.model), "response_id": reply.get("id"),
        "inputs": inputs, "prompt": prompt,
    })
    return proposal


def decode_rows(round_id, candidate, kind, cases, warmup, rep):
    for model, group, edge, ref, timed_cases in cases:
        config = DecodeConfig.resolve(candidate, group) if kind == "decode" else None

        def fn_for(case):
            return (lambda: case.triton(config)) if config else (lambda: case.fa2(int(candidate)))

        common = dict(round=round_id, kind=kind, candidate=candidate, model=model)
        try:
            edge_stats = edge.verify(fn_for(edge), ref, check_graph=True)
        except Exception as exc:
            yield dict(common, case="edge", correctness="fail", graph="fail", error=str(exc))
            continue
        yield dict(common, case="edge", batch=len(EDGE_LENS), correctness="pass", graph="pass", **edge_stats)
        for shape, case in timed_cases.items():
            row = dict(common, case=shape, batch=len(case.host_lengths), logical_bytes=case.logical_kv_bytes)
            try:
                fn = fn_for(case)
                stats = case.verify(fn, check_graph=True)
                us = measure(fn, warmup, rep)
                gbs = case.logical_kv_bytes / us / 1000
                yield dict(row, **stats, latency_us=us, effective_gbs=gbs,
                           peak_percent=gbs / PEAK_GBS * 100, correctness="pass", graph="pass")
            except Exception as exc:
                yield dict(row, correctness="fail", graph="fail", error=str(exc))


def packed_rows(round_id, candidate, cases, warmup, rep):
    for model, shape, case, baseline_us in cases:
        row = dict(round=round_id, kind="packed_qkv", candidate=candidate, model=model,
                   case=shape, batch=case.rows, reference_us=baseline_us, logical_bytes=case.logical_bytes)
        try:
            stats = case.verify(candidate)
            us = measure(lambda: case.fused(candidate), warmup, rep)
            gbs = case.logical_bytes / us / 1000
            yield dict(row, **stats, latency_us=us, effective_gbs=gbs, peak_percent=gbs / PEAK_GBS * 100,
                       correctness="pass", graph="pass")
        except Exception as exc:
            yield dict(row, correctness="fail", graph="fail", error=str(exc))


def pointwise_rows(warmup, rep):
    for model in ("qwen", "llama"):
        for batch in POINTWISE_ROWS:
            for name, (baseline, candidate) in pointwise_cases(model, batch).items():
                row = dict(round=0, kind=name, candidate="triton", model=model, case=str(batch), batch=batch)
                try:
                    stats = pointwise_verify(baseline, candidate)
                    yield dict(row, **stats, latency_us=measure(candidate, warmup, rep),
                               reference_us=measure(baseline, warmup, rep),
                               graph_us=measure_graph(candidate, rep), reference_graph_us=measure_graph(baseline, rep),
                               correctness="pass", graph="pass")
                except Exception as exc:
                    yield dict(row, correctness="fail", graph="fail", error=str(exc))


def rank(rows, ids, expected_cases):
    ranked = {}
    for candidate in sorted(ids):
        measurements = [r for r in rows if r["candidate"] == candidate]
        if any(r["correctness"] != "pass" for r in measurements):
            continue
        timed = {r["case"]: float(r["latency_us"]) for r in measurements if r["latency_us"]}
        if timed.keys() == set(expected_cases):
            ranked[candidate] = geometric_mean(timed.values())
    return dict(sorted(ranked.items(), key=lambda item: item[1]))


def summarize(rows):
    # Round-trip all rows so replay and append share the same schema and types.
    deployments = {}
    for model in ("qwen", "llama"):
        groups = {k: [r for r in rows if r["model"] == model and r["kind"] == k]
                  for k in ("decode", "fa2", "packed_qkv", "add_rms_norm", "silu_and_mul")}
        decode = rank(groups["decode"], {r["candidate"] for r in groups["decode"]}, DECODE_CASES)
        fa2 = rank(groups["fa2"], {r["candidate"] for r in groups["fa2"]}, DECODE_CASES)
        packed = {}
        for category, shapes in (("decode", ("decode_small", "decode", "decode_large")), ("prefill", ("prefill",))):
            filt = [r for r in groups["packed_qkv"] if r["case"] in shapes]
            packed[category] = rank(filt, {r["candidate"] for r in filt}, shapes)
        pointwise = {}
        for kind in ("add_rms_norm", "silu_and_mul"):
            scenarios = groups[kind]
            ratios = {int(r["batch"]): float(r["latency_us"]) / float(r["reference_us"])
                      for r in scenarios if r["correctness"] == "pass"}
            graph_ratios = {int(r["batch"]): float(r["graph_us"]) / float(r["reference_graph_us"])
                            for r in scenarios if r["correctness"] == "pass" and r["graph_us"]}
            pointwise[kind] = {
                "latency_ratios": ratios, "graph_latency_ratios": graph_ratios,
                "all_shapes_within_3_percent": len(graph_ratios) == len(ratios) == len(POINTWISE_ROWS)
                and max(*ratios.values(), *graph_ratios.values()) <= 1.03,
            }
        deployments[model] = {
            "decode": next(iter(decode), None), "decode_score_us": decode, "fa2_score_us": fa2,
            "packed_qkv": {cat: next(iter(scores), None) for cat, scores in packed.items()},
            "packed_qkv_score_us": packed, "pointwise": pointwise,
        }
    return {"ranking": "geometric mean of per-shape median do_bench latencies",
            "peak_hbm_gbs": PEAK_GBS, "models": deployments}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("replay", "live"))
    parser.add_argument("--model", default=os.getenv("PHASE2B_AI_MODEL"))
    parser.add_argument("--hotspots", type=Path, default=HOTSPOTS)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase2b")
    parser.add_argument("--proposal-dir", type=Path, help="Read archived live proposals from this directory")
    parser.add_argument("--round", type=int, help="Replay a single round and preserve existing measurements")
    parser.add_argument("--warmup-ms", type=int, default=10)
    parser.add_argument("--rep-ms", type=int, default=30)
    args = parser.parse_args()
    if args.mode == "live" and (args.round is not None or not args.model or not os.getenv("OPENAI_API_KEY")):
        parser.error("Live mode needs --model (or PHASE2B_AI_MODEL) and OPENAI_API_KEY")
    gpu = guarded_gpu()
    args.output.mkdir(parents=True, exist_ok=True)
    trajectory = args.output / "ai_search_trajectory.csv"
    rows = load_csv(trajectory) if args.round is not None or args.mode == "live" else []
    rounds = load_rounds()
    proposal_dir = args.proposal_dir or args.output
    for archived in sorted(proposal_dir.glob("live_round_*.json"),
                           key=lambda p: int(p.stem.rsplit("_", 1)[1])):
        rounds.append(json.loads(archived.read_text(encoding="utf-8"))["proposal"])
    if args.mode == "live":
        proposal = propose(args, rounds, rows)
        rounds.append(proposal)
        args.round = proposal["round"]
    todo = [entry for entry in candidate_ids(rounds) if args.round is None or args.round == entry[0]]
    if not todo:
        parser.error("No candidates for the requested round")
    if not rows or args.round in (None, 1):
        todo = [(0, "fa2", str(s)) for s in (0, 4, 8, 16, 32)] + todo
    decode_cases = []
    for model, group in (("qwen", 2), ("llama", 4)):
        edge = DecodeCase(group, EDGE_LENS)
        timed = {shape: DecodeCase(group, lengths) for shape, lengths in DECODE_CASES.items()}
        decode_cases.append((model, group, edge, edge.torch_reference(), timed))
    packed_cases = []
    if any(kind == "packed_qkv" for _, kind, _ in todo):
        for model in ("qwen", "llama"):
            for shape, size, dense, pad in PACKED_CASES:
                case = PackedCase(model, size, dense, pad)
                packed_cases.append((model, shape, case, measure(case.baseline, args.warmup_ms, args.rep_ms)))
    for round_id, kind, candidate in todo:
        rows = [r for r in rows if (int(r["round"]), r["kind"], r["candidate"]) != (round_id, kind, candidate)]
        timed = packed_rows(round_id, candidate, packed_cases, args.warmup_ms, args.rep_ms) if kind == "packed_qkv" else (
            decode_rows(round_id, candidate, kind, decode_cases, args.warmup_ms, args.rep_ms))
        for row in timed:
            rows.append(row)
            print(row, flush=True)
        save_csv(trajectory, rows)
    if args.round in (None, 1):
        rows = [r for r in rows if r["kind"] not in ("add_rms_norm", "silu_and_mul")]
        rows.extend(pointwise_rows(args.warmup_ms, args.rep_ms))
        save_csv(trajectory, rows)
    best = summarize(load_csv(trajectory))
    best["gpu"] = gpu
    best["timing"] = {"warmup_ms": args.warmup_ms, "rep_ms": args.rep_ms,
                      "method": "triton.testing.do_bench median with per-call cache flush"}
    write_json(args.output / "best_configs.json", best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
