"""Load Phase 1–3 data for the submission plots and tables."""

import ast
from collections import Counter
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QWEN = ("W1_shared_prefix", "W2_mixed_varlen", "W3_long_decode")
LLAMA = ("W2_llama8b", "W3_llama8b")
CASES = tuple(("qwen", w) for w in QWEN) + tuple(("llama", w) for w in LLAMA)
CASE_LABELS = ("Qwen W1", "Qwen W2", "Qwen W3", "Llama W2", "Llama W3")
PROFILE_CASES = CASES[1:3] + CASES[-1:]
STAGES = ("S0_baseline", "S1_algo_sched", "S2_staging_graph", "S3_async_numa",
          "S4_greedy_parity", "S5_triton_fused_ops", "S6_full_opt")
TP_STAGES = (STAGES[0], "S6_tp2_nccl")
PROFILE_STAGES = (STAGES[4], STAGES[6])
FA2_SPLITS = ("0", "4", "8", "16", "32")
MODULE_LABELS = ("Slot mapping", "Allocator & scheduler", "Fused kernels", "Mutation suite")
MODULES = ("verify_slot_mapping", "verify_block_manager", "verify_fused_kernels", "verify_mutations")
KINDS = ("proof", "mutation", "source_limit", "reachability")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def change(before, after):
    return 100 * (after / before - 1)


class Evidence:
    def __init__(self, root):
        self.root = root
        self.baseline_rows = csv_rows(root / "baseline_summary.csv")
        self.phase2a_rows = csv_rows(root / "phase2a/summary.csv")
        self.roofline = csv_rows(root / "decode_roofline.csv")
        self.baseline = {(r["engine"], r["mode"], r["workload"]): float(r["output_tok_s_median"])
                         for r in self.baseline_rows}
        self.e2e_rows = csv_rows(root / "phase2b/end_to_end_summary.csv")
        self.e2e = {(r["model"], r["stage"], r["workload"]): float(r["median_output_tok_s"])
                    for r in self.e2e_rows}
        self.tuning = csv_rows(root / "phase2b/ai_search_trajectory.csv")
        self.best = json_read(root / "phase2b/best_configs.json")
        self.z3 = json_read(root / "phase3_z3/z3_verification_summary.json")
        self.z3_counts = Counter((r["module"], r["kind"]) for r in self.z3["checks"])
        replay_path = root / "phase3_z3/cli_replay.json"
        self.replay = json_read(replay_path) if replay_path.exists() else None

    def throughput(self, case, stage):
        model, w = case
        return self.e2e[model, stage, w]

    def tp_rows(self):
        for w in QWEN[1:]:
            if ("qwen_tp2", TP_STAGES[1], w) in self.e2e:
                yield [self.throughput(("qwen_tp2", w), stage) for stage in TP_STAGES] + [
                    self.baseline["vllm", "tp2_cudagraph", w[:2]]]

    def gpu_pair(self):
        row = next(r for r in self.e2e_rows if r["model"] == "qwen_tp2")
        path = self.root / "phase2b/qwen_tp2" / row["stage"] / "gpu.json"
        cards = json_read(path)["selected"]
        first, second = cards
        return first["index"], second["index"], first["links"][second["index"]]

    def timeline(self, workload, phase, region="all"):
        base = "profiling/nsys/tp1" if phase == "Phase 1" else "phase2a/profiling/S4_greedy_parity"
        profile = json_read(self.root / base / workload / "nsys_summary.json")
        idle = next(r["no_kernel_or_memop_to_wall"] for r in profile["per_device_per_phase"]
                    if r["phase"] == region)
        copies = next(int(r["Count"]) for r in profile["memory_operations"]
                      if "Host-to-Device" in r["Operation"])
        return idle * 100, copies

    def profile(self, case, stage):
        model, workload = case
        path = self.root / "phase2b/profiling" / model / stage / workload / "phase2b_profile.json"
        return json_read(path)

    def tune(self, model, kind, candidate, shape):
        row, = (r for r in self.tuning if (r["model"], r["kind"], r["candidate"], r["case"])
                == (model, kind, candidate, shape))
        if row["correctness"] != "pass" or row["graph"] != "pass":
            raise ValueError(f"Candidate {candidate} failed on {model}/{shape}.")
        return row

    def tune_round(self, model, round_id):
        if round_id == 4:
            return self.tune(model, "decode", self.best["models"][model]["decode"], "w3")
        candidates = {1: "head-n32-s8-w4-p1-default", 2: "mma-n64-s8-w4-p1-default",
                      3: "mma-n64-s4-w4-p1-default"}
        path = self.root / f"phase2b/round_{round_id}.log"
        if not path.is_file():
            raise FileNotFoundError(f"Missing original per-round measurements: {path}")
        for line in path.read_text().splitlines():
            if not line.startswith("{'round':"):
                continue
            row = ast.literal_eval(line)
            if (row["model"], row["candidate"], row["case"]) == (model, candidates[round_id], "w3"):
                if row["correctness"] == row["graph"] == "pass":
                    return row
        raise ValueError(f"No passing original round {round_id} result for {model}")
