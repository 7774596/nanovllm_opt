"""Build or verify the submission manifest without importing CUDA packages."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/environment_manifest.json"
ENGINE = Path(os.environ.get("SYSOPT_ENGINE_REPO", "/data/sza/nanovllm/src/nano-vllm"))
MODELS = {
    "Qwen3-0.6B": Path(os.environ.get("SYSOPT_QWEN_MODEL", "/data/sza/model/Qwen3-0.6B")),
    "Meta-Llama-3.1-8B": Path(os.environ.get("SYSOPT_LLAMA_MODEL", "/data/sza/model/Meta-Llama-3.1-8B")),
}
BASE = "bb823b3e06983d71485a8e1f23715ebd87d98ef8"
PHASE2A = "506416d4939861fc90b2ad2d6ef181666d67b98b"
OPT = "e2cfc12cc64a58a7e6e901c953e19e86eddaebfe"
PATHS = (
    "artifacts/nanovllm-engine.bundle", "artifacts/nanovllm-sysopt-2026fall.patch",
    "results/manifest/*", "results/baseline_summary.csv", "results/decode_roofline.csv",
    "results/phase2a/summary.csv", "results/phase2a/verification.json",
    "results/phase2a/correctness/*.json", "results/phase2b/end_to_end_summary.csv",
    "results/phase2b/ai_search_trajectory.csv", "results/phase2b/best_configs.json",
    "results/phase2b/round_*.log", "results/phase3_z3/*.json", "docs/phase*.md",
    "results/profiling/**/nsys_summary.json", "results/profiling/**/host_summary.json",
    "results/phase2a/profiling/**/nsys_summary.json",
    "results/phase2b/profiling/**/nsys_summary.json", "results/phase2b/tests/*.json",
    "results/phase2b/profiling/**/phase2b_profile.json",
    "results/phase2b/qwen_tp2/*/gpu.json",
    "results/phase2b/qwen_tp2/S6_tp2/termination.json",
    "results/phase2b/qwen_tp2/S6_tp2_diagnostic/launch.log",
    "workloads/**/*.json", "ai_tuner/candidates_log.json", "ai_tuner/prompt_template.md",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition, description):
    if not condition:
        raise SystemExit(f"Manifest verification failed: {description}")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ENGINE), *args], text=True).strip()


def build():
    environment = load(ROOT / "results/manifest/environment.json")
    z3 = load(ROOT / "results/phase3_z3/z3_verification_summary.json")
    models = {}
    for name, path in MODELS.items():
        config = load(path / "config.json")
        check(config == environment["model_configs"][name], f"archived {name} config")
        file_types = ("*.safetensors", "*.safetensors.index.json", "config.json",
                      "generation_config.json", "tokenizer*.json", "special_tokens_map.json",
                      "merges.txt", "vocab.json")
        files = sorted(p for pattern in file_types for p in path.glob(pattern))
        models[name] = {"path": str(path), "config": config,
                        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                                  for p in files}}
    evidence = {}
    for pattern in PATHS:
        matches = sorted(ROOT.glob(pattern))
        check(matches, f"no matches for {pattern}")
        evidence.update({str(p.relative_to(ROOT)): sha256(p) for p in matches if p.is_file()})
    verified = load(ROOT / "results/manifest/verification.json")
    data = {
        "schema_version": 1,
        "engine": {"origin": git("remote", "get-url", "origin"),
                   "baseline_commit": BASE, "phase2a_commit": PHASE2A, "optimized_commit": OPT,
                   "baseline_tree": git("rev-parse", f"{BASE}^{{tree}}"),
                   "optimized_tree": git("rev-parse", f"{OPT}^{{tree}}")},
        "phase1_environment": environment,
        "phase1_verification": verified,
        "hardware_records": [str(p.relative_to(ROOT)) for p in sorted((ROOT / "results/manifest").glob("*.txt"))],
        "z3": {"version": z3["z3_version"], "python": z3["python"],
               "cli": subprocess.check_output([os.environ.get("Z3_CLI", "z3"), "--version"], text=True).strip(),
               "suite": "results/phase3_z3/z3_verification_summary.json"},
        "models": models,
        "evidence_sha256": evidence,
    }
    MANIFEST.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def verify(with_models):
    manifest = load(MANIFEST)
    check(manifest["schema_version"] == 1, "schema version")
    engine = manifest["engine"]
    for key, expected in (("baseline_commit", BASE), ("phase2a_commit", PHASE2A),
                          ("optimized_commit", OPT)):
        check(engine[key] == expected, key)
    for name, expected in manifest["evidence_sha256"].items():
        path = ROOT / name
        check(path.is_file() and sha256(path) == expected, name)
    for name, row in manifest["models"].items():
        check(row["config"] == manifest["phase1_environment"]["model_configs"][name], name)
        if with_models:
            for file, entry in row["files"].items():
                path = MODELS[name] / file
                check(path.is_file() and path.stat().st_size == entry["bytes"]
                      and sha256(path) == entry["sha256"], str(path))
    print(f"Manifest verified: {len(manifest['evidence_sha256'])} archived files"
          + (" and local model fingerprints." if with_models else "."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--check-models", action="store_true")
    args = parser.parse_args()
    if args.build:
        build()
    verify(args.check_models)
