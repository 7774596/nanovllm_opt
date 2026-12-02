"""Combine live full-run metadata with the verified checkpoint identities."""

import json
from pathlib import Path
import sys


def main():
    source, run, baseline, phase2a, optimized = sys.argv[1:]
    run = Path(run)
    env = run / "results/manifest"
    recorded = json.loads(Path(source).read_text())
    preflight = json.loads((run / "preflight.json").read_text())
    pair_path = run / "preflight_tp2.json"
    data = {
        "schema_version": 1,
        "engine": {"baseline": baseline, "phase2a": phase2a, "optimized": optimized},
        "models": recorded["models"],
        "model_files_sha256_verified_before_run": True,
        "cpu": json.loads((env / "lscpu.json").read_text()),
        "gpu_preflight": preflight,
        "tp2_preflight": json.loads(pair_path.read_text()) if pair_path.exists() else None,
        "tool_versions": (env / "tool_versions.txt").read_text().splitlines(),
        "python_environments": {name: json.loads((env / f"{name}_packages.json").read_text())
                                for name in ("nano", "vllm")},
        "raw_hardware_reports": ["nvidia_topology.txt", "nvidia_gpu_details.txt"],
    }
    (env / "run_environment.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
