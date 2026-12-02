#!/home/sza/anaconda3/bin/python
"""Run all four verification modules and emit replayable SMT-LIB in JSON."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Keep direct invocation equivalent to the shell helper.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import z3

import verify_block_manager
import verify_fused_kernels
import verify_mutations
import verify_slot_mapping
from smt_checks import run


TIMEOUT_MS = 30_000
RESULT = Path(__file__).resolve().parents[1] / "results" / "phase3_z3" / "z3_verification_summary.json"
MODULES = (verify_slot_mapping, verify_block_manager, verify_fused_kernels, verify_mutations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULT)
    output = parser.parse_args().output
    started = perf_counter()
    results = []
    for module in MODULES:
        for check in module.check_cases():
            result = run(check, TIMEOUT_MS)
            result["module"] = module.__name__
            results.append(result)
            labels = {"proof": "PROVED", "mutation": "CAUGHT", "source_limit": "EXPOSED",
                      "reachability": "REACHABLE"}
            label = labels[check.kind] if result["passed"] else "FAIL"
            print(f"{check.id:<17s} {result['status']:<7s} {label:<9s} "
                  f"{result['solver_time_ms']:9.3f} ms  {check.name}", flush=True)
            if "counterexample" in result:
                print(f"  {json.dumps(result['counterexample'], sort_keys=True)}", flush=True)
            if "reason_unknown" in result:
                print(f"  {result['reason_unknown']}", flush=True)

    passed = sum(result["passed"] for result in results)
    summary = {
        "schema_version": 1,
        "z3_version": z3.get_version_string(),
        "python": sys.executable,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "solver_timeout_ms": TIMEOUT_MS,
        "passed": passed,
        "total": len(results),
        "duration_ms": round((perf_counter() - started) * 1000, 3),
        "bmc": {"max_depth": verify_block_manager.STEPS,
                "physical_block_capacity": [1, verify_block_manager.MAX_BLOCKS],
                "request_count": verify_block_manager.REQUESTS,
                "max_logical_pages_per_request": verify_block_manager.TABLE_WIDTH,
                "block_size": verify_block_manager.BLOCK_SIZE},
        "checks": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    print(f"{passed}/{len(results)} checks passed. {output}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
