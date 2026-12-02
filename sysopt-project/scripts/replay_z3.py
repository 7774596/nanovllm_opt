"""Replay saved SMT-LIB2 with a separate Z3 CLI and check every verdict."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    z3 = os.environ.get("Z3_CLI", "z3")
    version = subprocess.check_output([z3, "--version"], text=True).strip()
    if version.split()[2] != summary["z3_version"]:
        raise SystemExit(f"Z3 CLI/Python version mismatch: {version}")
    checks = []
    for row in summary["checks"]:
        queries = [("smtlib2", row["expected_status"])]
        if "minimality_smtlib2" in row:
            queries.append(("minimality_smtlib2", "unsat"))
        for field, expected in queries:
            result = subprocess.run([z3, "-in", "-smt2"], input=row[field], text=True,
                                    capture_output=True, check=True, timeout=60)
            actual = result.stdout.strip()
            checks.append({"id": row["id"], "query": field, "expected": expected,
                           "actual": actual, "passed": actual == expected})
    passed = sum(check["passed"] for check in checks)
    args.output.write_text(json.dumps({"z3_cli": version, "passed": passed,
                                       "total": len(checks), "queries": checks}, indent=2) + "\n")
    print(f"{passed}/{len(checks)} Z3 CLI replays matched.")
    if summary["passed"] != 56 or summary["total"] != 56 or passed != 63 or len(checks) != 63:
        raise SystemExit("Formal suite or CLI replay count differs from the archived result.")


if __name__ == "__main__":
    main()
