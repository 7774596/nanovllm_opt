"""Export cProfile functions and workload-scoped perf counters."""

import argparse
import csv
import json
import pstats
from pathlib import Path


FOCUS = {
    "schedule", "postprocess", "prepare_decode", "prepare_prefill", "prepare_sample",
    "prepare_block_tables", "compute_hash", "can_allocate", "allocate", "hash_blocks",
    "write_shm", "read_shm", "wait", "set", "run_model",
}


def parse_profile(path):
    stats = pstats.Stats(str(path))
    rows = [
        {
            "source": key[0], "line": key[1], "function": key[2],
            "primitive_calls": values[0], "total_calls": values[1],
            "self_s": values[2], "cumulative_s": values[3],
        }
        for key, values in stats.stats.items()
    ]
    rows.sort(key=lambda row: row["self_s"], reverse=True)
    with path.with_suffix(".csv").open("w", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    return {
        "profiled_thread_wall_s": stats.total_tt,
        "top_20_by_self": rows[:20],
        "focus": [
            row for row in rows if row["function"] in FOCUS
            or any(text in row["function"] for text in ("tolist", "_pickle", "exponential", "replay"))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    ranks = {path.stem: parse_profile(path) for path in sorted((directory / "cprofile").glob("*.prof"))}
    perf_path = directory / "perf" / "perf_stat.csv"
    counters = {}
    with perf_path.open(newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 5 and row[2].endswith(":u"):
                counters[row[2]] = {
                    "value": int(row[0]) if row[0].isdigit() else row[0],
                    "event_runtime_ns": int(row[3]),
                    "percent_running": float(row[4]),
                }
    if len(counters) != 6:
        raise ValueError(f"Expected six perf counters in {perf_path}, got {counters}")
    (directory / "host_summary.json").write_text(
        json.dumps({"cprofile_ranks": ranks, "perf_stat": counters}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
