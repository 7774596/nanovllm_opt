"""Categorize Nsight Systems reports and measure per-device activity intervals."""

import argparse
import csv
import json
import re
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path


def category(name):
    name = name.lower()
    rules = (
        ("NCCL AllReduce", r"nccl.*all.?reduce|all.?reduce.*nccl"),
        ("NCCL other collectives", r"nccl"),
        ("KV cache store", r"store_kvcache"),
        ("FlashAttention", r"flash_fwd|flash_attn|flash_split|flash::"),
        ("Sampler", r"sampl|softmax|argmax|exponential|multinomial"),
        ("Linear / GEMM", r"cutlass|cublas|gemm|gemv|matmul|^nvjet_|xmma"),
        ("Memory / fill / zero / misc", r"memcpy|memset|copy_kernel|fill_|zero_|indexselect|index_select"),
        ("Norm / RoPE / activation", r"rms_norm|rmsnorm|rope|rotary|silu|elementwise|triton|inductor"),
    )
    for label, pattern in rules:
        if re.search(pattern, name):
            return label
    return "Memory / fill / zero / misc"


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def read_report(directory, report):
    path = directory / f"nsys_{report}.csv"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def union_length(intervals):
    total, previous_end = 0, 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return total


def device_activity(database, steps, gpus):
    with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        windows = connection.execute(
            """SELECT n.start, n.end
               FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
               WHERE COALESCE(n.text, s.value) = 'phase1_measurement' AND n.end > n.start"""
        ).fetchall()
        if len(windows) != 1:
            raise ValueError(f"Expected one timed NVTX range, found {len(windows)}")
        start, end = windows[0]
        duration = end - start
        markers = connection.execute(
            """SELECT n.start, n.end
               FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
               WHERE COALESCE(n.text, s.value) = 'nano_step' AND n.end > n.start
                 AND n.start >= ? AND n.end <= ? ORDER BY n.start""", (start, end)
        ).fetchall()
        if len(markers) != len(steps):
            raise ValueError(f"Profile has {len(markers)} NVTX steps, runner recorded {len(steps)}")
        ends = [right for _, right in markers]
        phase_duration = defaultdict(int)
        for (left, right), step in zip(markers, steps):
            phase_duration[step["phase"]] += right - left

        per_device = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        kernel_times = defaultdict(int)
        for suffix in ("KERNEL", "MEMCPY", "MEMSET"):
            table = f"CUPTI_ACTIVITY_KIND_{suffix}"
            if table not in tables:
                continue
            if suffix == "KERNEL":
                query = f"""SELECT k.deviceId, k.start, k.end, s.value FROM {table} k
                            LEFT JOIN StringIds s ON k.demangledName = s.id
                            WHERE k.end > ? AND k.start < ?"""
            else:
                query = f"SELECT deviceId, start, end, NULL FROM {table} WHERE end > ? AND start < ?"
            for device, event_start, event_end, name in connection.execute(query, (start, end)):
                per_device[device]["all"][suffix].append((max(event_start, start), min(event_end, end)))
                idx = bisect_right(ends, event_start)
                while idx < len(markers) and markers[idx][0] < event_end:
                    left, right = markers[idx]
                    interval = (max(left, event_start), min(right, event_end))
                    phase = steps[idx]["phase"]
                    per_device[device][phase][suffix].append(interval)
                    if name:
                        kernel_times[(device, phase, category(name))] += interval[1] - interval[0]
                    idx += 1
        physical_gpus = {}
        if "TARGET_INFO_GPU" in tables:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(TARGET_INFO_GPU)")}
            if {"id", "uuid", "memoryBandwidth"} <= columns:
                for device, uuid, bandwidth in connection.execute(
                    "SELECT id, uuid, memoryBandwidth FROM TARGET_INFO_GPU"
                ):
                    physical_gpus[device] = (uuid.hex() if isinstance(uuid, bytes) else uuid, bandwidth)
        # CUPTI can use CUDA ordinals after masking while TARGET_INFO_GPU lists
        # every physical GPU. The launcher preserves UUID order in the mask.
        selected_indices = [int(gpu["index"]) for gpu in gpus]
        if set(per_device) == set(range(len(gpus))):
            trace_to_physical = dict(enumerate(selected_indices))
        elif set(per_device) == set(selected_indices):
            trace_to_physical = {index: index for index in selected_indices}
        else:
            raise ValueError(f"Unexpected CUDA device IDs: {list(per_device)}")
        rows = []
        for device, phases in sorted(per_device.items()):
            physical_index = trace_to_physical[device]
            uuid, bandwidth = physical_gpus.get(physical_index, (None, None))
            for phase, events in phases.items():
                kernels = events["KERNEL"]
                kernel_ns = sum(right - left for left, right in kernels)
                active_ns = union_length(kernels + events["MEMCPY"] + events["MEMSET"])
                wall = duration if phase == "all" else phase_duration[phase]
                rows.append({
                    "trace_device_id": device,
                    "gpu_index": physical_index,
                    "gpu_uuid": f"GPU-{uuid}" if uuid else None,
                    "phase": phase,
                    "device_peak_memory_bandwidth_bytes_per_s": bandwidth,
                    "wall_ns": wall,
                    "kernel_events": len(kernels),
                    "kernel_sum_ns": kernel_ns,
                    "kernel_sum_to_wall": kernel_ns / wall,
                    "kernel_union_to_wall": union_length(kernels) / wall,
                    "kernel_or_memop_union_to_wall": active_ns / wall,
                    "no_kernel_or_memop_to_wall": 1 - active_ns / wall,
                })
        if not rows:
            raise ValueError("Timed Nsight range includes no GPU activities")
        memcpy_rows = []
        if {"CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_MEMCPY"} <= tables:
            memcpy_rows = [
                dict(zip(("direction", "host_api", "calls", "host_api_ns", "device_copy_ns", "bytes"), row))
                for row in connection.execute("""
                    SELECT kind.label, name.value, COUNT(*), SUM(r.end - r.start),
                           SUM(m.end - m.start), SUM(m.bytes)
                    FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
                        ON m.correlationId = r.correlationId AND m.globalPid = (r.globalTid & ~16777215)
                    JOIN ENUM_CUDA_MEMCPY_OPER kind ON m.copyKind = kind.id
                    JOIN StringIds name ON r.nameId = name.id
                    WHERE m.end > ? AND m.start < ? AND name.value LIKE '%Memcpy%'
                    GROUP BY kind.label, name.value ORDER BY sum(r.end-r.start) DESC
                    """, (start, end))
            ]
        phase_kernels = [
            {"trace_device_id": device, "phase": phase, "category": label, "time_ns": time_ns}
            for (device, phase, label), time_ns in sorted(kernel_times.items())
        ]
        return duration, rows, phase_kernels, memcpy_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    kernels = sorted(read_report(directory, "cuda_gpu_kern_sum"),
                     key=lambda row: int(row["Total Time (ns)"]), reverse=True)
    total = 0
    by_category = defaultdict(lambda: {"time_ns": 0, "instances": 0})
    for row in kernels:
        row["category"] = category(row["Name"])
        time_ns = int(row["Total Time (ns)"])
        by_category[row["category"]]["time_ns"] += time_ns
        by_category[row["category"]]["instances"] += int(row["Instances"])
        total += time_ns
    categories = sorted(
        [{"category": name, **stats, "kernel_time_share": stats["time_ns"] / total}
         for name, stats in by_category.items()],
        key=lambda row: row["time_ns"], reverse=True,
    )
    write_csv(directory / "kernel_categories.csv", categories)
    write_csv(directory / "kernels_classified.csv", kernels)
    baseline = json.loads((directory / "run_1.json").read_text())
    settings = json.loads((directory / "metadata.json").read_text())
    duration, devices, phase_kernels, memcpy = device_activity(
        directory / "trace.sqlite", baseline["steps"], settings["gpus"]
    )
    all_devices = [row for row in devices if row["phase"] == "all"]
    expected_uuids = {gpu["uuid"] for gpu in settings["gpus"]}
    traced_uuids = {row["gpu_uuid"] for row in all_devices}
    if expected_uuids != traced_uuids:
        raise ValueError(f"Expected {expected_uuids}, traced {traced_uuids}")
    write_csv(directory / "gpu_activity.csv", devices)
    write_csv(directory / "gpu_phase_kernel_categories.csv", phase_kernels)
    write_csv(directory / "cuda_memcpy_correlated.csv", memcpy)
    result = {
        "timed_nvtx_range_ns": duration,
        "runner_wall_s": baseline["elapsed_s"],
        "report_total_kernel_ns_all_ranks": total,
        "all_ranks_kernel_sum_to_wall": total / duration,
        "per_device": all_devices,
        "per_device_per_phase": devices,
        "categories": categories,
        "top_10_kernels": kernels[:10],
        "top_10_cuda_api": read_report(directory, "cuda_api_sum")[:10],
        "memory_operations": read_report(directory, "cuda_gpu_mem_time_sum"),
        "correlated_memcpy": memcpy,
    }
    (directory / "nsys_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(directory, [(row["trace_device_id"], round(row["kernel_or_memop_union_to_wall"], 3))
                      for row in all_devices])


if __name__ == "__main__":
    main()
