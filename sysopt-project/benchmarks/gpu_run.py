"""Guard each benchmark process with live GPU eligibility checks."""

import argparse
import csv
import datetime
import fcntl
import os
import re
import subprocess
from pathlib import Path

from common import write_json


FIELDS = {
    "index": "index", "uuid": "uuid", "name": "name", "pci_bus_id": "pci.bus_id",
    "memory_used_mib": "memory.used", "memory_total_mib": "memory.total",
    "sm_mhz": "clocks.current.sm", "sm_max_mhz": "clocks.max.sm",
    "memory_mhz": "clocks.current.memory", "memory_max_mhz": "clocks.max.memory",
    "temperature_c": "temperature.gpu", "pstate": "pstate",
    "driver": "driver_version", "utilization_percent": "utilization.gpu",
}


def command(*args):
    return subprocess.check_output(args, text=True)


def csv_rows(query, fields):
    output = command("nvidia-smi", query + "=" + ",".join(fields), "--format=csv,noheader,nounits")
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def snapshot():
    gpus = [dict(zip(FIELDS, row)) for row in csv_rows("--query-gpu", FIELDS.values())]
    apps = [
        dict(zip(("gpu_uuid", "pid", "memory_mib"), row))
        for row in csv_rows("--query-compute-apps", ("gpu_uuid", "pid", "used_gpu_memory"))
    ]
    return {
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpus": gpus,
        "compute_apps": apps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="One H800 index or a comma-separated pair")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    indices = args.gpus.split(",")
    if (len(indices) not in (1, 2) or len(set(indices)) != len(indices)
            or any(not re.fullmatch(r"0|[1-9][0-9]*", index) for index in indices)):
        parser.error("--gpus requires one physical index or two distinct comma-separated indices")
    launch = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not launch:
        parser.error("a command is required after --")
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(os.environ.get("SYSOPT_GPU_LOCK",
                               Path(__file__).resolve().parents[1] / ".tmp" / "gpu.lock"))
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        topology = re.sub(r"\x1b\[[0-9;]*m", "", command("nvidia-smi", "topo", "-m"))
        before = snapshot()
        available = {gpu["index"]: gpu for gpu in before["gpus"]}
        missing = [index for index in indices if index not in available]
        if missing:
            parser.error(f"Unknown GPU indices: {', '.join(missing)}")
        selected = [dict(available[index]) for index in indices]
        active_uuids = {app["gpu_uuid"] for app in before["compute_apps"]}
        num_gpus = len(available)
        for gpu in selected:
            index = int(gpu["index"])
            row = next(row for line in topology.splitlines() if (row := line.split())
                       and row[0] == f"GPU{index}" and row[index + 1] == "X")
            cpu_affinity, numa_affinity, _ = row[-3:]
            gpu.update(cpu_affinity=cpu_affinity, numa_affinity=numa_affinity,
                       links={str(i): row[i + 1] for i in range(num_gpus)})
        details = {"before": before, "selected": selected, "topology": topology, "command": launch}
        write_json(args.metadata, details)
        for gpu in selected:
            if ("H800" not in gpu["name"] or int(gpu["memory_used_mib"]) >= 1000
                    or gpu["uuid"] in active_uuids):
                raise SystemExit(f"GPU {gpu['index']} failed eligibility check: {gpu}")
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu["uuid"] for gpu in selected)
        env["PHASE1_GPU_METADATA"] = str(args.metadata.resolve())
        print(f"Selected H800s: {env['CUDA_VISIBLE_DEVICES']}", flush=True)
        result = subprocess.run(launch, env=env)
        details.update(returncode=result.returncode, after=snapshot())
        write_json(args.metadata, details)
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
