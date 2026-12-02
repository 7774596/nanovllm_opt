import csv
import os
from pathlib import Path
import subprocess


def cpu_list(text):
    cpus = set()
    for entry in text.strip().split(","):
        first, sep, last = entry.partition("-")
        number = int(first)
        cpus.update(range(number, int(last) + 1) if sep else [number])
    return cpus


def pin_worker(rank, override=None):
    # The UUID mask is the normal launch contract. Numeric masks use PCI order.
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"], text=True,
    )
    devices = sorted(csv.reader(output.splitlines(), skipinitialspace=True), key=lambda row: row[1])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        device = visible.split(",")[rank]
        bus = devices[int(device)][1] if device.isdecimal() else dict(devices)[device]
    else:
        bus = devices[rank][1]
    domain, bus_and_device = bus.split(":", 1)
    pci = f"{int(domain, 16):04x}:{bus_and_device.lower()}"
    node = int((Path("/sys/bus/pci/devices") / pci / "numa_node").read_text())
    target = node if override is None else override
    if target < 0:
        return {"pci_bus": pci, "gpu_numa": node, "pinned_numa": None}
    local = cpu_list(Path(f"/sys/devices/system/node/node{target}/cpulist").read_text())
    allowed = os.sched_getaffinity(0) & local
    if not allowed:
        raise ValueError(f"No allowed CPUs on NUMA node {target} for GPU {pci}")
    os.sched_setaffinity(0, allowed)
    return {"pci_bus": pci, "gpu_numa": node, "pinned_numa": target, "cpus": sorted(allowed)}
