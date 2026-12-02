"""Record the host and model/checkpoint metadata without starting CUDA."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import pickletools
import platform
import re
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

from common import MODEL, NANO_SOURCE, write_json
from gpu_run import snapshot


LLAMA = Path("/data/sza/model/Meta-Llama-3.1-8B")
FP8 = Path("/data/sza/model/Meta-Llama-3.1-8B-FP8")
BOLT = Path("/data/sza/llvm-bolt")


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def installed():
    import torch

    pattern = re.compile(
        r"torch|cuda|triton|flash.attn|flashinfer|transformers|nccl|nano.vllm|^vllm$|xxhash"
    )
    return {
        "executable": sys.executable,
        "python": sys.version,
        "cuda_runtime": torch.version.cuda,
        "packages": {
            name: dist.version for dist in importlib.metadata.distributions()
            if pattern.search(name := dist.metadata["Name"].lower())
        },
    }


def checkpoint_tensors():
    files = sorted(FP8.glob("pytorch_model-*.bin"))
    artifacts = {}
    for path in files:
        with zipfile.ZipFile(path) as archive:
            data = archive.read(next(name for name in archive.namelist() if name.endswith("/data.pkl")))
        globals_seen = set()
        interesting_fields = set()
        for opcode, value, _ in pickletools.genops(data):
            if opcode.name == "GLOBAL":
                globals_seen.add(value)
            elif isinstance(value, str) and (
                "scale" in value or value in {"qdata", "mm_config", "act_quant_kwargs"}
            ):
                interesting_fields.add(value)
        artifacts[path.name] = {
            "pickle_globals": sorted(globals_seen),
            "quantization_fields": sorted(interesting_fields),
        }
    index = json.loads((FP8 / "pytorch_model.bin.index.json").read_text())
    return {
        "files": [str(path) for path in files],
        "serialization_metadata": artifacts,
        "quantization_related_keys": [
            key for key in index["weight_map"] if re.search(r"scale|quant|amax", key)
        ],
        "index_metadata": index.get("metadata"),
    }


def qwen_weights():
    path = Path(MODEL) / "model.safetensors"
    with path.open("rb") as handle:
        header_bytes = struct.unpack("<Q", handle.read(8))[0]
        tensors = json.loads(handle.read(header_bytes))
        tensors.pop("__metadata__", None)
        tied = ["model.embed_tokens.weight", "lm_head.weight"]
        hashes = {}
        for key in tied:
            if key not in tensors:
                continue
            first, last = tensors[key]["data_offsets"]
            handle.seek(8 + header_bytes + first)
            digest = hashlib.sha256()
            remaining = last - first
            while remaining:
                data = handle.read(min(remaining, 16 * 2**20))
                if not data:
                    raise ValueError(f"Incomplete tensor {key}")
                digest.update(data)
                remaining -= len(data)
            hashes[key] = digest.hexdigest()

        def size(key):
            first, last = tensors[key]["data_offsets"]
            return last - first

        unique = sum(size(key) for key in tensors if key != "lm_head.weight")
        return {
            "file": str(path),
            "checkpoint_tensor_bytes": sum(size(key) for key in tensors),
            "tied_model_weight_bytes": unique,
            "embedding_and_head_sha256": hashes,
        }


def repos():
    return {
        str(path): {
            "head": run("git", "-C", path, "rev-parse", "HEAD"),
            "status_short": run("git", "-C", path, "status", "--short"),
        }
        for path in (NANO_SOURCE, BOLT)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.packages:
        print(json.dumps(installed()))
        return
    if args.output is None:
        parser.error("--output is required")
    args.output.mkdir(parents=True, exist_ok=True)
    commands = {
        "lscpu": ["lscpu", "-J"],
        "nvidia_gpu_details": ["nvidia-smi", "-q", "-i", "0,4"],
        "nvidia_topology": ["nvidia-smi", "topo", "-m"],
        "nvidia_p2p_read": ["nvidia-smi", "topo", "-p2p", "r"],
        "nvidia_p2p_write": ["nvidia-smi", "topo", "-p2p", "w"],
    }
    for name, command in commands.items():
        output = re.sub(r"\x1b\[[0-9;]*m", "", run(*command))
        (args.output / f"{name}.txt").write_text(output + "\n")
    vllm = json.loads(run(os.environ["PHASE1_VLLM_PYTHON"], __file__, "--packages"))
    configs = {path.name: json.loads((path / "config.json").read_text())
               for path in (Path(MODEL), LLAMA, FP8)}
    data = {
        "kernel": platform.release(),
        "host": platform.node(),
        "cpu_affinity_allowed": sorted(os.sched_getaffinity(0)),
        "software": {
            "nano": installed(), "vllm": vllm, "nsys": run("nsys", "--version"),
            "perf": run("perf", "--version"), "nvcc": run("nvcc", "--version"),
            "perf_event_paranoid": int(Path("/proc/sys/kernel/perf_event_paranoid").read_text()),
        },
        "repos": repos(),
        "gpu_snapshot": snapshot(),
        "model_configs": configs,
        "qwen_weights": qwen_weights(),
        "llama_fp8_checkpoint": checkpoint_tensors(),
    }
    write_json(args.output / "environment.json", data)


if __name__ == "__main__":
    main()
