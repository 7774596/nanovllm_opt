import argparse
import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import threading
from pathlib import Path
from time import perf_counter


MODEL = os.getenv("SYSOPT_QWEN_MODEL", "/data/sza/model/Qwen3-0.6B")
NANO_SOURCE = Path(os.getenv("SYSOPT_ENGINE_REPO", "/data/sza/nanovllm/src/nano-vllm"))
BASELINE = "bb823b3e06983d71485a8e1f23715ebd87d98ef8"
TEMPERATURE = 1e-4
SEED = 42


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    return parser


def read_workload(path, limit=None):
    raw = path.read_bytes()
    requests = json.loads(raw)[:limit]
    assert requests and all(
        request["prompt_token_ids"] and request["max_tokens"] > 0 for request in requests
    )
    return requests, hashlib.sha256(raw).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def settings(args, engine, workload_hash, **kwargs):
    gpu_metadata = json.loads(Path(os.environ["PHASE1_GPU_METADATA"]).read_text())
    assert len(gpu_metadata["selected"]) == args.tp
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(
        gpu["uuid"] for gpu in gpu_metadata["selected"]
    )
    names = ["torch", "transformers", "triton", "flash-attn", "nvidia-nccl-cu12", engine]
    distributions = {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in importlib.metadata.distributions()
    }
    return {
        "engine": engine,
        "versions": {name: distributions.get(name) for name in names},
        "model": args.model,
        "workload": str(args.workload.resolve()),
        "workload_sha256": workload_hash,
        "tp": args.tp,
        "warmups": args.warmups,
        "timed_runs": args.runs,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "ignore_eos": True,
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.9,
        "gpu_run_metadata": os.environ["PHASE1_GPU_METADATA"],
        "gpus": gpu_metadata["selected"],
        **kwargs,
    }


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "mean": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def report_run(requests, elapsed, steps, peak, expected_outputs):
    prompt = sum(len(request["prompt_token_ids"]) for request in requests)
    completion = sum(request["max_tokens"] for request in requests)
    assert expected_outputs == [request["max_tokens"] for request in requests]
    stats = {}
    for phase in ("prefill", "decode", "mixed", "other"):
        group = [step for step in steps if step["phase"] == phase]
        seconds = sum(step["seconds"] for step in group)
        stats[phase] = {
            "steps": len(group),
            "seconds": seconds,
            "latency_ms": distribution([step["seconds"] * 1e3 for step in group]),
            "components_seconds": {
                name: sum(step.get(name, 0) for step in group)
                for name in ("schedule", "model_runner", "postprocess")
            },
        }
    prefill_tokens = sum(step.get("prefill_tokens", 0) for step in steps)
    decode_tokens = sum(step.get("decode_tokens", 0) for step in steps)
    prefill_seconds = stats["prefill"]["seconds"] + stats["mixed"]["seconds"]
    decode_seconds = stats["decode"]["seconds"] + stats["mixed"]["seconds"]
    return {
        "elapsed_s": elapsed,
        "request_count": len(requests),
        "logical_prompt_tokens": prompt,
        "generated_tokens": completion,
        "computed_prefill_tokens": prefill_tokens,
        "decode_step_tokens": decode_tokens,
        "prefill_tok_s": prefill_tokens / prefill_seconds if prefill_seconds else None,
        "decode_tok_s": decode_tokens / decode_seconds if decode_seconds else None,
        "output_tok_s": completion / elapsed,
        "total_tok_s": (prompt + completion) / elapsed,
        "step_count": len(steps),
        "peak_gpu_memory_mib": peak,
        "phase_stats": stats,
        "steps": steps,
    }


def save_rounds(output, metadata, runs):
    fields = (
        "elapsed_s", "prefill_tok_s", "decode_tok_s", "output_tok_s",
        "total_tok_s", "step_count", "computed_prefill_tokens", "decode_step_tokens",
    )
    summary = {
        field: distribution([run[field] for run in runs if run[field] is not None])
        for field in fields
    }
    summary["peak_gpu_memory_mib"] = {
        gpu["uuid"]: distribution([run["peak_gpu_memory_mib"][gpu["uuid"]] for run in runs])
        for gpu in metadata["gpus"]
    }
    summary["phase_stats"] = {
        phase: {
            **{
                field: distribution([run["phase_stats"][phase][field] for run in runs])
                for field in ("steps", "seconds")
            },
            "latency_ms": {
                key: distribution([run["phase_stats"][phase]["latency_ms"][key]
                                   for run in runs if run["phase_stats"][phase]["latency_ms"]])
                for key in ("mean", "p50", "p95")
            },
        }
        for phase in ("prefill", "decode", "mixed", "other")
    }
    write_json(output / "summary.json", {"metadata": metadata, "timed_runs": len(runs), "summary": summary})


class MemorySampler:
    """Sample whole-device NVML memory for all selected ranks at 20 Hz."""

    class Memory(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]

    def __init__(self, gpus):
        self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self.check(self.nvml.nvmlInit_v2())
        self.handles = {}
        for gpu in gpus:
            handle = ctypes.c_void_p()
            self.check(self.nvml.nvmlDeviceGetHandleByUUID(gpu["uuid"].encode(), ctypes.byref(handle)))
            self.handles[gpu["uuid"]] = handle
        self.samples = []
        self.stop = threading.Event()

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML error code {code}")

    def sample(self):
        used_mib = {}
        for uuid, handle in self.handles.items():
            memory = self.Memory()
            self.check(self.nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
            used_mib[uuid] = memory.used / 2**20
        self.samples.append({"timestamp_monotonic": perf_counter(), "used_mib": used_mib})

    def poll(self):
        while not self.stop.wait(0.05):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()
        self.check(self.nvml.nvmlShutdown())

    def peak(self):
        return {uuid: max(sample["used_mib"][uuid] for sample in self.samples)
                for uuid in self.handles}


@contextlib.contextmanager
def perf_window():
    control = os.environ.get("PHASE1_PERF_CONTROL")
    if not control:
        yield
        return
    with open(control, "w", buffering=1) as commands, open(control + ".ack") as ack:
        def send(command):
            commands.write(command + "\n")
            response = ack.readline()
            if response.strip("\0\r\n") != "ack":
                raise RuntimeError(f"perf did not acknowledge {command}: {response!r}")

        send("enable")
        try:
            yield
        finally:
            send("disable")
