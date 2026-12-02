"""Measure Phase 2A stages on the same fixed token-ID workloads."""

import atexit
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from common import BASELINE, NANO_SOURCE, SEED, TEMPERATURE, MemorySampler
from common import arguments, read_workload, report_run, save_rounds, settings, write_json
from run_nanovllm_baseline import StepTimer, cuda_capture


ALGO = ("opt_prefix_aware_schedule", "opt_fast_block_manager")
RUNTIME = ("opt_persistent_staging", "opt_graph_logits_sampler")
OVERLAP = ("opt_async_overlap", "opt_numa_pin")
STAGES = {
    "S0_baseline": (),
    "S1_algo_sched": ALGO,
    "S2_staging_graph": ALGO + RUNTIME,
    "S3_async_numa": ALGO + RUNTIME + OVERLAP,
    "S4_greedy_parity": ALGO + RUNTIME + OVERLAP + ("opt_greedy_sampler",),
    "TP2_ipc_allreduce": ("opt_fast_tp_ipc", "opt_custom_tp_allreduce", "opt_numa_pin"),
}


class Phase2Timer(StepTimer):
    def __init__(self, engine, nvtx):
        self.runner = engine.model_runner
        super().__init__(engine, self.runner.enforce_eager, nvtx)
        for name in ("submit_decode", "read_decode"):
            setattr(self.runner, name, self.wrap(getattr(self.runner, name), "model_runner"))

    def wrap(self, original, name):
        def timed(*args, **kwargs):
            start = perf_counter()
            result = original(*args, **kwargs)
            if self.current is not None:
                self.current[name] = self.current.get(name, 0) + perf_counter() - start
            return result
        return timed


def source():
    branch = subprocess.check_output(["git", "-C", NANO_SOURCE, "branch", "--show-current"], text=True).strip()
    upstream = subprocess.check_output(["git", "-C", NANO_SOURCE, "rev-parse", "main"], text=True).strip()
    if branch != "opt/sysopt-2026fall" or upstream != BASELINE:
        raise RuntimeError("Phase 2A expects opt/sysopt-2026fall with main at bb823b3")
    changes = subprocess.check_output(["git", "-C", NANO_SOURCE, "diff", "main", "--binary"])
    commit = subprocess.check_output(["git", "-C", NANO_SOURCE, "rev-parse", "HEAD"], text=True).strip()
    files = sorted((NANO_SOURCE / "nanovllm").rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(NANO_SOURCE)).encode() + b"\0" + path.read_bytes())
    sys.path.insert(0, str(NANO_SOURCE))
    return {"branch": branch, "main_commit": upstream, "engine_commit": commit,
            "tracked_diff_sha256": hashlib.sha256(changes).hexdigest(),
            "engine_python_sha256": digest.hexdigest()}


def main(stages=STAGES, *, phase2b=False):
    parser = arguments(__doc__)
    parser.add_argument("--also-workload", action="append", type=Path, default=[])
    parser.add_argument("--stage", choices=stages, required=True)
    parser.add_argument("--numa-node", type=int)
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--limit", type=int)
    if phase2b:
        parser.add_argument("--decode-config", default="auto")
    args = parser.parse_args()
    if args.nsys and (args.also_workload or args.runs != 1):
        parser.error("Nsight mode expects one workload and one recorded round")
    repo = source()
    import torch
    from nanovllm import LLM, SamplingParams

    flags = dict.fromkeys(stages[args.stage], True)
    triton = {"triton_decode_attn_config": args.decode_config} if phase2b else {}
    greedy = flags.get("opt_greedy_sampler", False)
    temperature = 0.0 if greedy else TEMPERATURE
    torch.manual_seed(SEED)
    engine = LLM(args.model, tensor_parallel_size=args.tp, enforce_eager=args.eager,
                 max_model_len=4096, gpu_memory_utilization=0.9, numa_node_override=args.numa_node, **flags, **triton)
    atexit.unregister(engine.exit)
    try:
        nvtx = torch.cuda.nvtx.range if args.nsys else lambda _: contextlib.nullcontext()
        timer = Phase2Timer(engine, nvtx)
        for path in (args.workload, *args.also_workload):
            args.workload = path
            requests, digest = read_workload(path, args.limit)
            output = args.output / path.stem
            runner = engine.model_runner
            if phase2b:
                from dataclasses import asdict
                from nanovllm.layers.activation import SiluAndMul
                from nanovllm.layers.attention import Attention
                from nanovllm.layers.layernorm import RMSNorm

                layer = next(m for m in runner.model.modules() if isinstance(m, Attention))
                triton.update(
                    decode_config=asdict(layer.decode_config) if layer.decode_config else None,
                    fused_qkv_active=layer.fused_ops,
                    fused_add_rms_active=any(m.use_triton_add for m in runner.model.modules() if isinstance(m, RMSNorm)),
                    fused_silu_active=any(m.use_triton for m in runner.model.modules() if isinstance(m, SiluAndMul)),
                )
            metadata = settings(
                args, "nano-vllm", digest, **repo, stage=args.stage, flags=list(flags),
                temperature=temperature, numa=runner.numa, numa_node_override=args.numa_node,
                enforce_eager=args.eager, limit=args.limit, graph_batch_sizes=timer.graph_sizes,
                peer_access=runner.peer_access, kv_cache_blocks=runner.config.num_kvcache_blocks,
                tp_reduction=(
                    "one_shot" if runner.reducer is not None and runner.reducer.buffer is not None else "nccl"
                ) if args.tp > 1 else None,
                nccl_algo=os.environ.get("NCCL_ALGO"), nccl_proto=os.environ.get("NCCL_PROTO"),
                **triton,
            )
            write_json(output / "metadata.json", metadata)
            params = [SamplingParams(temperature=temperature, ignore_eos=True,
                                     max_tokens=row["max_tokens"]) for row in requests]
            rounds = []
            for i in range(-args.warmups, args.runs):
                assert engine.is_finished() and not engine.scheduler.block_manager.used_block_ids
                engine.scheduler.block_manager.hash_to_block_id.clear()
                torch.manual_seed(SEED)
                timer.steps = []
                engine.overlapped_steps = 0
                tokens = {}
                with MemorySampler(metadata["gpus"]) as memory, engine.decode_pipeline():
                    with cuda_capture(torch, args.nsys and i >= 0):
                        start = perf_counter()
                        for request, sp in zip(requests, params):
                            engine.add_request(request["prompt_token_ids"], sp)
                        while not engine.is_finished():
                            tokens.update(timer.run())
                        elapsed = perf_counter() - start
                completions = [tokens[key] for key in sorted(tokens)]
                result = report_run(requests, elapsed, timer.steps, memory.peak(), list(map(len, completions)))
                result.update(
                    overlapped_decode_pairs=engine.overlapped_steps,
                    completion_sha256=hashlib.sha256(json.dumps(completions).encode()).hexdigest(),
                    nvml_samples=memory.samples,
                )
                name = f"warmup_{i + args.warmups + 1}" if i < 0 else f"run_{i + 1}"
                write_json(output / f"{name}.json", result)
                if i >= 0:
                    rounds.append(result)
                    save_rounds(output, metadata, rounds)
                print(f"{args.stage} {path.stem} {name}: {elapsed:.3f}s, {result['output_tok_s']:.1f} output tok/s, "
                      f"{result['computed_prefill_tokens']} computed prompt tokens, "
                      f"{engine.overlapped_steps} overlapped pairs", flush=True)
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
