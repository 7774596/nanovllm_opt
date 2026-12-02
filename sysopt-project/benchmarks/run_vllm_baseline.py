"""Measure the installed vLLM 0.30.0 reference on the same token-ID inputs."""

import logging
import os
from pathlib import Path
from time import perf_counter

from common import (
    SEED, MemorySampler, arguments, read_workload, report_run,
    save_rounds, settings, write_json,
)


def main():
    args = arguments(__doc__).parse_args()
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(Path(__file__).resolve().parents[1]))
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    assert vllm.__version__.split("+")[0] == "0.30.0", vllm.__version__
    requests, workload_hash = read_workload(args.workload)
    prompts = [{"prompt_token_ids": request["prompt_token_ids"]} for request in requests]
    params = [
        SamplingParams(temperature=0.0, seed=SEED, ignore_eos=True, detokenize=False,
                       max_tokens=request["max_tokens"])
        for request in requests
    ]
    metadata = settings(
        args, "vllm", workload_hash, enforce_eager=False, enable_prefix_caching=True,
        temperature=params[0].temperature,
        step_latency_scope="frontend wait for engine-core output; native core elapsed kept separately",
    )
    write_json(args.output / "metadata.json", metadata)
    logging.getLogger("vllm.v1.metrics.loggers").setLevel(logging.WARNING)
    llm = LLM(
        model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16", seed=SEED,
        max_model_len=4096, gpu_memory_utilization=0.9, enable_prefix_caching=True,
        disable_log_stats=False, enable_logging_iteration_details=True,
        distributed_executor_backend="mp" if args.tp == 2 else None,
    )
    engine = llm.llm_engine
    core = engine.engine_core
    config = engine.vllm_config
    metadata.update(
        cuda_runtime=torch.version.cuda,
        async_scheduling=config.scheduler_config.async_scheduling,
        max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
        max_num_seqs=config.scheduler_config.max_num_seqs,
        prefix_block_size=config.cache_config.block_size,
        attention_backend=str(config.attention_config.backend),
    )
    write_json(args.output / "metadata.json", metadata)
    original_get_output = core.get_output
    steps = []

    def timed_get_output():
        start = perf_counter()
        output = original_get_output()
        wait_s = perf_counter() - start
        stats = output.scheduler_stats
        details = stats.iteration_details if stats else None
        if details is not None and not details.is_dummy:
            prefill, decode = details.num_ctx_tokens, details.num_generation_tokens
            phase = "mixed" if prefill and decode else "prefill" if prefill else "decode"
            steps.append({
                "phase": phase, "seconds": wait_s,
                "prefill_tokens": prefill, "decode_tokens": decode,
                "prefill_sequences": details.num_ctx_requests,
                "decode_sequences": details.num_generation_requests,
                "frontend_wait_s": wait_s, "core_iteration_s": details.elapsed_ms / 1_000,
                "iteration": details.iteration_index,
            })
        return output

    core.get_output = timed_get_output
    try:
        timed_runs = []
        for i in range(-args.warmups, args.runs):
            assert engine.reset_prefix_cache(), "vLLM could not reset the prefix cache"
            steps.clear()
            with MemorySampler(metadata["gpus"]) as memory:
                start = perf_counter()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                elapsed = perf_counter() - start
            assert steps, "vLLM emitted no iteration timings"
            assert all(output.prompt_token_ids == request["prompt_token_ids"]
                       for output, request in zip(outputs, requests))
            result = report_run(requests, elapsed, list(steps), memory.peak(),
                                [len(output.outputs[0].token_ids) for output in outputs])
            result["nvml_samples"] = memory.samples
            name = f"warmup_{i + args.warmups + 1}" if i < 0 else f"run_{i + 1}"
            write_json(args.output / f"{name}.json", result)
            if i >= 0:
                timed_runs.append(result)
                save_rounds(args.output, metadata, timed_runs)
            print(f"{args.workload.stem} {name}: {elapsed:.3f}s, "
                  f"{result['output_tok_s']:.1f} generated tok/s", flush=True)
    finally:
        core.get_output = original_get_output
        core.shutdown()


if __name__ == "__main__":
    main()
