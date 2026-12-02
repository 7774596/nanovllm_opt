# Cross-Layer LLM Inference Optimization on nano-vLLM

This Systems Optimization course project extends nano-vLLM with opt-in prefix-aware scheduling and KV block management, host–GPU overlap and NUMA-aware tensor parallelism, and Hopper Triton kernels for fused QKV operations and Split-KV paged decode attention. It adds Llama 3.1 support, an AI-assisted kernel tuner, and a Z3 suite for inference invariants.

## Benchmark highlights

- **Single H800.** The fully optimized `S6` configuration improves median offline output throughput by **2.0% to 12.9%** over vLLM 0.30.0 across Qwen3-0.6B workloads W1–W3 and Llama-3.1-8B workloads W2–W3. It is **7.7% to 37.4%** faster than the nano-vLLM CUDA Graph baseline `S0` and up to **3.71×** as fast as the Phase 1 eager baseline. The graph and eager baseline comparisons include the change to greedy sampling.
- **Two H800s.** The NCCL configuration improves Qwen3-0.6B TP=2 output throughput by **10.9% to 21.6%** over `S0` on the measured cross-NUMA pair.
- **Triton tuning.** A four-round AI-assisted search reaches **2.429 TB/s** on Qwen3 and **2.329 TB/s** on Llama 3.1 in the W3 decode microbenchmarks, measured as effective logical KV read bandwidth.
- **Formal verification.** Z3 passes **56/56 checks**, with matching results on **63/63 independent CLI replays**. The checks cover slot mapping, block management, and fused-kernel indexing.

## Reports and artifacts

- [Full research report (Chinese)](sysopt-project/docs/FINAL_RESEARCH_REPORT.md) · [Project README and reproduction setup](sysopt-project/README.md) · [Summary experiment tables](sysopt-project/artifacts/summary_tables.md)
- [Phase 1 baseline diagnosis](sysopt-project/docs/phase1_baseline_diagnosis.md) · [Phase 2A scheduling and runtime](sysopt-project/docs/phase2a_results.md) · [Phase 2B Triton and AI tuning](sysopt-project/docs/phase2b_results.md) · [Phase 3 formal verification](sysopt-project/docs/phase3_formal_verification.md)
- [Single-GPU ablation](sysopt-project/docs/figures/fig1_e2e_ablation_vs_vllm.png) · [GPU timelines](sysopt-project/docs/figures/fig2_nsys_bottleneck_shift.png) · [AI search trajectory](sysopt-project/docs/figures/fig3_ai_tuner_trajectory.png) · [TP=2 and Z3](sysopt-project/docs/figures/fig4_tp2_and_z3_overview.png) · [All figures (PNG and PDF)](sysopt-project/docs/figures/)
- [Z3 suite](sysopt-project/verification/) · [AI tuner](sysopt-project/ai_tuner/) · [Engine patch](sysopt-project/artifacts/nanovllm-sysopt-2026fall.patch) · [Environment manifest](sysopt-project/artifacts/environment_manifest.json)

## Branches

| Branch | Contents |
| --- | --- |
| `main` | Unmodified upstream nano-vLLM baseline tree at `bb823b3`. |
| `opt/sysopt-2026fall` (default) | Engine optimizations and the course deliverables under [`sysopt-project/`](sysopt-project/). |

## Reproduce

From the repository root, run one of the following commands. CPU-only mode verifies the evidence and engine patch, reruns Z3, and rebuilds the figures and tables. Quick mode adds GPU correctness checks and tuner replay. Full mode reruns the benchmark and profiling matrices.

```bash
./sysopt-project/scripts/run_all.sh --mode cpu-only
./sysopt-project/scripts/run_all.sh --mode quick --gpu 0
./sysopt-project/scripts/run_all.sh --mode full --gpu 0 --tp2-gpus 0,4
```

See the [reproduction setup](sysopt-project/README.md#reproduce-the-experiments) for dependencies, checkpoint paths, and GPU selection.

---

<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)