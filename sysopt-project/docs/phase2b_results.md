# Phase 2B results

On one H800, S6 exceeds fresh vLLM 0.30.0 throughput by 7.0–12.9% on
Qwen3-0.6B and 2.0–2.1% on Llama 3.1 8B. Enabling both Triton flags
raises throughput by 7.3–22.1% under stochastic sampling. Exact greedy
token parity holds on the checked slices. The full-workload output hashes
differ across stages.

The Phase 2B engine is commit `e2cfc12` on `opt/sysopt-2026fall`. Both operator
flags default to `False`. On BF16 Hopper, `opt_triton_fused_ops` selects a fused
packed-QKV kernel for Qwen3 and Llama. Llama also selects Triton Add-RMSNorm
and SiLU-and-multiply. Qwen3 retains its Inductor implementations of those two
operators. `opt_triton_decode_attn` selects a two-stage paged decode for
(D=128), 256-token pages and GQA groups of 2 or 4. The default `auto`
resolves to `mma-n64-s4-w4-p2-default` for both groups.

## Operators and tuning

The packed-QKV kernel reads each projected element once, writes contiguous Q,
and scatters K/V directly to their cache slots. Dense prefill also writes dense
rotated K and passes a view of packed V to FlashAttention. Cache scatters mask
`slot=-1`. Paged decode uses one preallocated FP32 partial-output and LSE
workspace per runner and a static BF16 output. The selected GQA-grouped kernel
uses a 16-row Tensor Core tile, FP32 QK accumulation, FP32 online softmax and
FP32 split reduction. Triton emits `mma.sync.aligned.m16n8k16`. P is cast
to BF16 for the Tensor Core P×V
multiplication. Empty context rows produce zero before and after graph replay.
[Packed-QKV implementation](../../nanovllm/layers/triton_ops.py)
[Paged decode implementation](../../nanovllm/layers/triton_decode_attn.py)

The tables use a single guarded NVIDIA H800 with 132 SMs, BF16, Torch 2.8.0+cu128,
Triton 3.4.0 and FlashAttention 2.8.3. Latencies are medians from
`triton.testing.do_bench` with a 10 ms warmup and 30 ms measurement target.
This method clears a cache buffer before each timed call. Graph timings use
`do_bench_cudagraph` with repeated replay and no per-call cache flush.
Packed-QKV baseline timings include the CUDA-stream gaps between launches
from the original Python operator stack. [GPU snapshot](../results/phase2b/replay_gpu.json)

### Paged decode latency

W2-middle uses batch 168 with 166 active mixed lengths of 169–687 tokens.
W2-tail uses batch 16 with 10 active length-513–540 rows. W3 uses batch 64 at
length 1,152. Pages are shuffled and private to each row. All times are µs.

| Operator | Qwen W2-middle | Qwen W2-tail | Qwen W3 | Llama W2-middle | Llama W2-tail | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FA2, automatic splits | 150.43 | 25.70 | 144.90 | 150.56 | 25.86 | 142.40 |
| FA2, 4 splits | 158.40 | 24.48 | 161.23 | 163.54 | 24.70 | 156.21 |
| FA2, 8 splits | 171.33 | 27.23 | 160.26 | 179.71 | 27.74 | 168.13 |
| FA2, 16 splits | 189.31 | 29.28 | 172.90 | 206.05 | 30.02 | 176.02 |
| FA2, 32 splits | 237.63 | 34.59 | 191.17 | 266.59 | 35.46 | 196.51 |
| Triton, `auto` | **128.19** | **22.02** | **124.32** | **140.45** | **22.91** | **129.66** |

Triton beats every swept FA2 split count and FA2 automatic splits on these
six shapes. Its geometric mean is 70.53 µs versus FA2's 82.43 µs on Qwen3
and 74.73 µs versus 82.15 µs on Llama. On W3, the logical KV bandwidth
is 2.429 TB/s (72.5% of 3.35 TB/s) on Qwen3 and 2.329 TB/s (69.5%) on
Llama. These are rates derived from one BF16 K/V read per position and KV head
divided by latency. [Raw samples and rankings](../results/phase2b/ai_search_trajectory.csv)
[Selected configurations](../results/phase2b/best_configs.json)

### Packed QKV latency

The baseline performs Q/K normalization for Qwen, RoPE and cache store.
The selected decode tiling is `quad` for Qwen and `pair` for Llama.
Both use `octet_token` on prefill. Times are baseline → Triton in µs.

| Rows | Phase | Qwen QK-Norm + RoPE + store | Llama RoPE + store |
| ---: | --- | ---: | ---: |
| 16 | Decode with four padded rows | 184.96 → 5.60 | 97.74 → 5.57 |
| 64 | Decode | 194.62 → 6.43 | 96.19 → 6.70 |
| 168 | Decode | 188.85 → 6.43 | 94.78 → 7.62 |
| 4,096 | Dense prefill | 187.47 → 33.15 | 265.02 → 46.18 |

### Add-RMSNorm and SiLU-and-multiply latency

Times are baseline → Triton in µs. The Llama Add-RMSNorm baseline adds the
residual in BF16, then runs the original Inductor RMSNorm. Qwen3's baseline
uses Inductor's fused FP32 residual add and normalization. SiLU-and-multiply
uses the original Inductor kernel on both models. The synthetic normalization
test uses an epsilon of `1e-6` for both sides with fixed random weights.

| Model | Rows | Add-RMSNorm eager | Add-RMSNorm graph | SiLU × gate eager | SiLU × gate graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 16 | 5.33 → 4.99 | 1.43 → 1.55 | 4.83 → 5.34 | 1.36 → 1.35 |
| Qwen3 | 64 | 4.99 → 5.65 | 1.54 → 1.63 | 5.54 → 5.63 | 1.51 → 1.51 |
| Qwen3 | 168 | 5.79 → 5.34 | 1.69 → 1.75 | 5.98 → 6.11 | 1.80 → 2.21 |
| Qwen3 | 4,096 | 17.57 → 17.06 | 8.43 → 7.60 | 31.04 → 35.78 | 29.26 → 36.93 |
| Llama | 16 | 8.42 → 5.44 | 3.24 → 1.95 | 5.60 → 4.77 | 2.15 → 1.54 |
| Llama | 64 | 8.77 → 5.79 | 3.51 → 2.10 | 7.87 → 6.82 | 4.43 → 3.14 |
| Llama | 168 | 10.22 → 7.52 | 4.06 → 2.57 | 13.44 → 10.37 | 9.66 → 6.65 |
| Llama | 4,096 | 66.27 → 49.94 | 65.33 → 48.57 | 291.49 → 146.72 | 288.05 → 165.84 |

The deployment rule requires every tested eager and graph shape to stay within
3% of baseline latency after passing correctness checks. The two Llama
operators meet that rule across all shapes. [Per-shape operator data](../results/phase2b/ai_search_trajectory.csv)

### AI-assisted search and correctness

Codex proposed four successive rounds, using the previous round's measured
latencies and effective bandwidth to select the next candidates.

| Round | Search change | Observed result |
| ---: | --- | --- |
| 1 | SIMT head-parallel versus grouped, tile sweep | Grouped N32 increased W3 effective bandwidth from 751 to 894 GB/s on Qwen3 and 396 to 542 GB/s on Llama. |
| 2 | Grouped 16-row MMA across N=16, 32, 64 and 128 | N64/S8 reached 2,340 and 2,239 GB/s on W3, respectively. |
| 3 | Split, warp and pipeline changes with N64 | Qwen3 S4 reached 2,111 GB/s on W2-middle. S32 dropped to 1,797 GB/s. |
| 4 | Joint split and pipeline choices, eviction policy and eight warps | N64/S4/W4/P2 with default eviction ranked first for both models in the complete replay. |

The search log includes 19 decode IDs and six packed tilings. Each ID
passed numerical checks and CUDA Graph replay on both models. For decode,
the edge matrix includes lengths 0, 1, 256, 257, 513, 1,152 and 1,281,
noncontiguous table rows and randomized physical page order. Candidate
decode compares with an FP32 PyTorch reference and FA2 on edges and with FA2
on every timed shape. A maximum absolute error of 0.0078125 and minimum
cosine similarity of 0.99999 gate decode timing. A second graph replay zeros
all lengths and verifies that every output is zero. Packed QKV tests also
check that padded slots leave the cache unchanged and that V copies exactly.
Across the complete replay, the largest absolute differences were
0.00390625 for decode, 0.015625 for packed QKV, 0.015625 for Add-RMSNorm
and zero for SiLU-and-multiply. The lowest decode cosine similarity was
0.99999624.
[Candidate log](../ai_tuner/candidates_log.json) [Prompt template](../ai_tuner/prompt_template.md)
[GPU unit test log](../results/phase2b/tests/kernels.log)

Offline replay loads the logged proposals and requires no API credentials.
Live mode accepts an OpenAI-compatible chat-completions endpoint and archives
the submitted prompt, structured inputs and returned proposal. The request
and archive path were exercised with a local response fixture. A live API
request was outside this measurement run.

S4, S5 and S6 produce identical greedy completions on the checked slices of
all five workloads. The Qwen3 slice contains 24 requests and 309 generated
tokens. The Llama slice contains 16 requests and 206 generated tokens.
Each request generates 12–14 tokens with EOS ignored. Both model tests
exercise CUDA Graph decode. [Qwen3 outputs](../results/phase2b/tests/qwen.json)
[Llama outputs](../results/phase2b/tests/llama.json)

## End-to-end ablation

Median output tokens/s from one warmup and three timed rounds on physical
H800 GPU 0. Each round uses the full fixed token-ID workload, ignores EOS,
and clears the prefix lookup before submitting requests. Wall time
covers submission through completion. vLLM 0.30.0+cu129 selected its
FlashAttention backend on all five runs. S0–S3 use stochastic sampling at
temperature 0.0001. S4–S6 and vLLM use greedy sampling. Reported
minima, maxima, workload hashes and completion hashes remain in the raw
rounds and the consolidated CSV. [End-to-end summary](../results/phase2b/end_to_end_summary.csv)

| Configuration | Qwen W1 | Qwen W2 | Qwen W3 | Llama W2 | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 · Baseline | 15,064 | 19,571 | 8,228 | 5,031 | 2,346 |
| S1 · Prefix-aware scheduling + block manager | 15,654 | 19,426 | 8,193 | 5,023 | 2,361 |
| S2 · Persistent staging + graph sampler | 15,754 | 19,537 | 8,272 | 5,012 | 2,352 |
| S3 · Overlap + NUMA | 15,997 | 19,621 | 8,324 | 4,998 | 2,355 |
| S4 · Greedy | 16,724 | 20,636 | 8,572 | 5,022 | 2,367 |
| S5 · Fused operators | 17,889 | 21,754 | 9,039 | 5,299 | 2,477 |
| **S6 · Fused operators + paged decode** | **20,703** | **23,650** | **9,793** | **5,418** | **2,594** |
| vLLM 0.30.0 · Greedy | 18,338 | 22,109 | 9,067 | 5,310 | 2,539 |
| S6 vs S0 | +37.4% | +20.8% | +19.0% | +7.7% | +10.5% |
| S6 vs S4 | +23.8% | +14.6% | +14.2% | +7.9% | +9.6% |
| S6 vs vLLM 0.30.0 | +12.9% | +7.0% | +8.0% | +2.0% | +2.1% |

The S3 comparison keeps stochastic sampling enabled and changes the
operator layer and paged decode only. This isolates the systems throughput
gain from the greedy-sampler switch.

| Workload | S3 output tok/s | S3 + both Triton flags output tok/s | Change |
| --- | ---: | ---: | ---: |
| Qwen W1 | 15,997 | 19,534 | +22.1% |
| Qwen W2 | 19,621 | 22,186 | +13.1% |
| Qwen W3 | 8,324 | 9,387 | +12.8% |
| Llama W2 | 4,998 | 5,365 | +7.3% |
| Llama W3 | 2,355 | 2,579 | +9.5% |

Full-workload completion hashes differ across S4, S5 and S6 on all five
workloads. Each stage reproduced its own hash across three timed rounds.
All full timed runs completed the prescribed output token counts.

## Nsight Systems before and after

The S4 and S6 profiles use one warmup and one captured full round. CUDA
Graph node tracing records kernel launches inside the graphs. The decode
category sums FA2 split-KV and combine kernels on S4 and Triton scan and
reduction on S6. Prefill attention is excluded from that category. Kernel
shares divide the summed durations by the total recorded GPU kernel
duration. The normalization group includes RMSNorm, RoPE, SiLU, cache
store and the corresponding fused kernels. For Llama this includes the
BF16 rotary arithmetic and rotary cast kernels. Generic gathers remain
in the memory category.

| Model / workload | Decode ms S4 → S6 | Decode share S4 → S6 | Norm / RoPE / SiLU / store ms S4 → S6 | Share S4 → S6 | Effective KV TB/s S4 → S6 | H800 peak S4 → S6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen W2 | 995.54 → 867.11 (-12.9%) | 57.5% → 58.2% | 212.44 → 110.36 (-48.1%) | 12.3% → 7.4% | 1.783 → 2.048 | 53.2% → 61.1% |
| Qwen W3 | 1061.45 → 973.06 (-8.3%) | 61.0% → 62.8% | 205.57 → 101.67 (-50.5%) | 11.8% → 6.6% | 2.031 → 2.216 | 60.6% → 66.1% |
| Llama W3 | 1313.97 → 1166.76 (-11.2%) | 19.4% → 19.2% | 891.39 → 357.28 (-59.9%) | 13.2% → 5.9% | 1.875 → 2.112 | 56.0% → 63.0% |

Effective bandwidth divides logical KV bytes by the scan-plus-reduction
kernel time. The byte estimate counts four bytes for the BF16 K/V pair
per position, KV head and head lane across all layers and decode steps. L2 hits
and prefix reuse can lower the physical HBM traffic. The peak comparison
uses 3.35 TB/s. [Reports and traces](../results/phase2b/profiling/)

## Tensor-parallel check

Both H800s were idle at preflight. The Qwen3 runs use GPU 0 and GPU 4
across a SYS link. S0 completed one warmup and three timed rounds
for both W2 and W3. The requested S6 combination with fast IPC, custom
all-reduce and NUMA pinning stalled during CUDA Graph initialization.
The first attempt was stopped after both benchmark ranks spent over
two minutes without reaching workload warmup. A bounded retry timed
out at 85 s. The sampled stacks show rank 0 at the eager warmup
argmax in graph initialization and rank 1 in an Inductor CUDA
synchronization. [First launch](../results/phase2b/qwen_tp2/S6_tp2/termination.json)
[Bounded retry and stacks](../results/phase2b/qwen_tp2/S6_tp2_diagnostic/launch.log)

The NCCL fallback stage kept both Triton flags, fast IPC and NUMA
pinning and used NCCL all-reduce. It completed the identical TP=2
workloads with one warmup and three timed rounds each.
[Fallback launch](../results/phase2b/qwen_tp2/S6_tp2_nccl/launch.log)

| Workload | S0 output tok/s | S6 + fast IPC / NUMA with NCCL output tok/s | Change |
| --- | ---: | ---: | ---: |
| W2 | 15,985 | 17,734 | +10.9% |
| W3 | 8,115 | 9,864 | +21.6% |

## Reproduction

Run the following from the Phase 2B project directory. The launcher checks
live memory use and compute processes and records the selected H800 UUID.
Use the supplied Python environments and model checkpoints for the
end-to-end matrix.

```bash
cd /data/sza/nanovllm/sysopt-project
source benchmarks/env.sh
gpu=0
"$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata results/phase2b/replay_gpu.json -- \
  "$PHASE1_NANO_PYTHON" ai_tuner/run_ai_search.py --mode replay
"$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata results/phase2b/tests/kernels_gpu.json -- \
  "$PHASE1_NANO_PYTHON" tests/test_phase2b_triton.py
for model in qwen llama; do
  "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata "results/phase2b/tests/${model}_gpu.json" -- \
    "$PHASE1_NANO_PYTHON" tests/test_phase2b_triton.py --model "$model" --output "results/phase2b/tests/${model}.json"
done
for mode in e2e baseline profile vllm; do
  bash benchmarks/run_phase2b_matrix.sh "$mode" "$gpu"
done
bash benchmarks/run_phase2b_matrix.sh tp2 0,4
out=results/phase2b/qwen_tp2/S6_tp2_nccl
"$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus 0,4 --metadata "$out/gpu.json" -- \
  timeout -k 10s 175s "$PHASE1_NANO_PYTHON" benchmarks/run_phase2b_ablation.py \
  --stage S6_tp2_nccl --tp 2 --workload workloads/W2_mixed_varlen.json \
  --also-workload workloads/W3_long_decode.json --output "$out"
"$PHASE1_NANO_PYTHON" benchmarks/summarize_phase2b.py
```

For a live search round, set `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`.
Pass `--mode live --model MODEL` to the same guarded tuner command.
Replay picks up archived proposal JSON files from its output directory or
from an explicit `--proposal-dir`. The synthetic inputs and candidate order
are deterministic. Timing and ranking can vary across runs.
