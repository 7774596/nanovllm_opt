# Phase 2A engine results

## Implementation

The engine branch is `opt/sysopt-2026fall` at `506416d` and `main` stays at `bb823b3`. All nine optimization flags default to `False`. Qwen3 uses the Phase 1 model and default stochastic sampler in S0.

| Stage | Cumulative change | Sampling |
|---|---|---|
| S0 baseline | Original graph decode | Stochastic, temperature 0.0001 |
| S1 algorithm | Deduplicate pending prefix misses and reuse rolling block hashes with O(1) queue removal | Stochastic |
| S2 staging and graph | Pack decode inputs into one pinned transfer per replay bucket and capture logits and sampling | Stochastic |
| S3 overlap and NUMA | DMA token IDs to alternate pinned buffers and enqueue one lookahead on CUDA, using GPU token feedback and local rank affinity | Stochastic |
| S4 greedy parity | Direct argmax for batches whose temperatures are at most 0.001 | Greedy, temperature 0 |

Prefix deduplication admits one representative per missing prefix block in an iteration and defers peers until postprocess publishes the block. Decode staging transfers a fixed-size arena for each graph bucket, including padding to the bucket's width and the configured block-table width. It writes active block-table rows in place and initializes the unused slot and context entries on the host. Graph buckets use 8-row increments above 8 when logits and sampling are captured.

Lookahead runs only on TP=1 in an already admitted batch. It falls back to synchronous execution when waiting requests, a possible EOS, a completion boundary, or a pending block rollover could change the scheduled rows. The CPU prepares the second step while the first is submitted and can postprocess the first step while the second is executing. Both steps still enter the original scheduler in order.

The opt-in TP codec carries packed integer decode inputs or prefills' scheduled token slices over shared memory sized by the configured per-step limits. The opt-in small-tensor reduction checks CUDA peer access and attempts PyTorch symmetric-memory one-shot AllReduce. The regular NCCL collective handles unsupported inputs and failed setup. A pair without CUDA peer access defaults to NCCL Ring/LL, with environment overrides respected. Ring/LL selection is communicator-wide in that fallback. This code has separate CPU tests for binary payloads and the transport-selection policy.

Llama 3.1 BF16 dispatch shares QKV and gated MLP projections, FlashAttention, KV storage and the parallel embedding/head primitives. The Llama layer applies its frequency-dependent RoPE scaling and BF16 residual additions, with an untied LM head and direct Q/K rotation. The file loader checks that a safetensors shard exists. [Engine source](../../nanovllm/), [correctness suite](../tests/test_phase2a_correctness.py).

## Method

Workloads contain fixed token IDs and exact output lengths. The Qwen workload files come from Phase 1. Llama uses the local tokenizer and the same W2 and W3 length distributions with independently generated token IDs. Every configuration clears prefix lookup state across rounds, runs one complete warmup and then records three timed offline rounds. Timing covers request submission through return of the last token ID and excludes detokenization. BF16, a 4,096-token model limit and 0.9 GPU memory utilization apply throughout the throughput matrix. Engine timings use full host steps, which can shift work between successive steps when lookahead is enabled.

One-card measurements use an eligible H800 selected by its UUID. Each guarded command queries live memory, compute applications, topology and clocks before launch. GPU 4 already had an active job when the first matrix was launched. The guard rejected it and the single-card matrix ran on GPU 0 after it passed the live check. CUDA device order is PCI bus order. [Launch metadata and raw results](../results/phase2a/), [Phase 1 comparison](phase1_baseline_diagnosis.md).

## Qwen3-0.6B cumulative ablation

Each cell gives median end-to-end output tok/s on GPU 0, followed by change relative to S0. The vLLM row uses the Phase 1 greedy measurements on the same physical H800 and the same workload files. Those measurements come from a separate run period. [Phase 2A CSV](../results/phase2a/summary.csv), [Qwen raw rounds](../results/phase2a/qwen/).

| Configuration | W1 | W2 | W3 |
|---|---:|---:|---:|
| S0 stochastic | 15,160 | 19,650 | 8,284 |
| S1 stochastic | 15,695 (+3.5%) | 19,465 (−0.9%) | 8,224 (−0.7%) |
| S2 stochastic | 15,776 (+4.1%) | 19,557 (−0.5%) | 8,235 (−0.6%) |
| S3 stochastic | 15,988 (+5.5%) | 19,641 (−0.1%) | 8,346 (+0.7%) |
| S4 greedy | 16,750 (+10.5%) | 20,679 (+5.2%) | 8,617 (+4.0%) |
| vLLM 0.30.0 greedy | 18,309 (+20.8%) | 22,162 (+12.8%) | 9,068 (+9.5%) |

S4 reaches 91.5%, 93.3% and 95.0% of vLLM throughput on W1, W2 and W3 respectively. The stochastic S3 stage yields modest improvements on W1 and W3 and roughly matches S0 on W2. The switch to greedy accounts for the remaining S4 gain and changes the sampling policy. S3 and S4 enqueue 43, 40 and 127 lookahead pairs on W1, W2 and W3. The W1 prefill count drops from **32,222 to 22,494** in S1 and stays there through S4. The avoided 9,728 tokens equal nineteen 512-token prefix computations.

The GPU token-parity suite uses an argmax reference sampler in S0 and substitutes argmax for stochastic sampling when checking scheduling and runtime flags. This preserves S0's sampling policy in the performance runs. All fifteen tested configurations, including the ladder, individual flags and TP-feature flags at one rank, match greedy token IDs for eight requests from each W1/W2/W3. The EOS control matches both `ignore_eos` behaviors. [CPU results](../results/phase2a/correctness/cpu_tests.log), [GPU parity records](../results/phase2a/correctness/qwen.json).

**Full W1 fails the exact-output criterion.** The 128 requests all complete with 128 output tokens and 125 token sequences match. Fast block management alone matches all 128 sequences. Prefix-aware scheduling alone reproduces all three divergences. The first divergent decode decisions shift the candidate logits by one BF16 step at these magnitudes, changing the argmax under the same greedy implementation. The test points to a numerical change associated with the prefill schedule and leaves the individual contributing kernel unresolved. Keep prefix-aware scheduling opt-in when preserving S0's exact token IDs is required. [Full W1 outputs](../results/phase2a/correctness/full_prefix.json), [isolated flag and logit comparison](../results/phase2a/correctness/prefix_diagnostic.json).

| Request index | Output token index | S0 token / dedup token | S0 logits in token order | Dedup logits in token order |
|---:|---:|---|---|---|
| 6 | 30 | 23 / 24 | 18.625 / 18.625 | 18.500 / 18.625 |
| 16 | 67 | 25099 / 12002 | 17.875 / 17.750 | 17.750 / 17.750 |
| 19 | 24 | 6358 / 4426 | 17.375 / 17.250 | 17.375 / 17.375 |

## GPU timeline

The comparison uses full W2 and W3 on physical GPU 0, CUDA Graph node tracing, and profiler ranges covering submission through completion. Idle denotes timeline duration without a recorded kernel, copy or memset. Decode-only idle uses the NVTX step ranges.

| Workload | Idle Phase 1 → S4 | Decode idle Phase 1 → S4 | H2D calls Phase 1 → S4 | Trace wall Phase 1 → S4 |
|---|---:|---:|---:|---:|
| W2 | 20.75% → 18.22% | 21.87% → 19.35% | 1,560 → 285 | 2.250 → 2.115 s |
| W3 | 17.70% → 11.04% | 18.66% → 11.10% | 1,554 → 279 | 2.139 → 1.964 s |

The 255 decode steps in each trace issue one packed H2D copy apiece. H2D bytes rise because the packed arena transfers full block-table rows up to the configured width. Token copy calls remain at one per iteration. W3 issues 127 device-to-device token feedback copies, matching its lookahead pair count, and correlated host D2H API time falls from 1.588 s to 0.143 s. Those host API durations include stream waiting and overlap device activity.

| GPU kernel category | W2 Phase 1 → S4 | W3 Phase 1 → S4 |
|---|---:|---:|
| FlashAttention | 57.2% → 59.9% | 62.5% → 63.6% |
| Linear / GEMM | 25.7% → 26.9% | 22.9% → 23.9% |
| Norm / RoPE / activation | 11.3% → 11.0% | 10.6% → 10.7% |
| Sampler | 4.4% → 0.9% | 2.8% → 0.6% |
| KV store | 1.2% → 1.3% | 1.1% → 1.2% |

Sampler kernel time drops from 78.6 to 16.1 ms on W2 and from 48.6 to 10.3 ms on W3. FlashAttention stays near 1.0–1.1 s of kernel time and remains the largest target for Phase 2B. [S4 raw traces and parsed CSVs](../results/phase2a/profiling/S4_greedy_parity/), [Phase 1 raw traces](../results/profiling/nsys/tp1/).

## Llama 3.1 8B BF16

On GPU 0, the three reference contexts at lengths 7, 221 and 512 match all 12 top-1 token IDs against Transformers 4.57.3 with SDPA. At each step both engines use the same context. The maximum absolute differences across all vocabulary logits are 0.1875, 0.3125 and 0.21875 respectively. [Per-step logits and token evidence](../results/phase2a/correctness/llama.json), [Llama workloads](../workloads/llama/).

| Single-H800 configuration | W2 median output tok/s | W3 median output tok/s |
|---|---:|---:|
| S0 stochastic | 5,061 | 2,363 |
| S4 greedy | 5,115 (+1.1%) | 2,384 (+0.9%) |
| vLLM 0.30.0 greedy | 5,324 (+5.2%) | 2,552 (+8.0%) |

Percentages use S0 as the reference. S4 reaches 96.1% and 93.4% of vLLM throughput. The S4 W2 range of 5,045–5,125 output tok/s overlaps S0's 5,052–5,065. The S4 W3 range of 2,365–2,397 overlaps S0's 2,363–2,367. [Llama raw rounds](../results/phase2a/llama/), [full summary with latency and peak memory](../results/phase2a/summary.csv).

## NUMA affinity and TP=2

GPU 0 is PCI device `09:00.0` on NUMA node 0, UUID `GPU-8768a358-0a23-92f4-8922-a3cb9d802093`. GPU 4 is PCI device `A8:00.0` on NUMA node 1, UUID `GPU-910de65d-2e94-591b-557e-4b29047bf2fc`. The pair has a `SYS` link. These two cards were the only GPUs used in any Phase 2A run, one card at a time. Successful launch snapshots recorded 0 MiB allocated and zero compute processes on the selected card. Both cards report 81,559 MiB total memory and 1,980/2,619 MHz maximum SM/memory clocks. [GPU 0 launch metadata](../results/phase2a/qwen/S0_baseline/gpu.json), [GPU 4 launch metadata](../results/phase2a/numa/gpu4/local_node1/gpu.json).

| S3 placement | Pinned NUMA node | W2 median output tok/s | W3 median output tok/s |
|---|---:|---:|---:|
| GPU 4 local | 1 | 19,545 | 8,328 |
| GPU 0 local | 0 | 19,641 | 8,346 |
| GPU 0 remote | 1 | 19,715 | 8,340 |

GPU 0 throughput differs by less than 0.4% between the two placements in these runs. Both GPU 4 remote trials were rejected at preflight due to an active compute job. The GPU 4 local result cannot isolate a NUMA effect across cards. [NUMA runs and rejected preflight logs](../results/phase2a/numa/).

`tp2_deferred_due_to_shared_gpu_occupancy`. All four TP=2 launch attempts were rejected because GPU 4 failed the memory and compute-process checks when GPU 0 passed. No Phase 2A benchmark ran on two GPUs. CPU tests verify decode and prefill frame serialization and fallback selection. Single-rank correctness also covers the enabled TP flags. The driver topology query returns `OK` for peer reads and writes between 0 and 4 in both directions. Phase 1 observed a shared-memory NCCL transport on this pair. A dual-rank CUDA peer check, collective correctness, two-rank IPC, and TP=2 performance remain unverified. [TP=2 launch attempts](../results/phase2a/tp2/), [driver topology query](../results/phase2a/tp2/p2p_topology.txt), [verification status](../results/phase2a/verification.json).

## Reproduction

Run from `/data/sza/nanovllm/sysopt-project` with the engine checkout at the Phase 2A commit. Set `gpu` to an eligible H800 index for the current host. The launcher rechecks eligibility before starting each process.

```bash
source benchmarks/env.sh
gpu=0
out=results/reproduce-phase2a
mkdir -p "$out"
CUDA_VISIBLE_DEVICES= "$PHASE1_NANO_PYTHON" tests/test_phase2a_correctness.py
for test in qwen llama full-prefix prefix-diagnostic; do
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata "$out/${test}_gpu.json" -- \
        "$PHASE1_NANO_PYTHON" tests/test_phase2a_correctness.py --gpu "$test" --output "$out/${test//-/_}.json"
done
for stage in S0_baseline S1_algo_sched S2_staging_graph S3_async_numa S4_greedy_parity; do
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata "$out/$stage/gpu.json" -- \
        "$PHASE1_NANO_PYTHON" benchmarks/run_phase2a_ablation.py --stage "$stage" --output "$out/$stage" \
        --workload workloads/W1_shared_prefix.json --also-workload workloads/W2_mixed_varlen.json \
        --also-workload workloads/W3_long_decode.json
done
"$PHASE1_NANO_PYTHON" workloads/generate_llama_workloads.py
llama=/data/sza/model/Meta-Llama-3.1-8B
for stage in S0_baseline S4_greedy_parity; do
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata "$out/llama/$stage/gpu.json" -- \
        "$PHASE1_NANO_PYTHON" benchmarks/run_phase2a_ablation.py --stage "$stage" --model "$llama" \
        --output "$out/llama/$stage" --workload workloads/llama/W2_llama8b.json \
        --also-workload workloads/llama/W3_llama8b.json
done
for workload in W2_llama8b W3_llama8b; do
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata "$out/vllm/$workload/gpu.json" -- \
        "$PHASE1_VLLM_PYTHON" benchmarks/run_vllm_baseline.py --model "$llama" \
        --workload "workloads/llama/$workload.json" --output "$out/vllm/$workload"
done
```

The full-prefix test exits with an assertion failure after writing the mismatch evidence. The following diagnostic reads that evidence from the same output directory. The profiling command is `bash profiling/profile_phase2a.sh "$gpu"` and writes under `results/phase2a/profiling/`.
