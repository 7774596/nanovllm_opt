# Phase 1 baseline diagnosis

## Environment

The baseline uses nano-vLLM commit `bb823b3e06983d71485a8e1f23715ebd87d98ef8` and the local BF16 `/data/sza/model/Qwen3-0.6B` checkpoint. The host has two Intel Xeon Platinum 8558 sockets, 48 physical cores per socket, 192 logical CPUs and two NUMA nodes. Linux is `6.8.0-65-generic` and the NVIDIA driver is `575.57.08`. Both Python environments report 3.10.20.

| GPU index | UUID | PCI bus | NUMA / CPU affinity | Framebuffer | Max SM / memory clock |
|---:|---|---|---|---:|---:|
| 0 | `GPU-8768a358-0a23-92f4-8922-a3cb9d802093` | `00000000:09:00.0` | 0 / 0–47, 96–143 | 81,559 MiB | 1,980 / 2,619 MHz |
| 4 | `GPU-910de65d-2e94-591b-557e-4b29047bf2fc` | `00000000:A8:00.0` | 1 / 48–95, 144–191 | 81,559 MiB | 1,980 / 2,619 MHz |

Both H800s have a 700 W board limit and a reported peak memory bandwidth of 3.35232 TB/s in the Nsight device metadata. The roofline uses the NVIDIA datasheet's rounded 3.35 TB/s per H800 SXM. GPU 0 handled single-GPU runs. The TP=2 pair used the cross-NUMA `SYS` path. The runner left CPU affinity at the host default. Each invocation queried `nvidia-smi`, required the selected H800s to have less than 1,000 MiB in use and zero compute applications, and passed only the selected UUIDs via `CUDA_VISIBLE_DEVICES` with `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The preflight and post-run snapshots include occupancy, clocks and topology. [NVIDIA H800 product datasheet](https://servermall.com/upload/iblock/d78/4zfhbbs49vx592uxwp1yeuhuhxye9444/NVIDIA_H800_GPU_Datasheet.pdf), [host manifest](../results/manifest/environment.json), [GPU details](../results/manifest/nvidia_gpu_details.txt), [topology](../results/manifest/nvidia_topology.txt).

| Component | nano-vLLM | vLLM |
|---|---|---|
| Python executable | `/data/sza/nanovllm/.venv/bin/python` | `/data/sza/conda_env/daser-vllm030-py310/bin/python` |
| Engine | 0.2.0 at `bb823b3` | 0.30.0+cu129 |
| PyTorch / CUDA runtime | 2.8.0+cu128 / 12.8 | 2.13.0+cu129 / 12.9 |
| Triton / Transformers | 3.4.0 / 4.57.3 | 3.7.1 / 5.19.0 |
| Attention / sampling libraries | FlashAttention 2.8.3, TorchInductor sampler | Bundled FlashAttention 3 backend, FlashInfer 0.6.18.post1 installed |
| NCCL | 2.27.3 | 2.29.7 |

Profiling used Nsight Systems 2024.6.2.225, perf 6.8.12 at `perf_event_paranoid=1`, and CPython cProfile. The shell uses the sourced workspace's CUDA 12.8 toolkit. The two wheels carry their own respective CUDA runtimes.

## Workloads and measurement boundaries

| Workload | Requests | Input tokens / request | Output tokens / request | Logical input tokens | Generated tokens |
|---|---:|---|---|---:|---:|
| W1 | 128 | 512 shared + 64–256 unique | 128 | 85,982 | 16,384 |
| W2 | 256 | 64–512 | 64–256 | 73,555 | 40,847 |
| W3 | 64 | 1,024 | 256 | 65,536 | 16,384 |

W1 interleaves four prefix groups of 32 requests. W2 and W3 have unique initial 256-token blocks. The inputs use deterministic synthetic technical prose tokenized offline with seed 42. Both engines receive the same integer token IDs and output lengths. nano-vLLM uses its upstream stochastic sampler at temperature `1e-4` with the Torch seed reset each round. vLLM uses greedy sampling. Both use `ignore_eos=True` and the runners validate the per-request output lengths.

Each process initializes the model, runs a full workload warmup, then runs three measured rounds. Prefix lookup state is cleared between rounds, preserving within-round hits. Both engines use BF16, maximum model length 4,096, GPU memory utilization 0.9 and a scheduler budget of 16,384 tokens per iteration. nano-vLLM uses 256-token cache blocks and a sequence limit of 512. vLLM uses its 16-token block size, sequence limit of 1,024 and asynchronous scheduling defaults.

The elapsed window starts at offline request submission and ends after the last token ID is returned. It excludes initialization, prefix reset and text detokenization. Reported output throughput is all generated tokens divided by this wall time. Total throughput uses logical prompt tokens plus output tokens. Phase throughput uses computed prefill tokens and decode-step tokens, with each request's first generated token attributed to prefill. Mixed vLLM iterations contribute to both phase denominators. Sampled whole-device peak memory comes from NVML at 20 Hz and includes resident KV allocations and runtime overhead.

nano-vLLM wraps the existing scheduler, model-runner call and postprocess methods to time them without source edits. Its phase latency is the duration of a complete engine step. vLLM phase latency measures frontend wait for core outputs classified by the engine's iteration counters. The raw records also retain the core-reported interval, which can exclude overlapped execution. W2 and W3 TP=1 vLLM phase summaries use the frontend wait already recorded during the original runs. End-to-end wall time is the common engine comparison. [Workloads](../workloads/), [runners and GPU guard](../benchmarks/), [per-round baseline records](../results/baseline/).

## Baseline performance

All 13 configurations completed one warmup and three timed rounds. Values below are medians. Phase throughput uses each engine's timing boundary described above. NVML memory is the larger of the per-rank medians for TP=2. [Baseline summary CSV with min, max, phase mean/p50/p95 and step counts](../results/baseline_summary.csv).

| Workload | Engine / mode | Wall (s) | Output tok/s | Prefill / decode tok/s | Total tok/s | Decode step p50 / p95 (ms) | Peak GiB per GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| W1 | nano-vLLM eager | 2.937 | 5,579 | 232,881 / 5,817 | 34,859 | 21.76 / 23.51 | 72.03 |
| W1 | nano-vLLM Graph | 1.087 | 15,067 | 218,761 / 17,348 | 94,135 | 7.34 / 7.99 | 72.33 |
| W1 | vLLM 0.30.0 TP=1 | 0.895 | 18,309 | 177,616 / 22,389 | 114,394 | 5.10 / 5.58 | 73.23 |
| W2 | nano-vLLM eager | 6.030 | 6,774 | 255,974 / 7,093 | 18,973 | 22.47 / 23.04 | 72.04 |
| W2 | nano-vLLM Graph | 2.084 | 19,597 | 254,384 / 22,653 | 54,886 | 7.62 / 9.57 | 72.34 |
| W2 | nano-vLLM Graph TP=2 | 2.564 | 15,931 | 142,311 / 19,884 | 44,619 | 8.80 / 10.65 | 72.11 |
| W2 | vLLM 0.30.0 TP=1 | 1.843 | 22,162 | 255,889 / 26,705 | 62,070 | 5.42 / 6.84 | 72.59 |
| W2 | vLLM 0.30.0 TP=2 | 1.986 | 20,572 | 136,160 / 24,182 | 57,617 | 4.78 / 6.51 | 72.94 |
| W3 | nano-vLLM eager | 5.825 | 2,813 | 244,042 / 2,940 | 14,064 | 21.70 / 22.09 | 71.85 |
| W3 | nano-vLLM Graph | 1.977 | 8,287 | 233,812 / 9,620 | 41,435 | 6.65 / 6.97 | 72.15 |
| W3 | nano-vLLM Graph TP=2 | 2.008 | 8,160 | 141,044 / 10,580 | 40,799 | 6.07 / 6.31 | 72.02 |
| W3 | vLLM 0.30.0 TP=1 | 1.807 | 9,068 | 238,230 / 10,141 | 45,341 | 5.42 / 5.84 | 72.60 |
| W3 | vLLM 0.30.0 TP=2 | 1.648 | 9,941 | 129,762 / 11,324 | 49,706 | 3.73 / 4.15 | 72.56 |

- On one H800, nano-vLLM Graph improves output throughput by 2.70× on W1, 2.89× on W2 and 2.95× on W3. vLLM is faster than nano-vLLM Graph by 21.5%, 13.1% and 9.4% respectively. These are engine-level differences that include attention and sampling backends and scheduler behavior.
- On W1, nano-vLLM computes 32,222 of 85,982 submitted input tokens. vLLM computes a median 22,494 tokens. Prefix block size, batching and submission overlap differ between engines, so the cache-miss difference reflects the complete serving paths.
- nano-vLLM TP=2 loses 18.7% output throughput on W2 and 1.5% on W3 versus its single-GPU Graph mode. W3 decode throughput rises from 9,620 to 10,580 tokens/s, while prefill drops from 233,812 to 141,044 tokens/s. vLLM TP=2 is 29.1% and 21.8% faster than nano-vLLM TP=2 on W2 and W3.
- vLLM TP=2 initialized on both workloads. It logged `[SymmDeviceMemory] Device does not support multicasting.` during FlashInfer AllReduce workspace initialization and fell back to its single-node TRT-LLM backend. The first build of `trtllm_comm` prolonged initialization, which is outside the throughput windows. [vLLM W2 TP=2 log](../results/baseline/vllm/tp2_cudagraph/W2_mixed_varlen/run.log), [vLLM W3 TP=2 log](../results/baseline/vllm/tp2_cudagraph/W3_long_decode/run.log).

## Nsight Systems GPU activity

Trace capture covers one measured round per case after a full warmup. CUDA Graph node tracing records individual kernels. GPU coverage uses the union of kernel and memcpy/memset intervals over the enclosing NVTX range. The requested kernel-sum-to-wall statistic is also recorded. Summing kernel times across two ranks can exceed one wall second per wall second. Time without recorded GPU activity includes host preparation, launch/IPC gaps and runtime scheduling. Exact attribution needs the host profile and API correlation. [Nsight traces and parsed tables](../results/profiling/nsys/).

| Trace | Physical GPU | Profiled wall (s) | Kernel sum / wall | Kernel or memop coverage | No activity | Decode coverage |
|---|---:|---:|---:|---:|---:|---:|
| W2 TP=1 | 0 | 2.250 | 79.0% | 79.2% | 20.8% | 78.1% |
| W3 TP=1 | 0 | 2.139 | 82.1% | 82.3% | 17.7% | 81.3% |
| W3 TP=2 | 0 | 2.187 | 79.5% | 79.8% | 20.2% | 76.2% |
| W3 TP=2 | 4 | 2.187 | 75.9% | 76.1% | 23.9% | 72.0% |

| Kernel category | W2 TP=1 | W3 TP=1 | W3 TP=2, both ranks |
|---|---:|---:|---:|
| FlashAttention | 57.2% | 62.5% | 25.8% |
| Linear / GEMM | 25.7% | 22.9% | 16.3% |
| Norm / RoPE / activation | 11.3% | 10.6% | 8.2% |
| Sampler | 4.4% | 2.8% | 1.0% |
| KV cache store | 1.2% | 1.1% | 0.8% |
| NCCL AllReduce | — | — | 42.8% |
| NCCL other collectives | — | — | 4.8% |
| Memory / fill / zero / misc kernels | 0.1% | 0.1% | 0.2% |

The categories are shares of recorded kernel duration by symbol. Nsight reports memcpy and memset separately. The split-KV FlashAttention forward kernel alone used 966.0 ms on W2 and 1,047.9 ms on W3, or 54.3% and 59.7% of TP=1 kernel time. The W2 fused softmax, exponential and argmax kernel used 61.7 ms. CUDA Graph node tracing increased W2 and W3 one-GPU elapsed time by around 8% versus unprofiled medians. [W2 trace tables](../results/profiling/nsys/tp1/W2_mixed_varlen/), [W3 trace tables](../results/profiling/nsys/tp1/W3_long_decode/).

W3 TP=2 ran 29,526 AllReduce kernels totaling 1.454 s across the two ranks. The 518 `ncclDevKernel_SendRecv` kernels used another 0.164 s. AllReduce used 70.5% of the summed prefill kernel time and 33.3% of the summed decode kernel time. The NCCL initialization logs identify CUDA ordinals `0,1` as physical indices `0,4` and show `SHM/direct/direct` across the `SYS` path in both directions. The CUDA activity parser uses the launcher UUID order to translate the trace's logical CUDA ordinals. Collective kernel durations include waiting and overlap between ranks. An equivalent pair on another topology would be needed to isolate topology alone. [TP=2 trace, phase tables and NCCL logs](../results/profiling/nsys/tp2/W3_long_decode/).

On one GPU, the host calls correlated with token device-to-host copies consumed 1.547 s on W2 and 1.588 s on W3. The corresponding device copy intervals summed to 0.423 ms and 0.427 ms. The long host calls primarily wait on previous work in the stream. Their elapsed times overlap GPU execution and cannot be added to the GPU gaps as independent overhead. [W2 memcpy correlations](../results/profiling/nsys/tp1/W2_mixed_varlen/cuda_memcpy_correlated.csv), [W3 memcpy correlations](../results/profiling/nsys/tp1/W3_long_decode/cuda_memcpy_correlated.csv).

## Host profiling

`perf stat` counts user-mode cycles, instructions, branches, branch misses, cache references and cache misses. The FIFO enables counters after warmup and disables them after the timed generation window. cProfile runs separately to keep profiling overhead out of the counter run. It reports elapsed function time, including blocking CUDA and event calls. Cumulative times can nest and the ranks execute concurrently. [Host raw and parsed results](../results/profiling/host/).

| Profile | Timed wall (s) | Cycles | Instructions | IPC | Branches | Branch misses | Cache references | Cache misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 TP=1 | 1.078 | 3,207,359,682 | 11,136,989,632 | 3.47 | 2,074,193,721 | 2,474,143 | 4,552,244 | 67,609 |
| W2 TP=1 | 2.073 | 6,180,013,210 | 21,777,694,212 | 3.52 | 4,058,754,284 | 5,964,812 | 9,548,160 | 221,337 |
| W3 TP=2 | 2.000 | 3,331,563,903 | 7,484,306,444 | 2.25 | 1,468,513,503 | 11,938,068 | 26,481,080 | 240,837 |

| cProfile function | W1 TP=1 (ms) | W2 TP=1 (ms) | W3 TP=2 rank 0 (ms) | W3 TP=2 rank 1 (ms) |
|---|---:|---:|---:|---:|
| `prepare_decode` cumulative | 69.0 | 165.0 | 91.0 | 88.4 |
| `prepare_block_tables` cumulative | 16.8 | 37.4 | 20.7 | 20.3 |
| `BlockManager.compute_hash` cumulative | 7.1 | 6.6 | 3.7 | — |
| `BlockManager.can_allocate` cumulative | 3.7 | 2.4 | — | — |
| `Tensor.tolist` self | 836.7 | 1,508.7 | 274.1 | — |
| `write_shm` cumulative | — | — | 35.1 | — |
| `pickle.dumps` cumulative | — | — | 21.1 | — |
| `read_shm` cumulative | — | — | — | 549.7 |
| `pickle.loads` cumulative | — | — | — | 21.0 |
| `Event.wait` cumulative | — | — | — | 525.6 |

The cProfile runs took 1.152 s on W1, 2.238 s on W2 and 2.105 s on two-GPU W3. On W2, `prepare_decode` accounts for 7.4% of the profiled wall time and includes block-table preparation. Nsight independently records 1,560 host-to-device copies totaling 3.10 MB in W2, consistent with rebuilding small integer and sampling inputs each step. In the unprofiled W2 Graph baseline, the decode scheduler, model runner and postprocess consume medians of 27.6 ms, 1,711.5 ms and 39.4 ms. The counterparts on W3 TP=1 are 11.2 ms, 1,664.8 ms and 13.8 ms.

W3 TP=2 rank 0 writes 259 messages during the measured window. Rank 1's profile also includes the final control message that stops profiling. Rank 1 waits about 526 ms for events, while deserialization consumes about 21 ms. Event wait mainly records time spent awaiting rank 0's next dispatch and overlaps rank 0's work. The rank 0 write cost is about 35 ms, including serialization. NCCL shared-memory transport is a separate cost from this Python request metadata path. [W1 host profile](../results/profiling/host/tp1/W1_shared_prefix/host_summary.json), [W2 host profile](../results/profiling/host/tp1/W2_mixed_varlen/host_summary.json), [W3 TP=2 host profile](../results/profiling/host/tp2/W3_long_decode/host_summary.json).

## Decode roofline

The checkpoint contains 1,503,264,768 tensor bytes. The embedding and LM head tensors have identical SHA-256 hashes and nano-vLLM shares their storage, giving 1,192,099,840 bytes of unique BF16 weights at TP=1. Each cached token occupies `2 × 28 layers × 8 KV heads × 128 head dimension × 2 bytes = 114,688 bytes` across ranks. The estimate charges one model weight read per decode step, one KV read per visible context position and one KV write per active sequence. Weight bytes are amortized across the observed active batch and KV bytes are weighted by recorded context lengths.

`effective TB/s = (weight bytes × decode steps + KV bytes × (attended positions + newly cached positions)) / decode step seconds / 10^12`. TP=2 uses the actual rank-0 model footprint doubled and compares with twice the per-device peak. This is a model-derived bandwidth estimate. It excludes communication, intermediate activations and repeated reads, and treats each request's context as separate logical traffic. W1's shared cache lines can be served from L2. Hardware HBM traffic counters were unavailable for this task. [Raw decode steps](../results/baseline/nano/), [roofline CSV](../results/decode_roofline.csv).

| Mode | Workload | Mean active decode batch | Mean attended context | Effective MB / output token | Effective TB/s across ranks | Fraction of aggregate HBM peak |
|---|---|---:|---:|---:|---:|---:|
| Eager TP=1 | W1 | 128.0 | 735.7 | 93.81 | 0.546 | 16.3% |
| Eager TP=1 | W2 | 159.2 | 381.4 | 51.34 | 0.364 | 10.9% |
| Eager TP=1 | W3 | 64.0 | 1,152.0 | 150.86 | 0.443 | 13.2% |
| CUDA Graph TP=1 | W1 | 128.0 | 735.7 | 93.81 | 1.627 | 48.6% |
| CUDA Graph TP=1 | W2 | 159.2 | 381.4 | 51.34 | 1.163 | 34.7% |
| CUDA Graph TP=1 | W3 | 64.0 | 1,152.0 | 150.86 | 1.451 | 43.3% |
| CUDA Graph TP=2 | W2 | 159.2 | 381.4 | 51.34 | 1.021 | 15.2% |
| CUDA Graph TP=2 | W3 | 64.0 | 1,152.0 | 150.86 | 1.596 | 23.8% |

At W3's mean context and batch size, the model assigns 18.63 MB per generated token to weights, 132.12 MB to KV reads and 0.11 MB to KV writes. Its TP=1 bandwidth-only roof is about 22.2k decode tokens/s. The unprofiled CUDA Graph case produces about 9.62k tokens/s within decode steps. W2 pads 3.1% of graph batch slots under the observed schedule. W1 and W3 fit their fixed batch buckets exactly.

## Llama 3.1 8B readiness

| Property | Qwen3-0.6B | Local Llama 3.1 8B BF16 and FP8 |
|---|---|---|
| Architecture | `Qwen3ForCausalLM` | `LlamaForCausalLM` |
| Hidden / MLP / layers | 1,024 / 3,072 / 28 | 4,096 / 14,336 / 32 |
| Q heads / KV heads / head dimension | 16 / 8 / 128 | 32 / 8 / 128 |
| Q/K normalization | Per-head Q and K RMSNorm | RoPE directly after Q/K projection |
| Decoder RMSNorm epsilon | `1e-6` | `1e-5` |
| Embedding / LM head | Tied, 151,936 vocab | Untied, 128,256 vocab |
| RoPE | Base 1,000,000, unscaled | Base 500,000, `llama3` frequency scaling |
| Native maximum positions | 40,960 | 131,072 |
| Projection and activation | Bias-free attention, gated SiLU | Bias-free attention and MLP, gated SiLU |
| KV BF16 footprint | 114,688 bytes per cached token | 131,072 bytes per cached token |

1. Add model dispatch on the Hugging Face architecture or model type. The current `ModelRunner` constructs `Qwen3ForCausalLM` directly. Reuse the parallel projections, attention/KV interfaces and gated MLP with Llama's head sizes and normalization order. Keep the untied output head and load both weights.
2. Implement Llama 3 RoPE's frequency-dependent scaling. The local configs use factor 8, low-frequency factor 1, high-frequency factor 4 and an original length of 8,192. High-frequency components preserve their original frequencies, low-frequency components divide by eight and the middle band interpolates. Apply the same formula at short positions. The existing Qwen constructor only reads a `rope_theta` override from a scaling dictionary.
3. Load and validate the four BF16 safetensors shards first. Compare logits, prompt prefill, decode and cached-prefix behavior against a trusted Llama implementation at TP=1 and TP=2. A 4,096-token BF16 sequence consumes 512 MiB of model-wide KV capacity before page rounding. Use Llama's own tokenizer to regenerate the same workload shapes.
4. Treat the local FP8 directory as a TorchAO format. Its `config.json` declares BF16 and lacks `quantization_config`. Both checkpoint ZIP containers serialize `torchao.quantization.Float8Tensor`, `PerRow`, FP8 E4M3FN data, `scale`, `mm_config` and `act_quant_kwargs` in the tensor payload. The top-level index has no separate scale keys. The current loader scans only safetensors, so the FP8 path needs compatible TorchAO loading and TP-aware sharding of tensor payloads and row scales, or explicit conversion to a supported FP8 format. Verify the activation quantization contract and numerics independently of model dispatch. The FP8 payload was inspected statically. Neither local Llama checkpoint was run on a GPU in Phase 1.

[Local model-config and FP8 checkpoint manifest](../results/manifest/environment.json), [Qwen3 model source](../../nanovllm/models/qwen3.py), [weight loader](../../nanovllm/utils/loader.py).

## Phase 2 optimization priorities

1. **Improve the paged decode attention path.** Split-KV FlashAttention alone accounts for 54–60% of TP=1 kernel time. Use W3 to compare the current split-KV path with a Hopper-optimized implementation and check W2 for gains across variable contexts. Preserve the exact cache layouts and output-length checks during the comparison.
2. **Reduce per-step input staging and overlap token feedback.** W2 spends 165 ms in profiled decode preparation and has 21.9% decode time without kernel or memop activity. Test persistent pinned input and block-table buffers, then measure whether moving token consumption off the synchronous step boundary recovers idle time. A greedy fast path is a separate sampling-policy experiment.
3. **Reduce TP communication where it changes end-to-end throughput.** W3 TP=2 spends 47.6% of kernel time in NCCL and gains decode throughput while losing prefill throughput. Evaluate fewer collective launches or fused reductions on the measured `SYS` pair. Another authorized topology would allow a separate transport comparison. Python serialization is a lower-priority target at about 21 ms per rank in the profiled workload.
4. **Reduce normalization and activation overhead after attention and staging.** These kernels account for 10.6–11.3% of TP=1 kernel time. Evaluate Q/K normalization and RoPE fusion before adjusting graph buckets, which waste only 3.1% of W2 slots under the measured workload.
5. **Keep prefix caching effective while simplifying cache lookup.** W1 avoids computing 53,760 prompt tokens with nano-vLLM's current cache. Reuse prefix match state between `can_allocate` and `allocate` if profiling larger request sets shows the hash path growing beyond the measured 7.1 ms.

## Final verification

The workload generator reproduced all three JSON files byte-for-byte. The completed matrix contains 52 round records across 13 configurations. All three Nsight captures have CUDA kernel, CUDA API and memory-operation reports. The host suite has six perf/cProfile invocations across three cases, including cProfile records for both W3 TP ranks. Only H800 indices 0 and 4 were selected. Both original repositories returned empty `git status --short`, with nano-vLLM still at `bb823b3` and LLVM BOLT at `991e23e`. [Verification record](../results/manifest/verification.json).

## Reproduction

```bash
cd /data/sza/nanovllm/sysopt-project
source benchmarks/env.sh
"$PHASE1_NANO_PYTHON" workloads/generate_workloads.py
bash benchmarks/run_matrix.sh
bash profiling/profile_baseline.sh
"$PHASE1_NANO_PYTHON" benchmarks/collect_manifest.py --output results/manifest
"$PHASE1_NANO_PYTHON" benchmarks/summarize_results.py
```

Use a separate copy of the result tree when retaining a previous measurement. The launchers write into the fixed `results/` paths. The deterministic workload hashes, all timed-round and warmup JSON, profiler outputs and exact invocation metadata are retained there.
