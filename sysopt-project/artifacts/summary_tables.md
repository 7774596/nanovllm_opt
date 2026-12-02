# Summary experiment tables

`scripts/generate_tables.py` generates these tables from archived measurements. Throughput is reported as the median.

## Phase 1 baseline

| Workload and engine | Wall (s) | Output tok/s | Prefill tok/s | Decode tok/s | Decode p50 / p95 (ms) | NVML GiB / GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 · nano Eager | 2.937 | 5,579 | 232,881 | 5,817 | 21.76 / 23.51 | 72.03 |
| W1 · nano Graph / TP=1 | 1.087 | 15,067 | 218,761 | 17,348 | 7.34 / 7.99 | 72.33 |
| W1 · vLLM Graph / TP=1 | 0.895 | 18,309 | 177,616 | 22,389 | 5.10 / 5.58 | 73.23 |
| W2 · nano Eager | 6.030 | 6,774 | 255,974 | 7,093 | 22.47 / 23.04 | 72.04 |
| W2 · nano Graph / TP=1 | 2.084 | 19,597 | 254,384 | 22,653 | 7.62 / 9.57 | 72.34 |
| W2 · nano Graph / TP=2 | 2.564 | 15,931 | 142,311 | 19,884 | 8.80 / 10.65 | 72.11 |
| W2 · vLLM Graph / TP=1 | 1.843 | 22,162 | 255,889 | 26,705 | 5.42 / 6.84 | 72.59 |
| W2 · vLLM Graph / TP=2 | 1.986 | 20,572 | 136,160 | 24,182 | 4.78 / 6.51 | 72.94 |
| W3 · nano Eager | 5.825 | 2,813 | 244,042 | 2,940 | 21.70 / 22.09 | 71.85 |
| W3 · nano Graph / TP=1 | 1.977 | 8,287 | 233,812 | 9,620 | 6.65 / 6.97 | 72.15 |
| W3 · nano Graph / TP=2 | 2.008 | 8,160 | 141,044 | 10,580 | 6.07 / 6.31 | 72.02 |
| W3 · vLLM Graph / TP=1 | 1.807 | 9,068 | 238,230 | 10,141 | 5.42 / 5.84 | 72.60 |
| W3 · vLLM Graph / TP=2 | 1.648 | 9,941 | 129,762 | 11,324 | 3.73 / 4.15 | 72.56 |

## Decode roofline

| Configuration | Active batch size | Mean context length | Logical MB/token | Logical TB/s | Fraction of peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 · eager · TP=1 | 128.0 | 735.7 | 93.81 | 0.546 | 16.3% |
| W2 · eager · TP=1 | 159.2 | 381.4 | 51.34 | 0.364 | 10.9% |
| W3 · eager · TP=1 | 64.0 | 1,152.0 | 150.86 | 0.443 | 13.2% |
| W1 · cudagraph · TP=1 | 128.0 | 735.7 | 93.81 | 1.627 | 48.6% |
| W2 · cudagraph · TP=1 | 159.2 | 381.4 | 51.34 | 1.163 | 34.7% |
| W3 · cudagraph · TP=1 | 64.0 | 1,152.0 | 150.86 | 1.451 | 43.3% |
| W2 · tp2_cudagraph · TP=2 | 159.2 | 381.4 | 51.34 | 1.021 | 15.2% |
| W3 · tp2_cudagraph · TP=2 | 64.0 | 1,152.0 | 150.86 | 1.596 | 23.8% |

## Phase 2A ablation

| Phase 2A configuration | Qwen W1 | Qwen W2 | Qwen W3 | Llama W2 | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 | 15,160 | 19,650 | 8,284 | 5,061 | 2,363 |
| S1 | 15,695 | 19,465 | 8,224 | – | – |
| S2 | 15,776 | 19,557 | 8,235 | – | – |
| S3 | 15,988 | 19,641 | 8,346 | – | – |
| S4 | 16,750 | 20,678 | 8,617 | 5,115 | 2,384 |
| vllm | 18,309 | 22,162 | 9,068 | 5,324 | 2,552 |

## GPU idle time and H2D transfers during generation

| Qwen | GPU idle during generation | GPU idle during decode | H2D transfers |
| --- | ---: | ---: | ---: |
| W2 | 20.75% → 18.22% | 21.87% → 19.35% | 1,560 → 285 |
| W3 | 17.70% → 11.04% | 18.66% → 11.10% | 1,554 → 279 |

## Single-GPU end-to-end ablation

| Configuration | Qwen W1 | Qwen W2 | Qwen W3 | Llama W2 | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 1 Eager | 5,579 | 6,774 | 2,813 | – | – |
| S0 · Graph baseline | 15,064 | 19,571 | 8,228 | 5,031 | 2,346 |
| S1 · Scheduling and block management | 15,654 | 19,426 | 8,193 | 5,023 | 2,361 |
| S2 · Staging and graph replay | 15,754 | 19,537 | 8,272 | 5,012 | 2,352 |
| S3 · Lookahead and NUMA | 15,997 | 19,621 | 8,324 | 4,998 | 2,355 |
| S4 · Greedy | 16,724 | 20,636 | 8,572 | 5,022 | 2,367 |
| S5 · Fused operators | 17,889 | 21,754 | 9,039 | 5,299 | 2,477 |
| S6 · Fused operators and paged decode | 20,703 | 23,650 | 9,793 | 5,418 | 2,594 |
| vLLM 0.30.0 · Greedy | 18,338 | 22,109 | 9,067 | 5,310 | 2,539 |
| S6 vs. S0 | +37.4% | +20.8% | +19.0% | +7.7% | +10.5% |
| S6 vs. S4 | +23.8% | +14.6% | +14.2% | +7.9% | +9.6% |
| S6 vs. vLLM | +12.9% | +7.0% | +8.0% | +2.0% | +2.1% |

## Ablation with fixed stochastic sampling

| Workload | S3 | S3 + Triton | Change |
| --- | ---: | ---: | ---: |
| Qwen W1 | 15,997 | 19,534 | +22.1% |
| Qwen W2 | 19,621 | 22,186 | +13.1% |
| Qwen W3 | 8,324 | 9,387 | +12.8% |
| Llama W2 | 4,998 | 5,365 | +7.3% |
| Llama W3 | 2,355 | 2,579 | +9.5% |

## Nsight comparison of S4 and S6

| S4 → S6 | Decode (ms) | Norm / RoPE / SiLU / KV (ms) | Decode share | Fused group share | Logical KV TB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen W2 | 995.54 → 867.11 (-12.9%) | 212.44 → 110.36 (-48.1%) | 57.5% → 58.2% | 12.3% → 7.4% | 1.783 → 2.048 |
| Qwen W3 | 1,061.45 → 973.06 (-8.3%) | 205.57 → 101.67 (-50.5%) | 61.0% → 62.8% | 11.8% → 6.6% | 2.031 → 2.216 |
| Llama W3 | 1,313.97 → 1,166.76 (-11.2%) | 891.39 → 357.28 (-59.9%) | 19.4% → 19.2% | 13.2% → 5.9% | 1.875 → 2.112 |

## Decode microbenchmark

| Operator (µs) | Qwen W2-mid | Qwen W2-tail | Qwen W3 | Llama W2-mid | Llama W2-tail | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FA2 · auto | 150.43 | 25.70 | 144.90 | 150.56 | 25.86 | 142.40 |
| FA2 · 4 | 158.40 | 24.48 | 161.23 | 163.54 | 24.70 | 156.21 |
| FA2 · 8 | 171.33 | 27.23 | 160.26 | 179.71 | 27.74 | 168.13 |
| FA2 · 16 | 189.31 | 29.28 | 172.90 | 206.05 | 30.02 | 176.02 |
| FA2 · 32 | 237.63 | 34.59 | 191.17 | 266.59 | 35.46 | 196.51 |
| Triton (selected) | 128.19 | 22.02 | 124.32 | 140.45 | 22.91 | 129.66 |

## Packed QKV microbenchmark

| Rows and shape | Qwen (µs) | Llama (µs) |
| --- | ---: | ---: |
| 16 · decode_small | 184.96 → 5.60 | 97.74 → 5.57 |
| 64 · decode | 194.62 → 6.43 | 96.19 → 6.70 |
| 168 · decode_large | 188.85 → 6.43 | 94.78 → 7.62 |
| 4096 · prefill | 187.47 → 33.15 | 265.02 → 46.18 |

## Pointwise operator microbenchmark (µs)

| Model and row count | Add-RMSNorm Eager | Add-RMSNorm Graph | SiLU × Gate Eager | SiLU × Gate Graph |
| --- | ---: | ---: | ---: | ---: |
| Qwen · 16 | 5.33 → 4.99 | 1.43 → 1.55 | 4.83 → 5.34 | 1.36 → 1.35 |
| Qwen · 64 | 4.99 → 5.65 | 1.54 → 1.63 | 5.54 → 5.63 | 1.51 → 1.51 |
| Qwen · 168 | 5.79 → 5.34 | 1.69 → 1.75 | 5.98 → 6.11 | 1.80 → 2.21 |
| Qwen · 4096 | 17.57 → 17.06 | 8.43 → 7.60 | 31.04 → 35.78 | 29.26 → 36.93 |
| Llama · 16 | 8.42 → 5.44 | 3.24 → 1.95 | 5.60 → 4.77 | 2.15 → 1.54 |
| Llama · 64 | 8.77 → 5.79 | 3.51 → 2.10 | 7.87 → 6.82 | 4.43 → 3.14 |
| Llama · 168 | 10.22 → 7.52 | 4.06 → 2.57 | 13.44 → 10.37 | 9.66 → 6.65 |
| Llama · 4096 | 66.27 → 49.94 | 65.33 → 48.57 | 291.49 → 146.72 | 288.05 → 165.84 |

## AI search trajectory

| Search round | Qwen W3 (GB/s) | Llama W3 (GB/s) |
| --- | ---: | ---: |
| 1 · SIMT head-parallel | 751 | 396 |
| 2 · MMA N64 / S8 | 2,340 | 2,239 |
| 3 · MMA N64 / S4 | 2,399 | 2,173 |
| 4 · Selected configuration in full replay | 2,429 | 2,329 |

## TP=2 end-to-end throughput

| Qwen TP=2 | S0 | S6 + FastIPC / NUMA (NCCL) | Phase 1 vLLM TP=2 | vs. S0 | vs. vLLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| W2 | 15,985 | 17,734 | 20,572 | +10.9% | -13.8% |
| W3 | 8,115 | 9,864 | 9,941 | +21.6% | -0.8% |

## Z3 results by module

| Module | UNSAT proofs | SAT mutations | SAT FIFO boundary cases | SAT reachability |
| --- | ---: | ---: | ---: | ---: |
| Slot mapping | 8 | 0 | 0 | 0 |
| Allocator & scheduler | 20 | 0 | 2 | 1 |
| Fused kernels | 20 | 0 | 0 | 0 |
| Mutation suite | 0 | 5 | 0 | 0 |
