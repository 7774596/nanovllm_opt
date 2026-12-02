# 从 Host 调度到 Hopper Decode 的 nano-vLLM 跨层性能优化

华东师范大学研究生课程《系统优化》课程项目 · L8 第 49 页 · 2026 年 12 月 14 日前提交

## 摘要与核心成果一览

本项目在共享 H800 服务器上测量轻量推理引擎 nano-vLLM，以 Qwen3-0.6B 和 Llama-3.1-8B 的离线生成负载为对象。基线分析显示，共享前缀重复计算、CPU 提交间隙和 paged decode 足以同时限制吞吐量。项目依次优化前缀调度和块管理、CPU–GPU 运行时与 NUMA 放置，以及 Hopper 上的融合算子和 GQA Split-KV Decode，并以消融、算子对照、时间线和约束求解检查各层效果。

| 核心结果 | 实验边界 |
| --- | --- |
| 单卡 S6 在五个受测负载上比 vLLM 0.30.0 快 **2.0%～12.9%** | 两者均用 Greedy，比较离线请求提交至最后一个 token ID 的中位吞吐。 |
| S6 相对 Graph S0 最高 **+37.4%**，相对 Phase 1 Eager 最高 **3.71×** | 两个最大值均来自 Qwen W1。S0 与 S6 的采样策略不同。 |
| 保持随机采样，S3 仅加入两项 Triton 优化仍提高 **7.3%～22.1%** | 同一模型、工作负载与低温随机采样策略。 |
| 双 H800 的 Qwen TP=2 路径相对 S0 提高 **10.9%～21.6%** | GPU 0 与 GPU 4 通过 `SYS` 互连，使用 FastIPC、NUMA pinning 和 NCCL。 |
| AI 辅助四轮搜索的选定配置达到 **2.429 / 2.329 TB/s** | Qwen / Llama W3 的逻辑 KV 读取带宽，分别约为 H800 标称峰值的 72.5% / 69.5%。 |
| Z3 **56/56** 项通过，CLI **63/63** 条重放一致 | 包含 48 项 UNSAT 证明、5 项变异反例、2 项 FIFO 诊断和 1 条分配器可达轨迹。 |

吞吐量由逐轮数据计算，百分比使用未舍入的中位数，带宽使用十进制单位。实验方法、代码、环境与复现记录见 [材料索引](#八可复现指南与材料总索引)。[基线 CSV](../results/baseline_summary.csv) · [端到端 CSV](../results/phase2b/end_to_end_summary.csv) · [AI 搜索 CSV](../results/phase2b/ai_search_trajectory.csv) · [Z3 汇总](../results/phase3_z3/z3_verification_summary.json)

## 一、研究意义与问题背景

离线批量生成用于文档处理、评估和合成数据。当模型与输出长度给定时，单位 GPU 时间生成的 token 数影响生成作业的成本和集群周转。小模型单次 decode 的运算量较低，CPU 构造输入、提交工作和读回 token ID 仍发生在每次迭代。上下文增长后，GPU 又必须按块表访问越来越多的 KV。把模型放上多张 GPU 可以并行计算，但同步和跨 NUMA 传输会进入每层 decode 的执行路径。

nano-vLLM 已实现分页 KV、前缀缓存和 CUDA Graph，代码规模适合从调度器追到内核。vLLM 的 PagedAttention 将逻辑 KV 页映射到可复用的物理存储，并将内存管理与服务调度结合。FlashAttention-2 的线程块与 warp 分工改善了 GPU attention 的并行度，为本项目的 Split-KV 算子提供了直接对照。本文使用同机运行的 vLLM 0.30.0 比较完整引擎的离线吞吐，另用 nano-vLLM 的 FA2 路径对照算子微基准。[PagedAttention 论文](https://doi.org/10.1145/3600006.3613165) · [FlashAttention-2 论文](https://arxiv.org/abs/2307.08691)

基线中 W1 在同一调度迭代反复计算尚未发布的共享前缀，W2 的变长请求引起更多输入准备与 GPU 提交开销，W3 的长上下文扩大了 decode KV 的读取规模。TP=2 又引入独立的通信瓶颈。项目用生成吞吐作为共同目标，通过调度、运行时、算子三个层次的累积消融和对照实验定位收益。

## 二、实验平台、工作负载与评测方法

### 2.1 硬件、拓扑与软件

宿主机使用双路 Intel Xeon Platinum 8558，每路 48 个物理核，共 192 个逻辑 CPU，划分为两个 NUMA 节点。实测单卡为物理 GPU 0。TP=2 使用同型号的 GPU 0 和 4，两卡之间为 `SYS`，路径跨两个 CPU NUMA 节点。每卡 NVML 可见显存为 81,559 MiB，板卡功耗上限为 700 W，最大 SM / 显存时钟为 1,980 / 2,619 MHz。Nsight 设备元数据的峰值为 3.35232 TB/s，统一用 3.35 TB/s 作带宽归一化。[硬件与软件清单](../artifacts/environment_manifest.json) · [拓扑原件](../results/manifest/nvidia_topology.txt) · [板卡记录](../results/manifest/nvidia_gpu_details.txt)

| 物理 GPU | PCI BDF | 本地 NUMA / CPU 集合 | UUID |
| --- | --- | --- | --- |
| 0 | `00000000:09:00.0` | 0 / 0–47, 96–143 | `GPU-8768a358-0a23-92f4-8922-a3cb9d802093` |
| 4 | `00000000:A8:00.0` | 1 / 48–95, 144–191 | `GPU-910de65d-2e94-591b-557e-4b29047bf2fc` |

| 软件 | nano-vLLM 环境 | vLLM 对照环境 |
| --- | --- | --- |
| 引擎 | 0.2.0，基线 `bb823b3`、Phase 2A `506416d`、Phase 2B `e2cfc12` | 0.30.0+cu129 |
| Python / PyTorch | 3.10.20 / 2.8.0+cu128 | 3.10.20 / 2.13.0+cu129 |
| CUDA runtime / NCCL | 12.8 / 2.27.3 | 12.9 / 2.29.7 |
| Triton / Transformers | 3.4.0 / 4.57.3 | 3.7.1 / 5.19.0 |
| Attention 路径 | FlashAttention 2.8.3 与项目 Triton 实现 | 实测选择随 wheel 分发的 FlashAttention 后端 |

宿主运行 Linux 6.8.0-65-generic 和 NVIDIA 575.57.08。使用 Nsight Systems 2024.6.2.225、perf 6.8.12 与 CPython cProfile 采样。两份 BF16 checkpoint 的配置和分片 SHA-256 随清单提供。Qwen3 的投影头与 embedding 共享权重存储。Llama 3.1 使用独立 LM head，本实验使用 BF16 safetensors。Nsight Compute 的硬件性能计数器由驱动限制为管理员使用，本项目使用普通用户权限。[Phase 1 环境与载入记录](phase1_baseline_diagnosis.md) · [归档清单](../artifacts/environment_manifest.json)

### 2.2 负载与公平比较边界

| 负载 | 请求数 | 每请求输入 tokens | 每请求输出 tokens | 总逻辑输入 | 总输出 |
| --- | ---: | --- | --- | ---: | ---: |
| Qwen W1 | 128 | 512 共享 + 64–256 独有 | 128 | 85,982 | 16,384 |
| Qwen / Llama W2 | 256 | 64–512 | 64–256 | 73,555 | 40,847 |
| Qwen / Llama W3 | 64 | 1,024 | 256 | 65,536 | 16,384 |

W1 交错提交四组请求，每组 32 条，共享 512-token 前缀。W2 让请求在不同 decode 步完成，用于观察变长调度、graph padding 和尾批的影响。W3 用较长且等长的输入隔离活跃批次稳定后的 Decode Attention 压力。Qwen 负载由种子 42 生成合成技术文本并离线 tokenize，Llama W2/W3 使用相同的长度设计和本模型的 tokenizer。引擎在同一项比较中接收相同 token ID 和指定输出长度，均忽略 EOS。[负载生成与输入文件](../workloads/) · [Phase 1 工作负载摘要](../results/manifest/verification.json) · [Llama 配置与负载来源](phase2a_results.md)

每个端到端配置先完整 warmup 一轮，再计时三轮。每轮之前清空前缀查询，保留轮内共享。计时从离线提交请求开始，在最终 token ID 返回时结束，排除模型加载、清空缓存和反分词。输出吞吐量为实际生成 token 数除以该轮 wall time。端到端比较用三轮中位数，最小和最大值随 CSV 交付。Phase 1 的阶段吞吐口径有所不同，nano 计整个 host step，vLLM 计前端等待核心输出的区间，混合迭代可进入两类阶段的分母。显存用 NVML 以 20 Hz 采样整卡占用，TP=2 取每 rank 中位数中的较大值。[基线口径](phase1_baseline_diagnosis.md) · [端到端原始统计](../results/phase2b/end_to_end_summary.csv)

双方使用 BF16、4,096 最大上下文、0.9 显存利用率和每迭代 16,384-token 调度预算。nano 的 KV 页为 256 tokens、序列上限 512。vLLM 使用 16-token 块和 1,024 的序列上限，保留自身异步调度配置。S0–S3 用温度 0.0001 的随机采样，S4–S6 与 vLLM 用 Greedy。额外的 S3 对照固定采样策略。GPU guard 在每个 CUDA 子进程启动前检查所选卡显存占用低于 1,000 MiB 且无 compute 进程，按 UUID 隔离可见设备，并保存运行前后快照。该守卫可串行化本项目的 GPU 作业，其他用户的任务仍受共享宿主自身的调度约束。[GPU guard](../benchmarks/gpu_run.py) · [Phase 2B 方法](phase2b_results.md)

## 三、自顶向下的基线测量与瓶颈诊断（Phase 1）

### 3.1 整体吞吐与阶段差距

| 负载与引擎 | Wall (s) | Output tok/s | Prefill tok/s | Decode tok/s | Decode p50 / p95 (ms) | NVML GiB / GPU |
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

Graph 相对 Eager 在 W1、W2、W3 分别提高到 2.70×、2.89×、2.95×。vLLM 单卡仍比 nano Graph 快 21.5%、13.1%、9.4%。Qwen W3 的 nano TP=2 decode 阶段从 9,620 增至 10,580 tok/s，但 prefill 从 233,812 降到 141,044 tok/s，端到端比单卡低 1.5%。W2 的端到端双卡吞吐更低，较单卡少 18.7%。这些结果将调度、GPU 执行与跨 rank 通信分为可独立检查的问题。[基线 CSV](../results/baseline_summary.csv) · [Phase 1 诊断](phase1_baseline_diagnosis.md)

### 3.2 Nsight Systems 分解与 Host 热点

单卡 W2/W3 的生成窗口空闲分别为 20.8% / 17.7%，W2 decode 子区间达到 21.9%。空闲按 NVTX 区间内 kernel、memcpy 与 memset 时间区间的并集计算。CUDA Graph 节点追踪能够看到图内核，它产生的开销与未 profile 的吞吐量分开记录。TP=2 的 W3 在 GPU 0 / 4 上分别空闲 20.2% / 23.9%。双卡汇总采用各 rank kernel duration 之和。[Nsight 归档](../results/profiling/nsys/)

| GPU kernel 类别 | W2 TP=1 | W3 TP=1 | W3 TP=2（两 rank） |
| --- | ---: | ---: | ---: |
| FlashAttention | 57.2% | 62.5% | 25.8% |
| Linear / GEMM | 25.7% | 22.9% | 16.3% |
| Norm / RoPE / Activation | 11.3% | 10.6% | 8.2% |
| Sampler | 4.4% | 2.8% | 1.0% |
| KV Store | 1.2% | 1.1% | 0.8% |
| NCCL AllReduce / 其余 collective | – | – | 42.8% / 4.8% |

TP=2 W3 的 NCCL collective 合计占 47.6% GPU kernel 时间，其中 29,526 次 AllReduce 跨 rank 合计 1.454 s。初始化日志记录 `SHM/direct/direct`。collective 的时长包含等待与两 rank 的重叠，和端到端 wall time 使用不同分母。单卡 W2 的 Host D2H 相关 API 等待为 1.547 s，而设备拷贝区间之和仅 0.423 ms，说明同步等待集中出现在 token 读回附近。[TP=2 记录](../results/profiling/nsys/tp2/W3_long_decode/) · [W2 设备与 Host 拷贝关联](../results/profiling/nsys/tp1/W2_mixed_varlen/cuda_memcpy_correlated.csv)

| 归因证据 | 归档观察 |
| --- | --- |
| `perf stat` 用户态计数 | W1 单卡、W2 单卡、W3 双卡的 IPC 分别为 3.47、3.52、2.25。计数在 warmup 后启用。 |
| W2 单卡 cProfile | `prepare_decode` 累计 165.0 ms，含 `prepare_block_tables` 的 37.4 ms。另有 1,560 次 H2D。 |
| W2 单卡同步点 | `Tensor.tolist` 自身 1,508.7 ms，包含 CUDA 工作尚未完成时的等待。 |
| W3 TP=2 Python IPC | rank 0 的 `write_shm` 累计 35.1 ms，含 `pickle.dumps` 的 21.1 ms。rank 1 的 `Event.wait` 累计 525.6 ms。 |

cProfile 以独立轮次运行。父子调用与两个 rank 之间可重叠，表中时长用于找热点。结合 W2 的 H2D 次数和输入准备栈，可将多次临时小拷贝合并。TP=2 的序列化和调度可以缩短 host 路径，相应收益受更大的 collective 开销约束。[Host 原始与解析记录](../results/profiling/host/) · [热点表来源](phase1_baseline_diagnosis.md)

### 3.3 前缀重复计算和 Decode Roofline

W1 的基线实际执行 32,222 个 prefill tokens，S1 执行 22,494 个，差值 9,728，等价于 19 次 512-token 前缀计算。原因是同一调度 tick 内多条序列查询相同的 miss，而前缀哈希需等首条请求的 prefill 完成后才发布。S1 只让代表请求计算该前缀，其余请求在之后可命中。W2/W3 的初始块互异，重复前缀优化的触发条件很少出现。[Phase 2A 消融 CSV](../results/phase2a/summary.csv) · [Phase 2A 因果记录](phase2a_results.md)

Decode 解析模型给每步计一次唯一模型权重读取，再按活跃行对每个可见上下文位置计一次 KV 读取，每新增位置计一次 KV 写入。Qwen 单卡每步权重为 1,192,099,840 bytes，每缓存 token 为 114,688 bytes。将这些逻辑字节除以实际 decode step 时长得到有效带宽。以 W3 Graph 为例，均摊每输出 token 有 18.63 MB 权重、132.12 MB KV 读和 0.11 MB KV 写，带宽上限约 22.2k decode tok/s，实测为 9.62k decode tok/s。TP=2 使用 rank 0 实际权重体积乘 rank 数，归一化峰值也按 rank 数计算。[Decode Roofline CSV](../results/decode_roofline.csv)

| 配置 | 活跃 Batch | 平均上下文 | 逻辑 MB/token | 逻辑 TB/s | 峰值占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 · eager · TP=1 | 128.0 | 735.7 | 93.81 | 0.546 | 16.3% |
| W2 · eager · TP=1 | 159.2 | 381.4 | 51.34 | 0.364 | 10.9% |
| W3 · eager · TP=1 | 64.0 | 1,152.0 | 150.86 | 0.443 | 13.2% |
| W1 · cudagraph · TP=1 | 128.0 | 735.7 | 93.81 | 1.627 | 48.6% |
| W2 · cudagraph · TP=1 | 159.2 | 381.4 | 51.34 | 1.163 | 34.7% |
| W3 · cudagraph · TP=1 | 64.0 | 1,152.0 | 150.86 | 1.451 | 43.3% |
| W2 · tp2_cudagraph · TP=2 | 159.2 | 381.4 | 51.34 | 1.021 | 15.2% |
| W3 · tp2_cudagraph · TP=2 | 64.0 | 1,152.0 | 150.86 | 1.596 | 23.8% |

## 四、跨软硬件多层次系统优化设计（Phase 2A 与 Phase 2B）

### 4.1 算法与调度层

**前缀感知 Prefill 去重。** 调度器在队头可入场且首个缺失块相同的情况下，先提交一条代表序列。被延后的请求保持 FIFO 相对顺序。代表序列执行完、完整页被发布后，后续 tick 可以把共享页计入前缀命中。该策略依赖块已就绪和可用容量，对首条不可入场和后续容量遭占用两种情况保留原行为。

**消除同一完整块的重复哈希与常数时间块队列。** 每个完整块的滚动哈希由不可变 tokens 和前驱哈希决定，可供后续查询复用。以有序键容器代替线性删除的空闲 deque，保持取队头和释放回队尾的顺序，去掉按块 ID 删除时的队列扫描。这里的 O(1) 对应队列操作。沿前缀查找页面的总成本仍随前缀长度增长。

**可控 Greedy。** 一批温度均不高于 0.001 时，opt-in 路径直接取 argmax。性能 S4–S6 显式用温度 0 与 vLLM 对齐。S3 的随机采样保持原温度，用于独立测试 Triton 的系统收益。[Phase 2A 实现](phase2a_results.md) · [源码差异](../artifacts/nanovllm-sysopt-2026fall.patch)

### 4.2 引擎运行时与 OS / 拓扑层

**持久化 Pinned Staging 与宽图捕获。** 每个 graph bucket 重用一段 pinned arena，原位写入活跃的块表、位置和等长元数据。未使用行的 slot 设置为 `-1`，context length 设置为 0。一次 packed H2D 取代每一步多次小拷贝。启用扩展 Graph 后，logits 投影和 token 采样一起捕获，缩短每步需要由 Python 再提交的路径。

**一步 CPU–GPU Lookahead。** 同一批 decode 在 CUDA 流中通过设备侧 feedback 使用前一步的 sampled token，同时 CPU 用交替 pinned 缓冲区准备下一步。前一步结果仍按原调度顺序提交。只有单 rank、无等待队列、整个运行批次可继续、忽略 EOS、未到完成边界和没有页 rollover 的情况下才启用 lookahead，否则回到同步路径。Phase 2A Qwen 的 W1/W2/W3 分别记录 43、40、127 对重叠 decode。

**NUMA、共享内存 IPC 与 AllReduce。** 每 rank 根据 GPU PCIe 拓扑选择本地 CPU 集合。二进制协议传递 packed decode 整数和 prefill 的调度切片，避免序列对象 pickle 往返。小张量 custom all-reduce 只在探测到 CUDA peer 支持且对称内存可用时尝试，普通 NCCL 处理不适用的情况。该组合在当前拓扑的 graph 初始化中曾挂起，最终 TP=2 配置关闭 custom all-reduce，保留 FastIPC、NUMA 和两项 Triton 开关。NCCL 回退与故障记录见第七节。[Phase 2A 实现与对照](phase2a_results.md) · [TP=2 回退](phase2b_results.md)

### 4.3 GPU 算子、Hopper 微架构和 AI 搜索

**Packed QKV。** 融合算子直接读线性投影的连续行，按 Q/K/V 的偏移取 head，完成 Qwen Q/K RMSNorm 和 RoPE，并把 K/V 写入对应 KV slot。Q 输出供 attention 使用，V 无需参与旋转。Llama 去掉 Q/K 规约，保留频率相关 RoPE scaling、BF16 residual 和独立 LM head。实际部署采用 Qwen 的 `quad`、Llama 的 `pair` decode tiling，prefill 使用 `octet_token`。Add-RMSNorm 与 SiLU × Gate 在 eager 和 graph 的每个受测形状都需通过正确性，且延迟最多慢 3%，因此本次只替换 Llama 的这两条路径。

**Hopper GQA Split-KV Decode。** 每个 CTA 处理一个请求、KV head 及上下文分片，复用同组 Q heads 的 K/V tile。以 MMA 取代初版 SIMT 扫描的逐 head 计算。扫描按 block table 读取物理页，为分片保留 softmax 最大值、分母和加权和，随后以分片最大值重标定并归并。尾部、零上下文和 graph padding 在扫描、归并各自遮蔽。Triton 承担符合约束的 BF16 单 token decode，原 FA2 处理其他形状及 prefill。端到端路径仍包含 GEMM、采样和 Host 调度，算子收益需通过完整 workload 验证。

**AI 辅助演化。** Codex 以 Nsight hotspot、当前引擎约束和上一轮数值、时延结果为输入提出配置。首轮在 SIMT 中测试 head-parallel 与 grouped，第二轮迁移到 grouped MMA 并扫描 tile，第三轮改变 split、warp 与 pipeline，第四轮联合调整这些参数和 eviction policy。选择按 Qwen/Llama 各自三个延迟形状的几何均值，并先通过数值及 graph replay。两模型最终都选 `mma-n64-s4-w4-p2-default`。图 3 的前三轮取首次逐轮执行日志，末轮和 FA2 取完整重放 CSV。这个选定配置来自多形状排名，单独 W3 的最快候选可能不同。[候选日志](../ai_tuner/candidates_log.json) · [搜索提示模板](../ai_tuner/prompt_template.md) · [选定参数](../results/phase2b/best_configs.json) · [选型与实现细节](phase2b_results.md)

| 搜索轮次 | Qwen W3 (GB/s) | Llama W3 (GB/s) |
| --- | ---: | ---: |
| 1 · SIMT head-parallel | 751 | 396 |
| 2 · MMA N64 / S8 | 2,340 | 2,239 |
| 3 · MMA N64 / S4 | 2,399 | 2,173 |
| 4 · 完整重放选定配置 | 2,429 | 2,329 |

离线模式使用归档候选和确定性的测试输入，无需调用 API。在线模式接收 OpenAI 兼容端点、模型名与本机环境变量中的凭据，保存结构化输入、提示词和响应以供重放。阶段内用本地响应 fixture 检查了请求与归档路径。线上 API 调用需单独执行。课程允许 AI 辅助，本项目同时记录内核搜索的候选来源，并使用 Codex 辅助整理图表、复现脚本和报告。[AI tuner 实现](../ai_tuner/run_ai_search.py) · [原始日志和重放数据](../results/phase2b/)

## 五、Z3 形式化验证与正确性保障（Phase 3）

对源提交 `e2cfc12` 中与地址计算、调度和内存状态有关的代码提取整数约束和状态迁移。每项定理以反驳目标的否定得到 UNSAT，对有前提的证明先检查前提可满足。变异反例和 FIFO 诊断用 SAT 给出具体状态，另用约束证明反例在目标顺序下不存在更小见证。[形式化模型](../verification/) · [Phase 3 证明说明](phase3_formal_verification.md)

| 模块 | UNSAT 证明 | SAT 变异 | SAT FIFO 边界 | SAT 可达性 |
| --- | ---: | ---: | ---: | ---: |
| Slot mapping | 8 | 0 | 0 | 0 |
| Allocator & scheduler | 20 | 0 | 2 | 1 |
| Fused kernels | 20 | 0 | 0 | 0 |
| Mutation suite | 0 | 5 | 0 | 0 |

**槽位与分配器。** 对物理 block id $b$、页尺寸 $B$、页内长度 $L$，验证 Decode 的 $bB+L-1$ 位于物理容量内。Prefill 对逻辑页裁剪区间，证明覆盖、相邻首尾衔接和写入不别名。共享页保持只读前缀，Graph padding 对 KV store 和 paged 扫描均被遮蔽。分配器归纳不变量包括 free 与 used 构成互斥划分、`used` 等价于正引用数，以及引用数等于所有者表计数。冷分配、共享、复活、rollover、释放、发布哈希保持不变量。无所有者时容量完整归还。

**BMC 与调度进度。** 模型覆盖 0–12 步、1–4 个物理块、两个请求、每请求最多两个逻辑页和 256-token 页。直接检查 0–3 步，再利用已证明的状态不变量约束 0–12 步的迁移查询。SAT 可达轨迹实际涵盖持有、共享、抢占、复活、跨页和归还。两个 FIFO 反例分别展示队头需要两页、仅余一页时阻塞可运行的后继，以及代表请求发布前缀后同 tick 的分配耗尽空闲容量，导致被延后请求下一 tick 仍需等待。因此进度定理要求届时有足够预算、页和匹配前缀。[BMC / FIFO 原件](../results/phase3_z3/z3_verification_summary.json)

**融合算子、Split-KV 与 Lookahead。** Packed QKV 证明三类 head 的 row-stride、RoPE 成对下标、KV 地址范围和空行写屏蔽。对 tile 对齐的 ceil split，证明每个可见位置唯一覆盖、页号和页偏移有效，以及 scratch 和 reduce index 安全，依赖 `BLOCK_N` 整除页尺寸并且 split 不超过 pitch。Lookahead 证明适用前提下下一行和同步实现具有相同顺序、位置、context 与 cache slot。浮点误差、GPU 执行和 CUDA 流同步用运行时检查补充。

| 刻意注入的变异 | SAT 极小见证及结果 |
| --- | --- |
| Decode slot 少写 `-1` | $B=N=L=1, b=0$。合法 slot 0 变为 1，越过容量 1。 |
| Store 忽略 graph sentinel | 逻辑 batch 1、bucket 2，padding 行 1 的 slot 和写偏移均为 -1。 |
| 释放首个 owner 就归还页 | 初始引用数 2，释放后仍为 1，同页被标为 used 和 free。 |
| Split 长度使用 floor | $C=1,S=2$ 时宽度为 0，位置 0 无分片覆盖。 |
| packed V 基址按 Q head 数偏移 | $N=1,H_q=2,H_{kv}=1,D=2$，首个 V 分量从合法偏移 6 移到 8，达到容量 8。 |

原套件由 Z3 4.15.4 运行。56 项查询之外，CLI 单独复查 7 项最小性查询，共 63 条 SMT-LIB2，全部返回预期状态。GPU 方面，Phase 2B 在 Qwen 的 24 条请求、309 个输出 token 和 Llama 的 16 条请求、206 个输出 token 上验证了 S4/S5/S6 的 Greedy slice 一致性。微基准还用 FP32 参考和 FA2 交叉检查边界 case，并检查 graph 零上下文输出和 KV padding 写屏蔽。[Z3 归档](../results/phase3_z3/z3_verification_summary.json) · [CLI 记录](../results/phase3_z3/cli_replay.json) · [Qwen slice](../results/phase2b/tests/qwen.json) · [Llama slice](../results/phase2b/tests/llama.json)

## 六、完整实验结果与 vLLM 0.30.0 对比

### 6.1 累计消融与采样控制

| Phase 2A 配置 | Qwen W1 | Qwen W2 | Qwen W3 | Llama W2 | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 | 15,160 | 19,650 | 8,284 | 5,061 | 2,363 |
| S1 | 15,695 | 19,465 | 8,224 | – | – |
| S2 | 15,776 | 19,557 | 8,235 | – | – |
| S3 | 15,988 | 19,641 | 8,346 | – | – |
| S4 | 16,750 | 20,678 | 8,617 | 5,115 | 2,384 |
| vllm | 18,309 | 22,162 | 9,068 | 5,324 | 2,552 |

Phase 2A 的 Qwen S4 将 W1 推到 16,750 tok/s，仍低于 Phase 1 的 vLLM 18,309 tok/s。W2/W3 的随机 S3 接近 S0，表明减少 host 工作量可以改善部分间隙，长上下文算子的吞吐仍需单独优化。Llama 在 Phase 2A 只测 S0 与 S4，两者的逐轮范围相交。末阶段用同一批 Phase 2B 单卡运行比较 S0–S6 与 vLLM。Eager 引自 Phase 1，空项表示该期未执行对应配置。[Phase 2A CSV](../results/phase2a/summary.csv) · [Phase 2B 端到端 CSV](../results/phase2b/end_to_end_summary.csv)

| 配置 | Qwen W1 | Qwen W2 | Qwen W3 | Llama W2 | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 1 Eager | 5,579 | 6,774 | 2,813 | – | – |
| S0 · Graph 基线 | 15,064 | 19,571 | 8,228 | 5,031 | 2,346 |
| S1 · 调度与块管理 | 15,654 | 19,426 | 8,193 | 5,023 | 2,361 |
| S2 · Staging 与 Graph | 15,754 | 19,537 | 8,272 | 5,012 | 2,352 |
| S3 · Lookahead 与 NUMA | 15,997 | 19,621 | 8,324 | 4,998 | 2,355 |
| S4 · Greedy | 16,724 | 20,636 | 8,572 | 5,022 | 2,367 |
| S5 · 融合算子 | 17,889 | 21,754 | 9,039 | 5,299 | 2,477 |
| S6 · 融合算子与 Paged Decode | 20,703 | 23,650 | 9,793 | 5,418 | 2,594 |
| vLLM 0.30.0 · Greedy | 18,338 | 22,109 | 9,067 | 5,310 | 2,539 |
| S6 相对 S0 | +37.4% | +20.8% | +19.0% | +7.7% | +10.5% |
| S6 相对 S4 | +23.8% | +14.6% | +14.2% | +7.9% | +9.6% |
| S6 相对 vLLM | +12.9% | +7.0% | +8.0% | +2.0% | +2.1% |

![图 1 单卡端到端消融](figures/fig1_e2e_ablation_vs_vllm.png)

**图 1** 单 H800 离线吞吐量。各 panel 各自标定纵轴。Qwen 的 Eager 来自 Phase 1，S0–S6 与单卡 vLLM 来自 Phase 2B。S4 和 vLLM 的采样策略相同，S6 将五项吞吐全部推至 vLLM 对照之上。Llama 两项的最小 / 最大实测区间分别可见于 CSV，收益幅度小于 Qwen。[矢量图](figures/fig1_e2e_ablation_vs_vllm.pdf) · [端到端 CSV](../results/phase2b/end_to_end_summary.csv)

| 负载 | S3 | S3 + Triton | 变化 |
| --- | ---: | ---: | ---: |
| Qwen W1 | 15,997 | 19,534 | +22.1% |
| Qwen W2 | 19,621 | 22,186 | +13.1% |
| Qwen W3 | 8,324 | 9,387 | +12.8% |
| Llama W2 | 4,998 | 5,365 | +7.3% |
| Llama W3 | 2,355 | 2,579 | +9.5% |

两组均保持低温随机采样，开启融合算子与 paged decode 后五项吞吐量均有提升。Qwen W1 的端到端吞吐提高 22.1%，Llama W2 提高 7.3%。该对照剥离了 S4 的 Greedy 变更，仍包含同时启用两类 Triton 优化的复合效应。[随机采样对照原件](../results/phase2b/end_to_end_summary.csv)

### 6.2 Nsight 时间线与内核构成

| Qwen | 生成窗口 GPU 空闲 | Decode GPU 空闲 | H2D 次数 |
| --- | ---: | ---: | ---: |
| W2 | 20.75% → 18.22% | 21.87% → 19.35% | 1,560 → 285 |
| W3 | 17.70% → 11.04% | 18.66% → 11.10% | 1,554 → 279 |

| S4 → S6 | Decode (ms) | Norm / RoPE / SiLU / KV (ms) | Decode 占比 | 融合组占比 | 逻辑 KV TB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen W2 | 995.54 → 867.11 (-12.9%) | 212.44 → 110.36 (-48.1%) | 57.5% → 58.2% | 12.3% → 7.4% | 1.783 → 2.048 |
| Qwen W3 | 1,061.45 → 973.06 (-8.3%) | 205.57 → 101.67 (-50.5%) | 61.0% → 62.8% | 11.8% → 6.6% | 2.031 → 2.216 |
| Llama W3 | 1,313.97 → 1,166.76 (-11.2%) | 891.39 → 357.28 (-59.9%) | 19.4% → 19.2% | 13.2% → 5.9% | 1.875 → 2.112 |

![图 2 Nsight GPU 时间线与热点转移](figures/fig2_nsys_bottleneck_shift.png)

**图 2** 左侧为 S4/S6 的两类 GPU kernel 累计时间，右侧为 Phase 1/S4 的 GPU idle 与 H2D 次数。空闲按活动时间并集口径，内核占比按 kernel 累计时间口径。W3 S4 的 packed staging 将 H2D 次数降至 279，W3 的 D2H API 累计时间由 1.588 s 下降到 0.143 s。S6 的 Qwen W3 Decode Attention 绝对时间下降 8.3%，其他算子组下降更快，使 Decode Attention 在剩余 kernel 时间中的占比升至 62.8%。[矢量图](figures/fig2_nsys_bottleneck_shift.pdf) · [S4 时间线](../results/phase2a/profiling/S4_greedy_parity/) · [S4/S6 算子分类](../results/phase2b/profiling/)

### 6.3 微基准与 AI 轨迹

| 算子 (µs) | Qwen W2-mid | Qwen W2-tail | Qwen W3 | Llama W2-mid | Llama W2-tail | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FA2 · auto | 150.43 | 25.70 | 144.90 | 150.56 | 25.86 | 142.40 |
| FA2 · 4 | 158.40 | 24.48 | 161.23 | 163.54 | 24.70 | 156.21 |
| FA2 · 8 | 171.33 | 27.23 | 160.26 | 179.71 | 27.74 | 168.13 |
| FA2 · 16 | 189.31 | 29.28 | 172.90 | 206.05 | 30.02 | 176.02 |
| FA2 · 32 | 237.63 | 34.59 | 191.17 | 266.59 | 35.46 | 196.51 |
| Triton（选定） | 128.19 | 22.02 | 124.32 | 140.45 | 22.91 | 129.66 |

| 行数与形状 | Qwen (µs) | Llama (µs) |
| --- | ---: | ---: |
| 16 · decode_small | 184.96 → 5.60 | 97.74 → 5.57 |
| 64 · decode | 194.62 → 6.43 | 96.19 → 6.70 |
| 168 · decode_large | 188.85 → 6.43 | 94.78 → 7.62 |
| 4096 · prefill | 187.47 → 33.15 | 265.02 → 46.18 |

| 模型与行数 | Add-RMSNorm Eager | Add-RMSNorm Graph | SiLU × Gate Eager | SiLU × Gate Graph |
| --- | ---: | ---: | ---: | ---: |
| Qwen · 16 | 5.33 → 4.99 | 1.43 → 1.55 | 4.83 → 5.34 | 1.36 → 1.35 |
| Qwen · 64 | 4.99 → 5.65 | 1.54 → 1.63 | 5.54 → 5.63 | 1.51 → 1.51 |
| Qwen · 168 | 5.79 → 5.34 | 1.69 → 1.75 | 5.98 → 6.11 | 1.80 → 2.21 |
| Qwen · 4096 | 17.57 → 17.06 | 8.43 → 7.60 | 31.04 → 35.78 | 29.26 → 36.93 |
| Llama · 16 | 8.42 → 5.44 | 3.24 → 1.95 | 5.60 → 4.77 | 2.15 → 1.54 |
| Llama · 64 | 8.77 → 5.79 | 3.51 → 2.10 | 7.87 → 6.82 | 4.43 → 3.14 |
| Llama · 168 | 10.22 → 7.52 | 4.06 → 2.57 | 13.44 → 10.37 | 9.66 → 6.65 |
| Llama · 4096 | 66.27 → 49.94 | 65.33 → 48.57 | 291.49 → 146.72 | 288.05 → 165.84 |

![图 3 AI 辅助搜索与 FA2 split sweep](figures/fig3_ai_tuner_trajectory.png)

**图 3** 逻辑 KV 字节数除以 W3 算子中位时延。首轮 head-parallel SIMT 为 751 / 396 GB/s，第二轮 MMA 为 2,340 / 2,239 GB/s。第四轮选定配置达 2,429 / 2,329 GB/s。W2 常态、尾批和 W3 的完整重放中，选定 Triton 均快于本实验的 FA2 auto 与固定 split 配置。Packed QKV 测量包含原多次 Python launch 的 stream 间隙。逐点算子报告 eager 和 CUDA Graph 结果，用于避免将微基准的单形状收益直接作为部署依据。[矢量图](figures/fig3_ai_tuner_trajectory.pdf) · [微基准与轨迹 CSV](../results/phase2b/ai_search_trajectory.csv) · [Phase 2B 微基准方法](phase2b_results.md)

### 6.4 TP=2 与同拓扑 vLLM 对照

| Qwen TP=2 | S0 | S6 + FastIPC / NUMA (NCCL) | Phase 1 vLLM TP=2 | 相对 S0 | 相对 vLLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| W2 | 15,985 | 17,734 | 20,572 | +10.9% | -13.8% |
| W3 | 8,115 | 9,864 | 9,941 | +21.6% | -0.8% |

![图 4 双卡吞吐量与 Z3 结果](figures/fig4_tp2_and_z3_overview.png)

**图 4** 左侧在 GPU 0/4、`SYS` 链路上比较 TP=2 吞吐，vLLM 值来自 Phase 1 的独立运行期。图下方的随机采样收益来自单卡。右侧为四模块 SMT 检查及独立 CLI 重放。优化后的 W3 达到 9,864 tok/s，仍较同拓扑 vLLM 的 9,941 tok/s 低 0.8%。W2 改善明显但差距仍为 13.8%。这些结果显示 NCCL 路径上的 host 与算子优化有可测收益，跨 NUMA collective 仍限制双卡速度。[矢量图](figures/fig4_tp2_and_z3_overview.pdf) · [TP=2 原始轮次](../results/phase2b/qwen_tp2/) · [Phase 1 vLLM TP=2](../results/baseline/vllm/tp2_cudagraph/)

## 七、局限性、失败记录与后续展望

**W1 的 BF16 差异与开关隔离。** 全量 Greedy W1 中，128 条请求均达到指定 token 数，125 条序列与 S0 完全一致。单独开启 Fast BlockManager 时全部一致。单独开启 Prefix Dedup 时复现了三个变化。首个分歧点的候选 logit 位移为当前量级的一个 BF16 ULP，改变了近并列候选的 argmax。证据将变化定位到 prefill 调度，具体贡献内核尚未隔离。需要逐 token 复现 S0 时可保持 prefix 开关关闭。[全量记录](../results/phase2a/correctness/full_prefix.json) · [逐 flag 与 logits 诊断](../results/phase2a/correctness/prefix_diagnostic.json)

| 请求 / 输出索引 | S0 → Dedup token | S0 logits | Dedup logits |
| --- | --- | --- | --- |
| 6 / 30 | 23 → 24 | 18.625 / 18.625 | 18.500 / 18.625 |
| 16 / 67 | 25099 → 12002 | 17.875 / 17.750 | 17.750 / 17.750 |
| 19 / 24 | 6358 → 4426 | 17.375 / 17.250 | 17.375 / 17.375 |

**全量输出与切片检查的覆盖范围。** Phase 2B 五项全量负载中，S4、S5、S6 的完成哈希各异。每个阶段自身的三轮哈希可复现，固定输出数量检查通过。短切片 token parity 仅覆盖切片。后续可加入逐步 top-k margin、按批次形状定位首个差异，结合语义质量评估判断部署影响。[含 completion hashes 的 CSV](../results/phase2b/end_to_end_summary.csv)

**TP=2 symmetric memory 故障和 NCCL 回退。** 带 custom all-reduce 的 S6 首次启动在两 rank 持续繁忙、两分钟以上无 warmup 输出后终止。85 s 的有界重试仍挂起。rank 0 栈在 `capture_decode_graphs → execute` 的 eager warmup argmax，rank 1 栈在 `torch._inductor.runtime.triton_heuristics._make_launchers → torch.cuda.synchronize`。现有采样确定了挂起阶段和等待位置，尚未确认 collective、编译同步和 graph 初始化之间的因果关系。归档性能使用 `S6_tp2_nccl`，后续应单独测试 rank 间 capture 对齐和 symmetric-memory 通信路径。[初次终止记录](../results/phase2b/qwen_tp2/S6_tp2/termination.json) · [重试与两 rank 栈](../results/phase2b/qwen_tp2/S6_tp2_diagnostic/launch.log) · [NCCL 回退记录](../results/phase2b/qwen_tp2/S6_tp2_nccl/launch.log)

**带宽与 NUMA 外推边界。** 普通用户无法读取 `ncu` 的硬件 HBM 计数器。Decode Roofline 估算权重和 KV 的逻辑流量，算子和 Nsight 对比中的有效 KV 带宽只计 KV 的逻辑读取。L2 命中和共享页会降低实际 HBM 流量，额外读写也可能增加物理流量。GPU 0 本地 / 远端 NUMA 对照的吞吐差距小于 0.4%，GPU 4 的远端对照则因占用被守卫拒绝。现有结果支持保留绑核参数和拓扑记录。要量化 NUMA 独立效应，需要同卡交错运行、完整双向对照与更严格的宿主隔离。[Phase 1 Roofline 方法](phase1_baseline_diagnosis.md) · [NUMA 原始记录](../results/phase2a/numa/) · [Phase 2A 边界](phase2a_results.md)

**外部有效性。** 现有结论针对本机 Hopper、BF16、固定输出长度的离线批处理，目标指标为总输出吞吐。在线到达、时限约束、TTFT/TPOT、能耗、其他拓扑和模型规格需要独立实验。建议沿用当前 token-ID 口径增加在线到达与分位延迟指标，并在可访问硬件计数器时验证解析带宽对真实 HBM 流量的预测。

## 八、可复现指南与材料总索引

在项目根目录执行相应命令。CPU 路径需要 Git、带 NumPy / Matplotlib 的 Python，以及 Z3 4.15.4 的 Python binding 和独立 CLI。GPU 路径还需要清单对应的 BF16 权重和 nano Python 环境。全量模式使用 vLLM Python 环境、Nsight Systems 和可读取用户态计数器的 perf。

```bash
./scripts/run_all.sh --help
./scripts/run_all.sh --mode cpu-only
./scripts/run_all.sh --mode quick --gpu 0
./scripts/run_all.sh --mode full --gpu 0
./scripts/run_all.sh --mode full --gpu 0 --tp2-gpus 0,4
```

`cpu-only` 复核原始文件指纹，使用随包 Git 对象在私有工作树应用补丁，再执行 Z3 与 CLI，按归档数据重建汇总表和四张图。`quick` 增加由 GPU guard 启动的候选 replay、内核单测与双模型 Greedy slice。`full` 重新生成 token-ID 工作负载，运行 Phase 1、2A、2B 的测量、vLLM 对照、perf/cProfile/Nsight、AI 重放和正确性检查，并在新目录生成现场清单与图表。加上 `--tp2-gpus 0,4` 时复测跨 NUMA TP=2，默认使用已通过完整负载的 NCCL 分支。复跑归档在 [results/reproductions/](../README.md#reproduce-the-experiments)，图 4 若无 TP=2 现场测量则在该次输出中标记省略。[运行脚本](../scripts/run_all.sh) · [环境清单](../artifacts/environment_manifest.json)

若已有上游克隆，可在独立 checkout 中手动验证提交差异。完整复现脚本会将随包浅克隆的边界设置在 `bb823b3`，加载两个 refs 并检查对象，再将补丁通过 index 应用并确认 tree ID 等于 `e2cfc12` 的 tree。运行日志中同时保留求解器与 CLI 的新结果。

```bash
# 在已处于 bb823b3 的临时引擎 checkout 中执行
git apply --check --index /absolute/path/to/sysopt-project/artifacts/nanovllm-sysopt-2026fall.patch
```

| 课程要求 | 交付材料与验证位置 |
| --- | --- |
| 真实程序和环境、测量与分析 | [Phase 1 基线](phase1_baseline_diagnosis.md) · [运行环境](../artifacts/environment_manifest.json) · [基线原始轮次](../results/baseline/) · [Roofline CSV](../results/decode_roofline.csv) |
| 跨层优化、消融与相关工作比较 | [Phase 2A 报告](phase2a_results.md) · [Phase 2B 报告](phase2b_results.md) · [Phase 2A CSV](../results/phase2a/summary.csv) · [Phase 2B CSV](../results/phase2b/end_to_end_summary.csv) |
| 源码、配置、原始及中间数据 | [补丁](../artifacts/nanovllm-sysopt-2026fall.patch) · [源码对象包](../artifacts/nanovllm-engine.bundle) · [固定工作负载](../workloads/) · [数据总目录](../results/) · [汇总表](../artifacts/summary_tables.md) |
| 自动化测量与分析 | [复现入口](../scripts/run_all.sh) · [Benchmark runners](../benchmarks/) · [Profiling](../profiling/) · [制图脚本](../scripts/generate_figures.py) |
| AI 辅助与可重放性 | [AI tuner](../ai_tuner/) · [逐轮轨迹 CSV](../results/phase2b/ai_search_trajectory.csv) · [选定配置](../results/phase2b/best_configs.json) |
| 形式化验证与实验正确性 | [Phase 3 报告](phase3_formal_verification.md) · [Z3 套件](../verification/) · [独立 CLI 重放](../results/phase3_z3/cli_replay.json) · [GPU 测试](../tests/) |

提交入口见 [项目 README](../README.md)。
