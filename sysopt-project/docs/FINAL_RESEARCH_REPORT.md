# 基于 nano-vLLM 的大模型推理跨层性能优化研究报告

> **课程**：华东师范大学研究生课程《系统优化》（L8 第 49 页课程项目）  
> **硬件环境**：双路 Intel Xeon Platinum 8558 · ≤ 2× NVIDIA H800 80GB  
> **优化对象**：`nano-vLLM`（基线 `bb823b3` → 优化提交 `e2cfc12`） · **对照参考**：`vLLM 0.30.0`、`FlashAttention-2 (2.8.3)`  
> **AI 使用声明**：本项目协同使用 Google Gemini 系列模型与 OpenAI ChatGPT 系列模型，辅助完成实验自动化脚本编写、代码性能优化迭代以及报告文字与图表的排版整理；所有实验数据与验证结果均在本机真实环境下独立运行并核实。

---

## 摘要

- **单卡端到端优化**：在 1× H800 的 5 项离线生成负载上，`S6` 较原版 Graph 基线 `S0` 提升 **7.7%～37.4%**（较 Eager 基线提升 **3.48×～3.71×**），离线吞吐与同机 `vLLM 0.30.0` 处于同一量级。
- **固定随机采样对照**：保持原版低温随机采样不变（`S3 → S3 + Triton`），5 项负载吞吐提升 **7.3%～22.1%**。
- **双卡 TP=2 优化**：在跨 NUMA（`SYS`）双 H800 上，优化配置较 `TP=2 S0` 提升 **10.9%（W2）** 与 **21.6%（W3）**。
- **自动化、AI 辅助与形式化验证**：提供 `cpu-only` / `quick` / `full` 三模式一键复现脚本；通过 4 轮 AI 辅助搜索将 W3 逻辑 KV 带宽提升至 **2.429 / 2.329 TB/s**（H800 峰值 3.35 TB/s 的 **72.5% / 69.5%**）；Z3 形式化验证通过 **56/56** 项检查，63 条 SMT-LIB2 查询经独立 CLI 重放一致。

---

## 一、研究意义

大语言模型（LLM）离线批量推理广泛用于文档处理、评测与数据生成，核心指标为单位 GPU 时间内的输出吞吐量（output tokens/s）。轻量推理引擎 `nano-vLLM` 结构清晰，已内置分页 KV Cache、前缀缓存和 CUDA Graph，适合全栈分析；但在实测中，其默认配置在单卡上相对 `vLLM 0.30.0` 仍有 **9.4%～21.5%** 的吞吐差距，双卡 TP=2 在 W2 上相对单卡还出现 **18.7%** 的性能回退。

LLM 推理的性能瓶颈同时分布于**调度算法、CPU–GPU 运行时、OS 拓扑与 GPU 算子**多个层次：小模型易受前缀重复计算与 Host 提交空泡影响，长上下文与 8B 模型主要受限于分页 Decode Attention 的显存带宽，多卡并行则引入跨 NUMA 通信开销。本项目遵循“**测量 → 分析 → 优化 → 验证**”流程，从三个软硬件层次开展协同优化，并配套自动化复现脚本、AI 辅助内核搜索与 Z3 形式化验证。

---

## 二、研究方法

### 2.1 实验平台与负载设计

| 维度 | 配置 |
| --- | --- |
| **CPU 与内存** | 双路 Intel Xeon Platinum 8558（96 核 / 192 线程，2 NUMA 节点），1.0 TiB RAM |
| **GPU 与拓扑** | NVIDIA H800 80GB（单卡用 GPU 0 / NUMA 0；双卡 TP=2 用 GPU 0 + GPU 4，跨 NUMA `SYS` 互联），HBM3 标称峰值 3.35 TB/s |
| **软件栈** | Linux 6.8.0 · Driver 575.57.08 · `nano-vLLM 0.2.0`（PyTorch 2.8.0+cu128、Triton 3.4.0、FA2 2.8.3、NCCL 2.27.3） · `vLLM 0.30.0`（PyTorch 2.13.0+cu129、Triton 3.7.1、NCCL 2.29.7） |
| **分析与验证工具** | Nsight Systems 2024.6 · `perf` 6.8.12（用户态） · `cProfile` · Z3 4.15.4（Python 绑定 + 独立 CLI） |

实验设计 5 组固定 token ID 的离线批量生成负载（统一 BF16、`max_model_len=4096`、`gpu_memory_utilization=0.9`、`ignore_eos=True`；每配置预热 1 轮后计时 3 轮取中位数，窗口覆盖请求提交至最终 token ID 返回）：

| 负载 | 模型 | 请求数 | 输入长度 | 输出长度 | 总输出 tokens | 考察重点 |
| --- | --- | ---: | --- | --- | ---: | --- |
| **W1** | Qwen3-0.6B | 128 | 512 共享前缀 + 64–256 独有 | 128 | 16,384 | 前缀缓存命中与调度去重 |
| **W2** | Qwen3-0.6B / Llama-3.1-8B | 256 | 64–512（变长） | 64–256（变长） | 40,847 | Host 提交、Graph padding、采样器 |
| **W3** | Qwen3-0.6B / Llama-3.1-8B | 64 | 1,024 | 256 | 16,384 | 长上下文 KV 带宽与 TP=2 通信 |

### 2.2 瓶颈定位（测量 → 分析）

对未修改的 `nano-vLLM`（`bb823b3`）采集 `nsys` 时间线、`perf`/`cProfile` 与基于逻辑字节数估算的 Decode Roofline，定位出五类主要瓶颈：

| 瓶颈层级 | 基线实测现象 | 根因与优化切入点 |
| --- | --- | --- |
| **算法/调度层** | W1 实际计算 **32,222** 个 prefill tokens（`vLLM` 为 **22,494**，多算 9,728 tokens） | 同调度步内多条共享未发布前缀的请求并发 miss；需前缀感知去重调度 |
| **运行时/Host 层** | 单卡 W2/W3 GPU 空闲 **20.8% / 17.7%**；W2 `prepare_decode` 占 165 ms、发 **1,560** 次 H2D；`Sampler` 占 4.4% | 同步 `.tolist()` 阻塞流水线，每步反复建小 pinned tensor 且 logits/采样在 Graph 外 |
| **GPU 融合算子层** | Norm / RoPE / Activation / KV-Store 占单卡 GPU 内核 **11.7%～12.5%** | 每层 5+ 次独立访存密集 kernel 往返 HBM，可合并为单遍融合算子 |
| **GPU 注意力层** | FA2 Split-KV Decode 占单卡内核 **57.2%（W2）/ 62.5%（W3）**；W3 逻辑带宽约 **1.451 TB/s（43.3% 峰值）** | 小 GQA 组（`G=2/4`）在 FA2 下分片与并行度欠佳，可面向 Hopper 定制并调优 |
| **多卡/拓扑层** | TP=2 W3 中 NCCL 占两 rank 累计内核 **47.6%**（29,526 次 AllReduce）；每步 `pickle.dumps(seqs)` | 跨 NUMA `SYS` 通信开销高，同时存在 Python 对象序列化与跨核调度开销 |

### 2.3 跨软硬件三层优化方案

所有优化均作为 `Config` 独立开关加入引擎（默认关闭），并补充了 `Meta-Llama-3.1-8B`（Llama 3 频率缩放 RoPE 与独立 LM Head）支持：

1. **层次 1 · 算法与调度层（`S1`、`S4`）**
   - **前缀感知 Prefill 去重**：对首个未命中前缀块相同的等待请求，当前步仅准入 1 条代表序列，待其发布前缀哈希后再放行同组请求，将 W1 Prefill 计算量从 **32,222 降至 22,494**。
   - **零重复哈希与 O(1) 块队列**：缓存完整块滚动哈希避免重复计算；以有序键结构替换空闲块 `deque.remove` 的线性扫描。
   - **Greedy 快速路径（`S4`）**：低温/贪婪批次直接 `argmax`，省去 `[bs, vocab]` FP32 softmax 与指数分布缓冲分配。

2. **层次 2 · 引擎运行时与 OS/拓扑层（`S2`、`S3`、TP=2）**
   - **持久化 Pinned Staging 与宽图捕获（`S2`）**：按 CUDA Graph bucket 复用固定 pinned arena，将解码元数据合并为每步 **1 次 packed H2D**；将 `compute_logits` 与采样纳入 CUDA Graph。
   - **1-Step CPU–GPU 异步 Lookahead（`S3`）**：在稳定 decode 段设备侧直接复用上一步 sampled token，同时 CPU 交替准备下一步输入，缩短同步读回导致的空泡。
   - **OS NUMA 绑核与二进制 TP IPC**：按 GPU PCI BDF 自动绑定本地 NUMA CPU；TP=2 以紧凑二进制帧替代 `pickle.dumps(seqs)`，集体通信沿用稳定的标准 NCCL 路径。

3. **层次 3 · GPU 算子与微架构层 + AI 辅助内核搜索（`S5`、`S6`）**
   - **Packed QKV 融合算子（`S5`）**：单 Triton kernel 一次读取连续 QKV 投影，在寄存器内完成 Qwen Q/K RMSNorm 与 RoPE，并将 K/V 直接写入分页 KV Cache（自动屏蔽 `slot=-1`）。Add-RMSNorm 与 SiLU×Gate 经全形状测速筛选后在 Llama 上启用。
   - **Hopper GQA Split-KV Paged Decode（`S6`）**：两阶段 Triton FlashDecoding（静态 FP32 scratch，支持 CUDA Graph），采用 16-row Tensor Core MMA（`mma.sync.aligned.m16n8k16`）与 FP32 online softmax，按 GQA 组复用 K/V tile。
   - **4 轮 AI 辅助搜索闭环**：输入 `nsys` 热点、H800 参数（132 SMs / 3.35 TB/s）与上一轮实测带宽，迭代提出 19 个 decode 候选与 6 种 packed tiling；每候选先通过 FP32/FA2 数值校验（`max_abs ≤ 0.0078125`、`cos ≥ 0.99999`）与 CUDA Graph 重放检查再测速，支持离线重放与在线 OpenAI 兼容接口。

### 2.4 Z3 形式化验证与正确性检验

使用 `Z3 4.15.4` 对提交 `e2cfc12` 的地址映射、块分配器、融合算子索引与异步守卫建立纯 CPU SMT 模型，共通过 **56 项检验**，全部 **63 条 SMT-LIB2 查询**均经独立 `z3` CLI 重放一致：

| 验证模块 | 检验内容 | 结果 |
| --- | --- | --- |
| **1. 槽位映射安全** | Decode/Prefill 槽位不越界、区间无缝覆盖、写入不别名、共享前缀写隔离、`slot=-1` 写屏蔽 | **8 / 8 UNSAT** |
| **2. 分配器与调度器** | `free ∩ used = ∅`、`|free|+|used|=N`、引用计数双射、无 OOM 准入、零泄漏归还（归纳 + 0–12 步 BMC）；O(1) 队列等价；前缀去重安全性 | **20 UNSAT** + 1 可达轨迹 + 2 FIFO 诊断 |
| **3. 融合算子与异步守卫** | Packed QKV 偏移与 RoPE 成对双射等价；Split-KV 完整无重叠覆盖；1-step Lookahead 批次顺序与槽位不变性 | **20 / 20 UNSAT** |
| **4. 变异反例测试** | 刻意注入 5 类典型 Bug（槽位少 `-1`、忽略 `-1` sentinel、过早归还页、floor split 丢尾、V 步长误用 $H_q$） | **5 / 5 SAT 全部捕获**（均证极小见证） |

运行时校验方面，Qwen3（24 请求 / 309 tokens）与 Llama-3.1-8B（16 请求 / 206 tokens）切片在 `S4`/`S5`/`S6` 上 **515/515** 贪婪 token 一致，Llama 3.1 8B 参考提示词 12/12 top-1 token 与 HuggingFace `transformers` 一致。

---

## 三、实验结果

### 3.1 单卡 H800 逐层消融（Eager → S0 → S6）

下表为 1× H800 离线生成中位吞吐（output tokens/s）：

| 阶段 | 优化内容 | Qwen W1 | Qwen W2 | Qwen W3 | Llama W2 | Llama W3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Eager** | 未开启 CUDA Graph 基线 | 5,579 | 6,774 | 2,813 | – | – |
| **S0** | 原版 `nano-vLLM`（CUDA Graph） | 15,064 | 19,571 | 8,228 | 5,031 | 2,346 |
| **S1** | + 前缀去重调度 & O(1) 块管理 | 15,654 | 19,426 | 8,193 | 5,023 | 2,361 |
| **S2** | + 持久化 Pinned Staging & 宽图采样 | 15,754 | 19,537 | 8,272 | 5,012 | 2,352 |
| **S3** | + 1-Step Lookahead & OS NUMA 绑核 | 15,997 | 19,621 | 8,324 | 4,998 | 2,355 |
| **S4** | + Greedy 采样路径 | 16,724 | 20,636 | 8,572 | 5,022 | 2,367 |
| **S5** | + Triton 融合算子（Packed QKV 等） | 17,889 | 21,754 | 9,039 | 5,299 | 2,477 |
| **S6** | **+ AI 调优 Hopper Split-KV Decode** | **20,703** | **23,650** | **9,793** | **5,418** | **2,594** |
| **提升** | **`S6` 相对 `S0`（相对 Eager）** | **+37.4% (3.71×)** | **+20.8% (3.49×)** | **+19.0% (3.48×)** | **+7.7%** | **+10.5%** |

![图 1 单卡端到端消融](figures/fig1_e2e_ablation_vs_vllm.png)

固定原版低温随机采样，仅开启两项 Triton 算子优化（`S3 → S3 + Triton`），5 项负载的端到端吞吐变化如下：

| 随机采样对照（output tok/s） | Qwen W1 | Qwen W2 | Qwen W3 | Llama W2 | Llama W3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `S3` | 15,997 | 19,621 | 8,324 | 4,998 | 2,355 |
| `S3 + Triton 融合 & Split-KV` | **19,534 (+22.1%)** | **22,186 (+13.1%)** | **9,387 (+12.8%)** | **5,365 (+7.3%)** | **2,579 (+9.5%)** |

### 3.2 Nsight 时间线与 AI 辅助搜索演化

1. **运行时与算子耗时改善（`nsys`）**：
   - W2/W3 的 H2D 次数分别由 **1,560 → 285**、**1,554 → 279**（减少 **5.5×**）；W3 GPU 空闲率由 **17.70% → 11.04%**（W2 `20.75% → 18.22%`），W3 同步 D2H Host 等待由 **1.588 s → 0.143 s**。
   - `S4 → S6` 算子级降耗与逻辑 KV 带宽提升：

| 负载 | Decode Attention 耗时 (`S4 → S6`) | 融合算子组耗时 (`S4 → S6`) | 有效逻辑 KV 带宽 (`S4 → S6`) |
| --- | ---: | ---: | ---: |
| **Qwen W2** | 995.54 → 867.11 ms (**-12.9%**) | 212.44 → 110.36 ms (**-48.1%**) | 1.783 → 2.048 TB/s（61.1% 峰值） |
| **Qwen W3** | 1,061.45 → 973.06 ms (**-8.3%**) | 205.57 → 101.67 ms (**-50.5%**) | 2.031 → 2.216 TB/s（66.1% 峰值） |
| **Llama W3** | 1,313.97 → 1,166.76 ms (**-11.2%**) | 891.39 → 357.28 ms (**-59.9%**) | 1.875 → 2.112 TB/s（63.0% 峰值） |

![图 2 Nsight GPU 时间线与热点转移](figures/fig2_nsys_bottleneck_shift.png)

2. **4 轮 AI 辅助内核演化与微基准**：
   - Packed QKV 融合算子在 decode（bs=64）将延迟从 **194.62 → 6.43 µs（Qwen）**、**96.19 → 6.70 µs（Llama）**。
   - 4 轮 AI 搜索将 W3 Split-KV Decode 逻辑带宽从首轮 SIMT 的 **751 / 396 GB/s** 提升至第 4 轮选定配置（`mma-n64-s4-w4-p2-default`）的 **2,429 / 2,329 GB/s**：

| AI 搜索轮次 | 关键架构与参数演化 | Qwen W3 有效带宽 | Llama W3 有效带宽 |
| --- | --- | ---: | ---: |
| **Round 1** | SIMT head-parallel vs grouped，初步 tile 探索 | 751 GB/s | 396 GB/s |
| **Round 2** | 切换 16-row Tensor Core MMA，扫描 `BLOCK_N` | 2,340 GB/s | 2,239 GB/s |
| **Round 3** | 固定 `N=64`，扫描 split 数、warp 与流水级数 | 2,399 GB/s | 2,173 GB/s |
| **Round 4** | 联合优化 split/pipeline/eviction，多形状几何均值选优 | **2,429 GB/s (72.5%)** | **2,329 GB/s (69.5%)** |

![图 3 AI 辅助搜索与 FA2 split sweep](figures/fig3_ai_tuner_trajectory.png)

### 3.3 双卡 H800 TP=2 与 Z3 变异验证

在跨 NUMA 双 H800（GPU 0 + GPU 4，`SYS` 链路）上，启用 FastIPC、NUMA 绑核与双 Triton 算子（标准 NCCL 通信）：
- **Qwen W2**：`15,985 → 17,734 tok/s`（**+10.9%**）；
- **Qwen W3**：`8,115 → 9,864 tok/s`（**+21.6%**，略高于单卡 `S6`）。

![图 4 双卡吞吐量与 Z3 结果](figures/fig4_tp2_and_z3_overview.png)

Z3 套件在 4 ms 内全部捕获 5 组刻意注入的变异 Bug 并给出极小反例（如 Decode 槽位少写 `-1` 时给出 $B=N=L=1, b=0$ 越界；floor-split 丢尾给出 $C=1, S=2$ 漏掉位置 0；packed V 步长误用 $H_q$ 给出偏移 6→8 越界）。

---

## 四、与相关工作的对比效果

### 4.1 与 `vLLM 0.30.0` 同机离线吞吐对照

在相同硬件、模型、固定 token ID 与 Greedy 离线批处理口径下，与同机 `vLLM 0.30.0` 的中位输出吞吐（output tokens/s）对照如下：

| 场景与负载 | 优化前 `nano S0` | 优化后 `nano S6` | `vLLM 0.30.0` |
| --- | ---: | ---: | ---: |
| **1× H800 · Qwen W1**（共享前缀） | 15,064 | 20,703 | 18,338 |
| **1× H800 · Qwen W2**（混合变长） | 19,571 | 23,650 | 22,109 |
| **1× H800 · Qwen W3**（长上下文） | 8,228 | 9,793 | 9,067 |
| **1× H800 · Llama-3.1-8B W2** | 5,031 | 5,418 | 5,310 |
| **1× H800 · Llama-3.1-8B W3** | 2,346 | 2,594 | 2,539 |
| **2× H800 TP=2 · Qwen W3**（`SYS`） | 8,115 | 9,864 | 9,941 |
| **2× H800 TP=2 · Qwen W2**（`SYS`） | 15,985 | 17,734 | 20,572 |

**结果分析**：在单卡离线固定批处理场景下，三层优化基本抹平了 `nano-vLLM` 原本 9.4%～21.5% 的性能差距，5 项负载吞吐达到与 `vLLM 0.30.0` 相当乃至略高的表现（得益于轻量级离线调度开销更低，叠加面向当前负载调优的融合与解码算子）；在跨 NUMA 双卡场景下，W3 吞吐已接近 `vLLM 0.30.0`，W2 仍存在差距，主要源于 `vLLM` 在双卡路径中使用了 TRT-LLM 通信后端，而本项目在 `SYS` 链路上采用标准 NCCL。

### 4.2 与 `FlashAttention-2 (2.8.3)` 算子级对比

在 6 个代表性 decode 形状（`W2-mid`、`W2-tail`、`W3` × 两模型）上，调优后的 Triton Split-KV 内核较 FA2 默认与固定分块配置均取得了更低的微基准中位延迟（µs）：

| Decode 算子 | Qwen W2-mid | Qwen W2-tail | Qwen W3 | Qwen 几何均值 | Llama W2-mid | Llama W2-tail | Llama W3 | Llama 几何均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FA2 · `auto` | 150.43 | 25.70 | 144.90 | 82.43 | 150.56 | 25.86 | 142.40 | 82.15 |
| FA2 · 4 / 8 / 16 / 32 最优 | 158.40 | 24.48 | 160.26 | — | 163.54 | 24.70 | 156.21 | — |
| **本项目 Triton (`auto`)** | **128.19** | **22.02** | **124.32** | **70.53 (-14.4%)** | **140.45** | **22.91** | **129.66** | **74.73 (-9.0%)** |

---

## 五、环境配置与一键复现

### 5.1 前置环境与 AI / Z3 配置
- **CPU 复现**：Git、Python 3.10+（NumPy、Matplotlib）、**Z3 4.15.4**（Python `z3-solver` 与独立 `z3` CLI，详见 [environment_manifest.json](../artifacts/environment_manifest.json)）。
- **GPU 复现**：NVIDIA H800（CUDA 12.8+）、`nano-vLLM` 虚拟环境（PyTorch 2.8.0+cu128、Triton 3.4.0、FlashAttention 2.8.3）、本地 BF16 权重（Qwen3-0.6B、Meta-Llama-3.1-8B）；`full` 模式另需 `vLLM 0.30.0` 环境、Nsight Systems 与用户态 `perf`。
- **AI 辅助模块**：默认 `--mode replay` 直接重放归档的 4 轮候选日志（[candidates_log.json](../ai_tuner/candidates_log.json)），无需外部 API 密钥；如需在线探索，配置 `OPENAI_API_KEY`（可选 `OPENAI_BASE_URL`）并以 `--mode live --model <MODEL>` 运行 [run_ai_search.py](../ai_tuner/run_ai_search.py)。

### 5.2 一键自动化复现命令

在 `sysopt-project/` 目录下执行（日志自动写入 `results/reproductions/`）：

```bash
# 1. 纯 CPU 一键复现：校验指纹与引擎补丁 + Z3 56项/CLI 63条重放 + 重建汇总表与4张图表
./scripts/run_all.sh --mode cpu-only

# 2. 单卡快速一键复现：含 cpu-only 全部步骤 + AI 搜索重放 + Triton 单测 + 双模型切片校验
./scripts/run_all.sh --mode quick --gpu 0

# 3. 完整端到端一键复现：重新生成负载 + 全量消融/vLLM对照 + nsys/perf采样 + 制图
./scripts/run_all.sh --mode full --gpu 0 --tp2-gpus 0,4
```

### 5.3 交付材料总索引

| 课程要求项 | 对应交付路径 |
| --- | --- |
| **项目入口与研究报告** | [项目 README](../README.md) · [本报告](FINAL_RESEARCH_REPORT.md) · [汇总实验表](../artifacts/summary_tables.md) |
| **源代码与引擎补丁** | [源码树](../../nanovllm/) · [完整 Git 补丁](../artifacts/nanovllm-sysopt-2026fall.patch) · [基线对象包](../artifacts/nanovllm-engine.bundle) |
| **环境与配置清单** | [硬件/软件/模型 SHA-256 清单](../artifacts/environment_manifest.json) · [GPU 拓扑](../results/manifest/nvidia_topology.txt) |
| **原始 / 中间 / 结果数据** | [基线汇总](../results/baseline_summary.csv) · [端到端消融](../results/phase2b/end_to_end_summary.csv) · [阶段详情（Phase 1–3）](phase1_baseline_diagnosis.md) · [全部原始数据](../results/) |
| **一键复现与制图脚本** | [总控脚本](../scripts/run_all.sh) · [压测脚本](../benchmarks/) · [采样脚本](../profiling/) · [制图脚本](../scripts/generate_figures.py) |
| **AI 辅助与 Z3 形式化验证** | [AI 调优器](../ai_tuner/) · [搜索轨迹 CSV](../results/phase2b/ai_search_trajectory.csv) · [Z3 验证套件](../verification/) · [Z3 汇总与 SMT-LIB2](../results/phase3_z3/z3_verification_summary.json) |
