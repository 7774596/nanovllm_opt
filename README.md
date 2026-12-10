# 基于 nano-vLLM 的大模型推理跨层性能优化

华东师范大学研究生课程《系统优化》（L8 第 49 页）课程项目。本仓库基于上游 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)（`bb823b3`），保留 `main` 为未修改基线分支，默认分支 `opt/sysopt-2026fall` 包含跨层优化引擎代码、实验报告、原始数据、AI 辅助调优与 Z3 形式化验证材料。

## 核心文件索引

| 类别 | 文件 / 目录 | 说明 |
| --- | --- | --- |
| **实验报告** | [FINAL_RESEARCH_REPORT.md](sysopt-project/docs/FINAL_RESEARCH_REPORT.md) | 完整课程研究报告（研究意义、方法、结果、相关工作对比与复现指南） |
| **阶段记录** | [Phase 1 基线诊断](sysopt-project/docs/phase1_baseline_diagnosis.md) · [Phase 2A 调度与运行时](sysopt-project/docs/phase2a_results.md) · [Phase 2B 算子与 AI 调优](sysopt-project/docs/phase2b_results.md) · [Phase 3 Z3 验证](sysopt-project/docs/phase3_formal_verification.md) | 各阶段详细实验记录与中间分析 |
| **图表与汇总表** | [docs/figures/](sysopt-project/docs/figures/) · [summary_tables.md](sysopt-project/artifacts/summary_tables.md) | 4 组论文级图表（PNG / PDF）与汇总实验数据表 |
| **源码与补丁** | [nanovllm/](nanovllm/) · [nanovllm-sysopt-2026fall.patch](sysopt-project/artifacts/nanovllm-sysopt-2026fall.patch) | 引擎完整源码与相对上游 `bb823b3` 的独立 Git 补丁 |
| **环境与一键复现** | [sysopt-project/README.md](sysopt-project/README.md) · [run_all.sh](sysopt-project/scripts/run_all.sh) · [environment_manifest.json](sysopt-project/artifacts/environment_manifest.json) | 复现步骤、环境与模型 SHA-256 清单、三模式自动化入口 |
| **AI 调优与形式化验证** | [ai_tuner/](sysopt-project/ai_tuner/) · [verification/](sysopt-project/verification/) | 4 轮可重放 Triton 内核搜索与 Z3 56 项形式化验证套件 |

## 目录结构

```text
.
├── nanovllm/                       # 优化后的 nano-vLLM 引擎源码（调度、运行时、Llama 3.1、Triton 算子）
├── bench.py / example.py           # 上游基础示例与基准入口
├── pyproject.toml / LICENSE        # 包配置与开源协议
└── sysopt-project/                 # 课程项目实验与交付材料
    ├── README.md                   # 复现前置条件与详细运行说明
    ├── docs/                       # 最终研究报告、各阶段实验记录与 figures/ 图表
    ├── scripts/                    # 一键复现总控脚本 (run_all.sh)、制表与制图脚本
    ├── benchmarks/                 # 端到端压测、消融与 GPU 守卫运行脚本
    ├── profiling/                  # Nsight Systems 与 perf/cProfile 采样及解析脚本
    ├── workloads/                  # 确定性离线生成负载定义与数据
    ├── ai_tuner/                   # 4 轮 AI 辅助 Triton 内核搜索与离线重放工具
    ├── verification/               # Z3 形式化验证套件（含变异反例与 CLI 重放）
    ├── tests/                      # 算子数值精度与双模型切片正确性测试
    ├── artifacts/                  # 引擎 Git 补丁、基线对象包、环境清单与汇总表
    └── results/                    # 原始/中间/结果数据（CSV、JSON、日志与 SMT-LIB2）
```

## 快速复现

```bash
./sysopt-project/scripts/run_all.sh --mode cpu-only
./sysopt-project/scripts/run_all.sh --mode quick --gpu 0
./sysopt-project/scripts/run_all.sh --mode full --gpu 0 --tp2-gpus 0,4
```

详细依赖与路径配置见 [sysopt-project/README.md](sysopt-project/README.md)。
