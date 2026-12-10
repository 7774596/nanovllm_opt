# 基于 nano-vLLM 的大模型推理跨层性能优化

本仓库基于上游 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)（`bb823b3`），保留 `main` 为未修改基线分支，默认分支 `opt/sysopt-2026fall` 包含跨层优化代码、实验报告、原始数据、AI 辅助调优与 Z3 形式化验证材料。

## 核心文件索引

| 类别 | 文件 / 目录 |
| --- | --- |
| **实验报告** | [FINAL_RESEARCH_REPORT.md](sysopt-project/docs/FINAL_RESEARCH_REPORT.md) |
| **阶段记录** | [Phase 1 基线诊断](sysopt-project/docs/phase1_baseline_diagnosis.md) · [Phase 2A 调度与运行时](sysopt-project/docs/phase2a_results.md) · [Phase 2B 算子与 AI 调优](sysopt-project/docs/phase2b_results.md) · [Phase 3 Z3 验证](sysopt-project/docs/phase3_formal_verification.md) |
| **图表与汇总表** | [docs/figures/](sysopt-project/docs/figures/) · [summary_tables.md](sysopt-project/artifacts/summary_tables.md) |
| **源码与补丁** | [nanovllm/](nanovllm/) · [nanovllm-sysopt-2026fall.patch](sysopt-project/artifacts/nanovllm-sysopt-2026fall.patch) |
| **环境与一键复现** | [sysopt-project/README.md](sysopt-project/README.md) · [run_all.sh](sysopt-project/scripts/run_all.sh) · [environment_manifest.json](sysopt-project/artifacts/environment_manifest.json) |
| **AI 调优与形式化验证** | [ai_tuner/](sysopt-project/ai_tuner/) · [verification/](sysopt-project/verification/) |

## 目录结构

```text
.
├── nanovllm/               # 引擎源码
└── sysopt-project/         # 实验与报告材料
    ├── docs/               # 报告与图表
    ├── scripts/            # 复现与制图脚本
    ├── benchmarks/         # 基准压测
    ├── profiling/          # 性能采样
    ├── workloads/          # 测试负载
    ├── ai_tuner/           # AI 辅助调优
    ├── verification/       # Z3 形式化验证
    ├── tests/              # 正确性测试
    ├── artifacts/          # 补丁与环境清单
    └── results/            # 实验原始与汇总数据
```

## 快速复现

```bash
./sysopt-project/scripts/run_all.sh --mode cpu-only
./sysopt-project/scripts/run_all.sh --mode quick --gpu 0
./sysopt-project/scripts/run_all.sh --mode full --gpu 0 --tp2-gpus 0,4
```

详细依赖与路径配置见 [sysopt-project/README.md](sysopt-project/README.md)。
