# Cross-Layer Optimization of nano-vLLM

Graduate Systems Optimization course project at East China Normal University, based on Lecture 8, page 49.

On five offline generation workloads on a single NVIDIA H800, the optimized nano-vLLM delivers **2.0% to 12.9% higher output throughput** than vLLM 0.30.0. With NCCL on two H800s across NUMA nodes, it improves on the nano-vLLM baseline by **10.9% to 21.6%**. The study uses host timelines and a decode roofline model to motivate scheduling, runtime, and GPU kernel changes and establish their correctness boundaries. [Full research report (Chinese)](docs/FINAL_RESEARCH_REPORT.md) · [Summary tables](artifacts/summary_tables.md)

## Reproduce the experiments

Run from this directory.

```bash
./scripts/run_all.sh --mode cpu-only
./scripts/run_all.sh --mode quick --gpu 0
./scripts/run_all.sh --mode full --gpu 0 --tp2-gpus 0,4
```

| Mode | What it runs |
| --- | --- |
| `cpu-only` | Checks archived evidence and the engine patch, runs the Z3 suite and independent CLI replays, and regenerates the tables and figures. Requires Git, Python, NumPy, Matplotlib, and both the Z3 Python bindings and CLI at version 4.15.4. |
| `quick` | Also replays the archived AI tuning search on one H800, tests the Triton kernels, and checks greedy decoding on slices of both models. Requires the nano-vLLM Python environment and local BF16 checkpoints. |
| `full` | Also regenerates workloads, reruns the ablations and the vLLM comparison, collects Nsight and perf/cProfile data, and creates a new environment record and figures. Omit `--tp2-gpus` to run only the single-GPU matrix. |

For the GPU modes, set `PHASE1_NANO_PYTHON` to the Python executable in your nano-vLLM environment and `SYSOPT_QWEN_MODEL` and `SYSOPT_LLAMA_MODEL` to your local checkpoints. Full reproduction also requires `PHASE1_VLLM_PYTHON` for vLLM 0.30.0, Nsight Systems, and perf. The example uses the archived GPU indices. Substitute eligible H800 indices for your machine.

Run `./scripts/run_all.sh --help` for dependencies and path overrides. The [runner](scripts/run_all.sh) writes timestamped logs under `results/reproductions/`. It reconstructs the pinned engine revisions from the [Git bundle](artifacts/nanovllm-engine.bundle) in an isolated checkout and verifies that the engine patch reproduces the optimized tree.

## Research materials

| Stage | Report | Evidence |
| --- | --- | --- |
| Phase 1 | [Baseline and bottleneck diagnosis](docs/phase1_baseline_diagnosis.md) | [Baseline CSV](results/baseline_summary.csv) · [Decode roofline](results/decode_roofline.csv) · [Host and GPU profiles](results/profiling/) |
| Phase 2A | [Scheduling and runtime optimization](docs/phase2a_results.md) | [Ablation CSV](results/phase2a/summary.csv) · [Raw results](results/phase2a/) |
| Phase 2B | [Triton kernels, AI search, and end-to-end evaluation](docs/phase2b_results.md) | [End-to-end CSV](results/phase2b/end_to_end_summary.csv) · [Search trajectory](results/phase2b/ai_search_trajectory.csv) · [Selected configurations](results/phase2b/best_configs.json) |
| Phase 3 | [Z3 formal verification](docs/phase3_formal_verification.md) | [Solver summary and SMT-LIB2 queries](results/phase3_z3/z3_verification_summary.json) · [CLI replay](results/phase3_z3/cli_replay.json) |

- **Source and environment** · [Engine patch](artifacts/nanovllm-sysopt-2026fall.patch) · [Environment and model SHA-256 manifest](artifacts/environment_manifest.json) · [Benchmark scripts](benchmarks/) · [Workloads](workloads/)
- **Executable components** · [AI tuner](ai_tuner/) · [Z3 suite](verification/) · [GPU tests](tests/) · [Figure generator](scripts/generate_figures.py)
- **Figures** · [Single-GPU throughput](docs/figures/fig1_e2e_ablation_vs_vllm.png) · [GPU timeline](docs/figures/fig2_nsys_bottleneck_shift.png) · [AI search](docs/figures/fig3_ai_tuner_trajectory.png) · [Dual-GPU throughput and Z3](docs/figures/fig4_tp2_and_z3_overview.png) · [PNG and PDF files](docs/figures/)
