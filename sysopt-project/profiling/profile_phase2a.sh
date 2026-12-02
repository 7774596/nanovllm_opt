#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source benchmarks/env.sh
gpu="${1:-0}"
status=0
for name in W2_mixed_varlen W3_long_decode; do
    base="results/phase2a/profiling/S4_greedy_parity"
    out="$base/$name"
    mkdir -p "$out"
    if ! "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata "$out/gpu.json" -- \
        nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true --output "$out/trace" \
        "$PHASE1_NANO_PYTHON" benchmarks/run_phase2a_ablation.py --stage S4_greedy_parity --nsys \
        --workload "workloads/$name.json" --output "$base" --runs 1 > "$out/nsys.log" 2>&1; then
        status=1
        continue
    fi
    nsys export --type=sqlite --force-overwrite=true --output "$out/trace.sqlite" \
        "$out/trace.nsys-rep" >> "$out/nsys.log" 2>&1
    nsys stats --format csv --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
        --force-overwrite true --output "$out/nsys" "$out/trace.sqlite" >> "$out/nsys.log" 2>&1
    "$PHASE1_NANO_PYTHON" profiling/parse_nsys.py "$out" >> "$out/nsys.log" 2>&1
done
exit "$status"
