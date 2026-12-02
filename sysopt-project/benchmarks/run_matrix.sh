#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source benchmarks/env.sh
case "${1:-all}" in
    all) engines=(nano vllm) ;;
    nano|vllm) engines=("$1") ;;
    *) printf 'Usage: %s [all|nano|vllm]\n' "$0" >&2; exit 2 ;;
esac
status=0
for engine in "${engines[@]}"; do
    configs=(cudagraph tp2_cudagraph)
    python="$PHASE1_VLLM_PYTHON"
    runner=benchmarks/run_vllm_baseline.py
    if [[ "$engine" == nano ]]; then
        configs=(eager "${configs[@]}")
        python="$PHASE1_NANO_PYTHON"
        runner=benchmarks/run_nanovllm_baseline.py
    fi
    for config in "${configs[@]}"; do
        for workload in workloads/W*.json; do
            name="$(basename "$workload" .json)"
            opts=()
            gpus="${SYSOPT_SINGLE_GPU:-0}"
            tp=1
            if [[ "$config" == eager ]]; then opts+=(--eager); fi
            if [[ "$config" == tp2_cudagraph ]]; then
                if [[ "$name" == W1* || "${SYSOPT_TP2_GPUS-0,4}" == "" ]]; then continue; fi
                gpus="${SYSOPT_TP2_GPUS-0,4}"
                tp=2
            fi
            out="results/baseline/$engine/$config/$name"
            mkdir -p "$out"
            if "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpus" --metadata "$out/gpu.json" -- \
                "$python" "$runner" --workload "$workload" --output "$out" --tp "$tp" "${opts[@]}" \
                > "$out/run.log" 2>&1; then
                printf '%s %s %s completed\n' "$engine" "$config" "$name"
            else
                code=$?
                printf '%s %s %s failed (%s), see %s/run.log\n' "$engine" "$config" "$name" "$code" "$out" >&2
                status=1
            fi
        done
    done
done
exit "$status"
