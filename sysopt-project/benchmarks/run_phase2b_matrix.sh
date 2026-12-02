#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source benchmarks/env.sh

mode="${1:?Specify e2e, baseline, vllm, profile, tp2, or tp2-nccl}"
gpu="${2:-0}"
output="results/phase2b"
llama="${SYSOPT_LLAMA_MODEL:-/data/sza/model/Meta-Llama-3.1-8B}"
qwen_workloads=(workloads/W{1_shared_prefix,2_mixed_varlen,3_long_decode}.json)
llama_workloads=(workloads/llama/W{2,3}_llama8b.json)
nano=("$PHASE1_NANO_PYTHON" benchmarks/run_phase2b_ablation.py)

guard() {
    local out="$1"
    shift
    mkdir -p "$out"
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpu" --metadata "$out/gpu.json" -- \
        "$@" > "$out/launch.log" 2>&1
}

matrix() {
    local model="$1" stage="$2" tp="$3"
    shift 3
    local paths=("$@")
    local out="$output/$model/$stage"
    local model_path="$NANOVLLM_MODEL"
    local time_limit=()
    if [[ "$model" == llama ]]; then
        model_path="$llama"
    fi
    if [[ "$tp" == 2 ]]; then
        time_limit=(timeout -k 10s 175s)
    fi
    local args=()
    for ((i = 1; i < ${#paths[@]}; i++)); do
        args+=(--also-workload "${paths[i]}")
    done
    guard "$out" "${time_limit[@]}" "${nano[@]}" --model "$model_path" --stage "$stage" --tp "$tp" \
        --workload "${paths[0]}" --output "$out" "${args[@]}"
}

profile() {
    local model="$1" stage="$2" workload="$3" model_path="$4"
    local stem="${workload##*/}"
    local base="$output/profiling/$model/$stage"
    local out="$base/${stem%.json}"
    guard "$out" nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true --output "$out/trace" \
        "${nano[@]}" --model "$model_path" --stage "$stage" --nsys --workload "$workload" --output "$base" --runs 1
    nsys export --type=sqlite --force-overwrite=true --output "$out/trace.sqlite" \
        "$out/trace.nsys-rep" >> "$out/launch.log" 2>&1
    nsys stats --format csv --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
        --force-overwrite true --output "$out/nsys" "$out/trace.sqlite" >> "$out/launch.log" 2>&1
    "$PHASE1_NANO_PYTHON" benchmarks/summarize_phase2b_nsys.py "$out"
}

case "$mode" in
    baseline|e2e)
        if [[ "$mode" == baseline ]]; then
            stages=(S0_baseline S1_algo_sched S2_staging_graph S3_async_numa S4_greedy_parity)
        else
            stages=(S5_triton_fused_ops S6_full_opt S6_stochastic)
        fi
        for stage in "${stages[@]}"; do
            matrix qwen "$stage" 1 "${qwen_workloads[@]}"
            matrix llama "$stage" 1 "${llama_workloads[@]}"
        done
        ;;
    vllm)
        for workload in "${qwen_workloads[@]}" "${llama_workloads[@]}"; do
            stem="${workload##*/}"
            model=qwen
            model_path="$NANOVLLM_MODEL"
            if [[ "$workload" == workloads/llama/* ]]; then
                model=llama
                model_path="$llama"
            fi
            out="$output/$model/vllm/${stem%.json}"
            guard "$out" "$PHASE1_VLLM_PYTHON" benchmarks/run_vllm_baseline.py \
                --model "$model_path" --workload "$workload" --output "$out"
        done
        ;;
    profile)
        for stage in S4_greedy_parity S6_full_opt; do
            profile qwen "$stage" "${qwen_workloads[1]}" "$NANOVLLM_MODEL"
            profile qwen "$stage" "${qwen_workloads[2]}" "$NANOVLLM_MODEL"
            profile llama "$stage" "${llama_workloads[1]}" "$llama"
        done
        ;;
    tp2|tp2-nccl)
        if [[ "$mode" == tp2 && "$gpu" != 0,4 ]]; then
            printf '%s\n' 'TP=2 requires GPU indices 0,4.'
            exit 2
        fi
        final=S6_tp2
        if [[ "$mode" == tp2-nccl ]]; then final=S6_tp2_nccl; fi
        for stage in S0_baseline "$final"; do
            matrix qwen_tp2 "$stage" 2 "${qwen_workloads[1]}" "${qwen_workloads[2]}"
        done
        ;;
    *) exit 2 ;;
esac
