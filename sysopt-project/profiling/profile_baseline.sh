#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source benchmarks/env.sh
export LC_ALL=C
profiler="${1:-all}"
case "$profiler" in
    all|nsys|host) ;;
    *) printf 'Usage: %s [all|nsys|host]\n' "$0" >&2; exit 2 ;;
esac
status=0
single_gpu="${SYSOPT_SINGLE_GPU:-0}"
tp2_gpus="${SYSOPT_TP2_GPUS-0,4}"

run_nsys() {
    local name="$1" gpus="$2" tp="$3"
    local out="results/profiling/nsys/tp${tp}/$name"
    mkdir -p "$out"
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpus" --metadata "$out/gpu.json" -- \
        nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
        --output "$out/trace" "$PHASE1_NANO_PYTHON" benchmarks/run_nanovllm_baseline.py \
        --nsys --workload "workloads/$name.json" --output "$out" --tp "$tp" --runs 1 \
        > "$out/nsys.log" 2>&1 || return
    nsys export --type=sqlite --force-overwrite=true --output "$out/trace.sqlite" \
        "$out/trace.nsys-rep" >> "$out/nsys.log" 2>&1 || return
    nsys stats --format csv --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
        --force-overwrite true --output "$out/nsys" "$out/trace.sqlite" \
        >> "$out/nsys.log" 2>&1 || return
    "$PHASE1_NANO_PYTHON" profiling/parse_nsys.py "$out" >> "$out/nsys.log" 2>&1
}

run_host() (
    local name="$1" gpus="$2" tp="$3"
    local out="results/profiling/host/tp${tp}/$name"
    mkdir -p "$out/perf" "$out/cprofile"
    local -a benchmark=( "$PHASE1_NANO_PYTHON" benchmarks/run_nanovllm_baseline.py
        --workload "workloads/$name.json" --tp "$tp" --runs 1 )
    local control
    control="$(mktemp -d "$TMPDIR/perf.XXXXXX")/control"
    mkfifo "$control" "$control.ack"
    trap 'rm -f -- "$control" "$control.ack"; rmdir -- "${control%/*}"' EXIT
    local rc=0
    PHASE1_PERF_CONTROL="$control" "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py \
        --gpus "$gpus" --metadata "$out/perf/gpu.json" -- perf stat --delay=-1 \
        --control "fifo:$control,$control.ack" -x , -o "$out/perf/perf_stat.csv" \
        -e cycles:u,instructions:u,branches:u,branch-misses:u,cache-references:u,cache-misses:u \
        -- "${benchmark[@]}" --output "$out/perf" > "$out/perf/run.log" 2>&1 || rc=1
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$gpus" --metadata "$out/cprofile/gpu.json" -- \
        "${benchmark[@]}" --output "$out/cprofile" --cprofile "$out/cprofile" \
        > "$out/cprofile/run.log" 2>&1 || rc=1
    if compgen -G "$out/cprofile/*.prof" >/dev/null; then
        "$PHASE1_NANO_PYTHON" profiling/parse_host.py "$out" || rc=1
    fi
    return "$rc"
)

if [[ "$profiler" != host ]]; then
    run_nsys W2_mixed_varlen "$single_gpu" 1 || status=1
    run_nsys W3_long_decode "$single_gpu" 1 || status=1
    if [[ -n "$tp2_gpus" ]]; then run_nsys W3_long_decode "$tp2_gpus" 2 || status=1; fi
fi
if [[ "$profiler" != nsys ]]; then
    run_host W1_shared_prefix "$single_gpu" 1 || status=1
    run_host W2_mixed_varlen "$single_gpu" 1 || status=1
    if [[ -n "$tp2_gpus" ]]; then run_host W3_long_decode "$tp2_gpus" 2 || status=1; fi
fi
exit "$status"
