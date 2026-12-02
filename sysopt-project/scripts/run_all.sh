#!/usr/bin/env bash
# Run from any directory. Keep original measurements and working trees intact.
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/run_all.sh --mode cpu-only
  scripts/run_all.sh --mode quick --gpu <idx>
  scripts/run_all.sh --mode full --gpu <idx> [--tp2-gpus <i,j>]

cpu-only   Verify archived evidence, check the engine patch against the bundled
           baseline, run the Z3 suite and independent CLI replays, render figures
           and tables. No CUDA or model checkpoints needed.
quick      Add guarded H800 tuner replay, Triton kernel tests, and greedy-slice
           parity on Qwen3 and Llama 3.1. Busy eligible cards leave CPU evidence.
full       Regenerate workloads and all single-card matrices, vLLM comparisons,
           perf/cProfile and Nsight profiles, plus the quick tests. Optionally
           repeat TP=2 with NCCL. Use 0,4 for the archived SYS-linked pair.
           Fresh result tables, figures, and environment go in the run directory.

Dependencies: git, Python with matplotlib and numpy, Python with z3-solver,
matching z3 CLI. GPU modes need the two BF16 checkpoints and the nano-vLLM
Python environment. Full mode also needs the vLLM environment, nsys, and perf.
Overrides: SYSOPT_CPU_PYTHON, Z3_PYTHON, Z3_CLI, PHASE1_NANO_PYTHON,
PHASE1_VLLM_PYTHON, SYSOPT_QWEN_MODEL, SYSOPT_LLAMA_MODEL, CUDA_HOME.
Each invocation writes timestamped logs and fresh data to results/reproductions/.
EOF
}

die() { printf 'Error: %s\n' "$*" >&2; exit 2; }

mode=
gpu=
tp2=
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --mode) mode="${2:?missing mode}"; shift 2 ;;
        --gpu) gpu="${2:?missing GPU index}"; shift 2 ;;
        --tp2-gpus) tp2="${2:?missing GPU pair}"; shift 2 ;;
        *) die "Unknown argument $1. See --help." ;;
    esac
done
case "$mode" in
    cpu-only) [[ -z "$gpu$tp2" ]] || die "cpu-only takes no GPU flags" ;;
    quick)
        [[ "$gpu" =~ ^(0|[1-9][0-9]*)$ && -z "$tp2" ]] || die "quick requires one --gpu index"
        ;;
    full)
        [[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || die "full requires one --gpu index"
        if [[ -n "$tp2" ]]; then
            [[ "$tp2" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ && "${tp2%,*}" != "${tp2#*,}" ]] ||
                die "--tp2-gpus requires two distinct physical indices"
        fi
        ;;
    *) die "Choose --mode cpu-only, quick or full. See --help." ;;
esac

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$root"
mkdir -p results/reproductions .cache/matplotlib
run="$(mktemp -d "$root/results/reproductions/$(date -u +%Y%m%dT%H%M%SZ)-$mode.XXXXXX")"
exec > >(tee "$run/run.log") 2>&1
log() { printf '[%(%Y-%m-%dT%H:%M:%S%z)T] %s\n' -1 "$*"; }
trap 'log "FAILED at line $LINENO (exit $?)"' ERR
log "Starting $mode in $run"
export GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export MPLCONFIGDIR="$root/.cache/matplotlib"
# The launcher assigns UUIDs to its subprocesses after each live preflight.
export CUDA_VISIBLE_DEVICES=""
cpu_python="${SYSOPT_CPU_PYTHON:-python3}"
z3_python="${Z3_PYTHON:-$cpu_python}"
z3_cli="${Z3_CLI:-z3}"
export Z3_CLI="$z3_cli"
command -v "$cpu_python" "$z3_python" "$z3_cli" git >/dev/null
"$cpu_python" -c 'import matplotlib, numpy'
"$z3_python" -c 'import z3'
base="$(git bundle list-heads artifacts/nanovllm-engine.bundle refs/heads/main | cut -d' ' -f1)"
opt="$(git bundle list-heads artifacts/nanovllm-engine.bundle refs/heads/opt/sysopt-2026fall | cut -d' ' -f1)"
"$cpu_python" scripts/environment_manifest.py
archived_version="$("$cpu_python" -c 'import json; print(json.load(open("artifacts/environment_manifest.json"))["z3"]["version"])')"
[[ "$("$z3_python" -c 'import z3; print(z3.get_version_string())')" == "$archived_version" ]] ||
    die "Z3 Python must match archived version $archived_version"
engine="$run/engine"
# The original source is shallow at the pinned baseline.
git init -q --initial-branch=unpacked "$engine"
printf "%s\n" "$base" > "$engine/.git/shallow"
git -C "$engine" fetch -q "$root/artifacts/nanovllm-engine.bundle" \
    refs/heads/main:refs/heads/main \
    refs/heads/opt/sysopt-2026fall:refs/remotes/bundle/opt/sysopt-2026fall
git -C "$engine" switch -q main
git -C "$engine" fsck --full
git -C "$engine" bundle verify "$root/artifacts/nanovllm-engine.bundle"
# Both the index and working tree are private to this run.
git -C "$engine" apply --check --index "$root/artifacts/nanovllm-sysopt-2026fall.patch"
git -C "$engine" apply --index "$root/artifacts/nanovllm-sysopt-2026fall.patch"
[[ "$(git -C "$engine" write-tree)" == "$(git -C "$engine" rev-parse "$opt^{tree}")" ]] ||
    die "The patch tree differs from $opt"
git -C "$engine" reset -q --hard "$base"
log "git apply --check succeeded on $base and the patched tree matches $opt"

formal="$run/results/phase3_z3"
mkdir -p "$formal"
"$z3_python" verification/run_all_z3.py --output "$formal/z3_verification_summary.json"
"$cpu_python" scripts/replay_z3.py "$formal/z3_verification_summary.json" --output "$formal/cli_replay.json"
"$cpu_python" scripts/generate_tables.py --output "$run/archived/summary_tables.md"
"$cpu_python" scripts/generate_figures.py --output "$run/archived/figures"
log "CPU verification completed"
if [[ "$mode" == cpu-only ]]; then exit 0; fi

export SYSOPT_ENGINE_REPO="$engine" SYSOPT_GPU_LOCK="$root/.tmp/gpu.lock"
export SYSOPT_SINGLE_GPU="$gpu" SYSOPT_TP2_GPUS="$tp2"
export SYSOPT_LLAMA_MODEL="${SYSOPT_LLAMA_MODEL:-/data/sza/model/Meta-Llama-3.1-8B}"
export PYTHONPATH="$engine${PYTHONPATH:+:$PYTHONPATH}"
source "$root/benchmarks/env.sh"
command -v "$PHASE1_NANO_PYTHON" nvidia-smi timeout >/dev/null
[[ -f "$SYSOPT_QWEN_MODEL/config.json" && -f "$SYSOPT_LLAMA_MODEL/config.json" ]] ||
    die "Both local BF16 checkpoints are required, see artifacts/environment_manifest.json"

guard() {
    local cards="$1" record="$2"
    shift 2
    "$PHASE1_NANO_PYTHON" benchmarks/gpu_run.py --gpus "$cards" --metadata "$record" -- "$@"
}

preflight="$run/preflight.json"
if ! guard "$gpu" "$preflight" true; then
    if [[ "$mode" == quick && -s "$preflight" ]] && "$cpu_python" -c '
import json, sys
snapshot = json.load(open(sys.argv[1]))["before"]
busy = {app["gpu_uuid"] for app in snapshot["compute_apps"]}
cards = [g for g in snapshot["gpus"] if "H800" in g["name"]]
for card in cards:
    print("GPU {}: {} MiB, active compute={}".format(card["index"], card["memory_used_mib"],
                                                       card["uuid"] in busy))
sys.exit(0 if cards and all(int(g["memory_used_mib"]) >= 1000 or g["uuid"] in busy for g in cards) else 1)
' "$preflight"; then
        log "All detected H800s are occupied. Completed cpu-only verification."
        exit 0
    fi
    die "GPU $gpu did not pass preflight. See $preflight"
fi
if [[ -n "$tp2" ]]; then guard "$tp2" "$run/preflight_tp2.json" true; fi

quick_tests() {
    local out="$1"
    guard "$gpu" "$out/kernels_gpu.json" timeout -k 15s 900s "$PHASE1_NANO_PYTHON" tests/test_phase2b_triton.py
    for model in qwen llama; do
        guard "$gpu" "$out/${model}_gpu.json" timeout -k 15s 900s "$PHASE1_NANO_PYTHON" \
            tests/test_phase2b_triton.py --model "$model" --output "$out/$model.json"
    done
}

if [[ "$mode" == quick ]]; then
    git -C "$engine" switch -q -c opt/sysopt-2026fall "$opt"
    log "Replaying the archived AI tuner and running kernel/greedy-slice tests on H800 $gpu"
    guard "$gpu" "$run/tuner_gpu.json" timeout -k 15s 1800s "$PHASE1_NANO_PYTHON" \
        ai_tuner/run_ai_search.py --mode replay --proposal-dir "$root/results/phase2b" --output "$run/tuner"
    quick_tests "$run/tests"
    log "Quick verification completed"
    exit 0
fi

command -v "$PHASE1_VLLM_PYTHON" nsys perf >/dev/null
perf stat -e cycles:u -- true
"$PHASE1_VLLM_PYTHON" -c 'import importlib.metadata as m; assert m.version("vllm").split("+")[0] == "0.30.0"'
"$cpu_python" scripts/environment_manifest.py --check-models
# Existing runners resolve workload and output paths from their local project copy.
cp -r benchmarks profiling tests ai_tuner workloads "$run/"
mkdir -p "$run/results/manifest"
cp results/manifest/environment.json "$run/results/manifest/"
cd -- "$run"
source benchmarks/env.sh
log "Regenerating Qwen3 and Llama workloads"
"$PHASE1_NANO_PYTHON" workloads/generate_workloads.py --model "$SYSOPT_QWEN_MODEL"
"$PHASE1_NANO_PYTHON" workloads/generate_llama_workloads.py
"$cpu_python" -c '
import hashlib, json, pathlib, sys
evidence = json.load(open(sys.argv[1]))["evidence_sha256"]
for name, expected in evidence.items():
    if name.startswith("workloads/"):
        assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == expected, name
' "$root/artifacts/environment_manifest.json"

log "Running Phase 1 baseline matrix and nsys/perf/cProfile"
bash benchmarks/run_matrix.sh all
bash profiling/profile_baseline.sh all
if [[ -z "$tp2" ]]; then
    log "TP=2 matrix and TP=2 profiling omitted by selection"
fi
"$PHASE1_NANO_PYTHON" benchmarks/summarize_results.py
"$cpu_python" -c 'import json; assert not json.load(open("results/matrix_status.json"))["missing_configurations"]'

phase2a="$("$cpu_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"]["phase2a_commit"])' "$root/artifacts/environment_manifest.json")"
git -C "$engine" switch -q -c opt/sysopt-2026fall "$phase2a"
log "Running Phase 2A ablations on the Phase 2A commit"
for stage in S0_baseline S1_algo_sched S2_staging_graph S3_async_numa S4_greedy_parity; do
    out="results/phase2a/qwen/$stage"
    guard "$gpu" "$out/gpu.json" "$PHASE1_NANO_PYTHON" benchmarks/run_phase2a_ablation.py \
        --stage "$stage" --workload workloads/W1_shared_prefix.json \
        --also-workload workloads/W2_mixed_varlen.json --also-workload workloads/W3_long_decode.json --output "$out"
done
for stage in S0_baseline S4_greedy_parity; do
    out="results/phase2a/llama/$stage"
    guard "$gpu" "$out/gpu.json" "$PHASE1_NANO_PYTHON" benchmarks/run_phase2a_ablation.py \
        --stage "$stage" --model "$SYSOPT_LLAMA_MODEL" --workload workloads/llama/W2_llama8b.json \
        --also-workload workloads/llama/W3_llama8b.json --output "$out"
done
for workload in W2_llama8b W3_llama8b; do
    out="results/phase2a/llama/vllm/$workload"
    guard "$gpu" "$out/gpu.json" "$PHASE1_VLLM_PYTHON" benchmarks/run_vllm_baseline.py \
        --model "$SYSOPT_LLAMA_MODEL" --workload "workloads/llama/$workload.json" --output "$out"
done
bash profiling/profile_phase2a.sh "$gpu"
if [[ "$tp2" == 0,4 || "$tp2" == 4,0 ]]; then
    log "Repeating the archived GPU 0 remote and GPU 4 local NUMA placements"
    for placement in gpu0/remote_node1 gpu4/local_node1; do
        out="results/phase2a/numa/$placement"
        card=0
        if [[ "$placement" == gpu4/* ]]; then card=4; fi
        guard "$card" "$out/gpu.json" "$PHASE1_NANO_PYTHON" benchmarks/run_phase2a_ablation.py \
            --stage S3_async_numa --numa-node 1 --workload workloads/W2_mixed_varlen.json \
            --also-workload workloads/W3_long_decode.json --output "$out"
    done
fi
"$PHASE1_NANO_PYTHON" benchmarks/summarize_phase2a.py

git -C "$engine" reset -q --hard "$opt"
log "Running Phase 2B matrix, Nsight profiles and vLLM comparison"
for stage in baseline e2e vllm profile; do
    bash benchmarks/run_phase2b_matrix.sh "$stage" "$gpu"
done
if [[ -n "$tp2" ]]; then bash benchmarks/run_phase2b_matrix.sh tp2-nccl "$tp2"; fi
"$PHASE1_NANO_PYTHON" benchmarks/summarize_phase2b.py

log "Replaying four AI search rounds and full candidate matrix"
for number in 1 2 3; do
    guard "$gpu" "results/phase2b/round_${number}_gpu.json" timeout -k 15s 1800s "$PHASE1_NANO_PYTHON" \
        ai_tuner/run_ai_search.py --mode replay --round "$number" --output results/tuner_rounds \
        > "results/phase2b/round_$number.log" 2>&1
done
guard "$gpu" results/phase2b/replay_gpu.json timeout -k 15s 1800s "$PHASE1_NANO_PYTHON" \
    ai_tuner/run_ai_search.py --mode replay --output results/phase2b > results/phase2b/replay.log 2>&1
quick_tests "$run/results/phase2b/tests"

"$PHASE1_NANO_PYTHON" benchmarks/collect_manifest.py --packages > results/manifest/nano_packages.json
"$PHASE1_VLLM_PYTHON" benchmarks/collect_manifest.py --packages > results/manifest/vllm_packages.json
lscpu -J > results/manifest/lscpu.json
nvidia-smi -q > results/manifest/nvidia_gpu_details.txt
nvidia-smi topo -m > results/manifest/nvidia_topology.txt
{
    uname -sr
    nsys --version
    perf --version
    if command -v nvcc >/dev/null; then nvcc --version; fi
    "$z3_cli" --version
    git -C "$engine" rev-parse "$base" "$phase2a" "$opt"
} > results/manifest/tool_versions.txt
"$cpu_python" "$root/scripts/run_environment.py" "$root/artifacts/environment_manifest.json" \
    "$run" "$base" "$phase2a" "$opt"
"$cpu_python" "$root/scripts/generate_tables.py" --results "$run/results" --output "$run/summary_tables.md"
"$cpu_python" "$root/scripts/generate_figures.py" --results "$run/results" --output "$run/figures"
log "Full reproduction completed"
