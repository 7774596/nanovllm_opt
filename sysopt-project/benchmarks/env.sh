#!/usr/bin/env bash
# Source from Bash. Defaults match the archived experiment host.
export PHASE1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PHASE1_NANO_PYTHON="${PHASE1_NANO_PYTHON:-/data/sza/nanovllm/.venv/bin/python}"
export PHASE1_VLLM_PYTHON="${PHASE1_VLLM_PYTHON:-/data/sza/conda_env/daser-vllm030-py310/bin/python}"
export NANOVLLM_MODEL="${SYSOPT_QWEN_MODEL:-${NANOVLLM_MODEL:-/data/sza/model/Qwen3-0.6B}}"
export SYSOPT_QWEN_MODEL="$NANOVLLM_MODEL"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export XDG_CACHE_HOME="$PHASE1_ROOT/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export FLASHINFER_WORKSPACE_BASE="$PHASE1_ROOT"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export TMPDIR="$PHASE1_ROOT/.tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
