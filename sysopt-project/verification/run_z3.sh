#!/usr/bin/env bash
set -euo pipefail
export Z3_PYTHON=/home/sza/anaconda3/bin/python
export CUDA_VISIBLE_DEVICES=""
exec "$Z3_PYTHON" -B "$(dirname -- "$0")/run_all_z3.py" "$@"
