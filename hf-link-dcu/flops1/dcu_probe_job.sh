#!/usr/bin/env bash
set -euo pipefail
BASE=/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126
OUT="$BASE/flops1/dcu_probe_out"
mkdir -p "$OUT"
export PROBE_OUT="$OUT"
source "$BASE/ab1/dcu_envs/dtk26.10-py312-cupy14/current/bin/activate"

{
  echo "=== START $(date) ==="
  lscpu || true
  echo "=== GPU PROBE ==="
  python3 "$BASE/flops1/probe_hw_dcu.py" gpu
  echo "=== CPU PROBE ==="
  OPENBLAS_NUM_THREADS=1 PROBE_N=4096 python3 "$BASE/flops1/probe_hw_dcu.py" cpu
  OPENBLAS_NUM_THREADS=8 PROBE_N=8192 python3 "$BASE/flops1/probe_hw_dcu.py" cpu
  OPENBLAS_NUM_THREADS=48 PROBE_N=8192 python3 "$BASE/flops1/probe_hw_dcu.py" cpu
  echo "=== DONE $(date) ==="
} 2>&1 | tee "$OUT/probe.log"
