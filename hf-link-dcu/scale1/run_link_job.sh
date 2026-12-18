#!/usr/bin/env bash
# run_link_job.sh <tag> <script.py> [args...]: one LinK job (48 cores, 256 GB).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
tag=$1; shift
source /home/tione/notebook/home/zuodarui/miniforge3/bin/activate pyscf
export LINK_MEMTRACE=${LINK_MEMTRACE:-1} OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
res="results/$tag"; mkdir -p "$res"
export LINK_TMP="$PWD/$res"
exec > >(tee -a "$res/task.log") 2>&1
echo "start $(date -Is) host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cgroup=$(cat /sys/fs/cgroup/cpu.max) mem=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
python -u - <<'PY'
import hashlib, json
from pathlib import Path
exp = json.loads(Path("sha256.json").read_text())
bad = [n for n, d in exp.items() if hashlib.sha256(Path(n).read_bytes()).hexdigest() != d]
if bad: raise SystemExit(f"sha mismatch {bad}")
print("SOURCE_SHA256_OK", len(exp))
PY
script=$1; shift
cd "$res"
case "$script" in *.sh) bash "../../$script" "$@";; *) python -u "../../$script" "$@";; esac
echo "exit=$? done $(date -Is)"
