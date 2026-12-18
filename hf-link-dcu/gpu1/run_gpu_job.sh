#!/usr/bin/env bash
# run_gpu_job.sh <tag> <script> [args...]: one GPU job (1 GPU; CPU threads = GPU_JOB_THREADS, default 16).
# Image python3.12 (cupy) + gpu4pyscf 1.9.2 and PySCF 2.14 from CFS, as in the notebook tests.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
tag=$1; shift
NT=${GPU_JOB_THREADS:-16}
FQ=/home/tione/notebook/home/zuodarui/fieldquantum
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_PATH=/tmp/nvcache_$tag CUDA_CACHE_MAXSIZE=4294967296
export PYTHONPATH=$PWD:$FQ/pylibs/gpu4pyscf:$FQ/pylibs_pyscf214
res="results/$tag"; mkdir -p "$res"
exec > >(tee -a "$res/task.log") 2>&1
echo "start $(date -Is) host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cgroup=$(cat /sys/fs/cgroup/cpu.max) mem=$(cat /sys/fs/cgroup/memory.max 2>/dev/null) threads=$NT"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
/usr/bin/python3 -u - <<'PY'
import hashlib, json
from pathlib import Path
exp = json.loads(Path("sha256.json").read_text())
bad = [n for n, d in exp.items() if hashlib.sha256(Path(n).read_bytes()).hexdigest() != d]
if bad: raise SystemExit(f"sha mismatch {bad}")
print("SOURCE_SHA256_OK", len(exp))
PY
script=$1; shift
cd "$res"
case "$script" in *.sh) bash "../../$script" "$@";; *) /usr/bin/python3 -u "../../$script" "$@";; esac
echo "exit=$? done $(date -Is)"
