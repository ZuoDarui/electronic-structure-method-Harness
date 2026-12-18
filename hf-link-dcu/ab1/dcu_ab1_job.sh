#!/usr/bin/env bash
# dcu_ab1_job.sh <tag> <carbons...>: same-node A/B test on Hygon DCU (48 cores, 256 GB, 1 HCC-BW1000).
#   A = CPU LinK (cpu/: run_large_link2.py <nc> 1e-12 0.2, 48 threads, no GPU)
#   B = hybrid   (hyb/: run_hybrid_link.py <nc> 1e-12 chefsi, CuPy 14.2.0 + GPU4PySCF HIP, 48 threads, 1 DCU)
set -uo pipefail
umask 022
cd "$(dirname "${BASH_SOURCE[0]}")"
AB=$PWD; tag=$1; shift
VENV="$AB/dcu_envs/dtk26.10-py312-cupy14/current"
res="$AB/results/$tag"; mkdir -p "$res"
exec > >(tee -a "$res/task.log") 2>&1

echo "start $(date -Is) host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cgroup=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null) mem=$(cat /sys/fs/cgroup/memory.max 2>/dev/null) nproc=$(nproc)"
echo "NODE_ID dcu=$(source "$VENV/bin/activate" && python -c "import torch, cupy as cp; print(torch.cuda.get_device_name(0), 'hip='+str(torch.version.hip), 'vram_gib='+str(round(cp.cuda.runtime.memGetInfo()[1]/1024**3,2)))" 2>&1)"
echo "NODE_ID boot_id=$(cat /proc/sys/kernel/random/boot_id) machine_id=$(cat /etc/machine-id 2>/dev/null) product_uuid=$(cat /sys/class/dmi/id/product_uuid 2>/dev/null) kernel=$(uname -r)"
echo "NODE_ID host_cpus=$(grep -c ^processor /proc/cpuinfo) memtotal=$(grep MemTotal /proc/meminfo | awk '{print $2}')kB"
env | grep -iE '^(NODE|KUBERNETES_NODE|HOST_IP|TI_|MY_NODE)' | sed 's/^/NODE_ENV /' || true

cpu_env() { (source "$VENV/bin/activate"
  export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48 BLIS_NUM_THREADS=48
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LINK_MEMTRACE=1
  export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
  export PYTHONPATH="$AB/cpu"
  "$@"); }

hyb_env() { (source "$VENV/bin/activate"
  export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48 BLIS_NUM_THREADS=48
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export CUPY_CACHE_DIR="/tmp/cupy_cache_$tag"
  export PYTHONPATH="$AB/hyb"
  "$@"); }

shacheck() { (cd "$1" && python -c "import hashlib,json; from pathlib import Path; e=json.loads(Path('sha256.json').read_text()); b=[n for n,d in e.items() if hashlib.sha256(Path(n).read_bytes()).hexdigest()!=d]; print('SOURCE_SHA256', '$1', 'OK' if not b else 'MISMATCH', len(e), b); raise SystemExit(1 if b else 0)"); }
# Cap MAX_EIGH_DIM to 5120 on Hygon DTK 26.10 (hipsolverDsygvd_bufferSize fails for 5016 < n <= 23150)
hyb_env python - << "PYPATCH"
import pathlib, re, gpu4pyscf.lib.cusolver as cs
p = pathlib.Path(cs.__file__)
s = p.read_text()
s2, n = re.subn(r"^MAX_EIGH_DIM\s*=\s*\d+", "MAX_EIGH_DIM = 5120", s, count=1, flags=re.M)
if n == 1 and s2 != s:
    p.write_text(s2)
    print("PATCHED_CUSOLVER_MAX_EIGH_DIM=5120", p)
else:
    print("CUSOLVER_MAX_EIGH_DIM_CURRENT=", cs.MAX_EIGH_DIM, p)
PYPATCH

cpu_env shacheck cpu || exit 1
hyb_env shacheck hyb || exit 1
cpu_env python -c "import pyscf,numpy,scipy; print('ENV_A pyscf',pyscf.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__)"
hyb_env python -c "import pyscf,numpy,scipy,cupy,gpu4pyscf; print('ENV_B pyscf',pyscf.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__,'cupy',cupy.__version__,'gpu4pyscf',gpu4pyscf.__version__,'backend',getattr(gpu4pyscf,'BACKEND',None))"

probe_full() { mkdir -p "$res/probe_$1"; (cd "$res/probe_$1" && cpu_env python -u "$AB/cpu/node_probe.py" 2>&1 | grep PROBE | sed "s/^/[$1] /"); }
probe_gemm() { cpu_env python -u "$AB/gemm_probe.py" "$1" 2>&1 | grep GEMM_PROBE; }

run_A() { local nc=$1 d=$res/A_c$1; mkdir -p "$d"; probe_gemm "A_c$nc"
  echo "RUN_BEGIN A $nc $(date -Is)"; local t=$(date +%s)
  (cd "$d" && cpu_env python -u "$AB/cpu/run_large_link2.py" "$nc" 1e-12 0.2 > run.log 2>&1); local rc=$?
  echo "RUN_END A $nc exit=$rc wall_s=$(( $(date +%s) - t )) $(date -Is)"
  grep -h "LARGE_RESULT\|Traceback\|Error\|MemoryError" "$d/run.log" | cut -c1-200 | tail -3; return $rc; }

run_B() { local nc=$1 d=$res/B_c$1; mkdir -p "$d"; probe_gemm "B_c$nc"
  echo "RUN_BEGIN B $nc $(date -Is)"; local t=$(date +%s)
  (cd "$d" && hyb_env python -u "$AB/hyb/run_hybrid_link.py" "$nc" 1e-12 chefsi > run.log 2>&1); local rc=$?
  echo "RUN_END B $nc exit=$rc wall_s=$(( $(date +%s) - t )) $(date -Is)"
  grep -h "HYBRID_RESULT\|Traceback\|Error\|out of memory\|VMFault" "$d/run.log" | cut -c1-200 | tail -3; return $rc; }

# guard: tiny C6 run of each arm (seconds) before the long sequence
run_A 6 || { echo "ABORT smoke A failed"; exit 1; }
run_B 6 || { echo "ABORT smoke B failed"; exit 1; }
probe_full start
i=0; n=$#; half=$(( (n + 1) / 2 ))
for nc in "$@"; do
  if (( i % 2 == 0 )); then run_A "$nc"; run_B "$nc"; else run_B "$nc"; run_A "$nc"; fi
  i=$((i + 1)); (( i == half )) && probe_full middle
done
probe_full end
echo "exit=0 done $(date -Is)"
