#!/usr/bin/env bash
# ab_job.sh <tag> <carbons...>: same-node A/B test in ONE TI-ONE task (48 cores, 256 GB, 1 GPU).
#   A = CPU LinK (cpu/: chefsi2 code, eig dense, run_large_link2.py <nc> 1e-12 0.2, conda pyscf env, 48 threads, no GPU)
#   B = hybrid  (hyb/: chefsi2 code, run_hybrid_link.py <nc> 1e-12 chefsi, image python + gpu4pyscf, 48 threads, 1 GPU)
# Order per size alternates A,B / B,A (ABBA) to cancel slow drift; GEMM probe before every run,
# full node probe (GEMM + C172 eigh) at start, middle and end. Each run has its own log with per-iteration records.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
AB=$PWD; tag=$1; shift
FQ=/home/tione/notebook/home/zuodarui/fieldquantum
res="$AB/results/$tag"; mkdir -p "$res"
exec > >(tee -a "$res/task.log") 2>&1
echo "start $(date -Is) host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cgroup=$(cat /sys/fs/cgroup/cpu.max) mem=$(cat /sys/fs/cgroup/memory.max 2>/dev/null) nproc=$(nproc)"
echo "NODE_ID gpu=$(nvidia-smi --query-gpu=name,uuid,serial,pci.bus_id --format=csv,noheader 2>&1 | tr '\n' ' ')"
echo "NODE_ID boot_id=$(cat /proc/sys/kernel/random/boot_id) machine_id=$(cat /etc/machine-id 2>/dev/null) product_uuid=$(cat /sys/class/dmi/id/product_uuid 2>/dev/null) kernel=$(uname -r)"
echo "NODE_ID host_cpus=$(grep -c ^processor /proc/cpuinfo) memtotal=$(grep MemTotal /proc/meminfo | awk '{print $2}')kB"
env | grep -iE '^(NODE|KUBERNETES_NODE|HOST_IP|TI_|MY_NODE)' | sed 's/^/NODE_ENV /' || true

cpu_env() { (source $FQ/../miniforge3/bin/activate pyscf
  export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= LINK_MEMTRACE=1
  "$@"); }
hyb_env() { (export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export CUDA_CACHE_PATH=/tmp/nvcache_$tag CUDA_CACHE_MAXSIZE=4294967296
  export PYTHONPATH=$AB/hyb:$FQ/pylibs/gpu4pyscf:$FQ/pylibs_pyscf214
  "$@"); }
shacheck() { (cd $1 && $2 -c "import hashlib,json; from pathlib import Path; e=json.loads(Path('sha256.json').read_text()); b=[n for n,d in e.items() if hashlib.sha256(Path(n).read_bytes()).hexdigest()!=d]; print('SOURCE_SHA256', '$1', 'OK' if not b else 'MISMATCH', len(e), b); raise SystemExit(1 if b else 0)"); }
cpu_env shacheck cpu python || exit 1
hyb_env shacheck hyb /usr/bin/python3 || exit 1
cpu_env python -c "import pyscf,numpy,scipy; print('ENV_A pyscf',pyscf.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__)"
hyb_env /usr/bin/python3 -c "import pyscf,numpy,scipy,cupy; print('ENV_B pyscf',pyscf.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__,'cupy',cupy.__version__)"

probe_full() { mkdir -p $res/probe_$1; (cd $res/probe_$1 && cpu_env python -u $AB/cpu/node_probe.py 2>&1 | grep PROBE | sed "s/^/[$1] /"); }
probe_gemm() { cpu_env python -u $AB/gemm_probe.py "$1" 2>&1 | grep GEMM_PROBE; }

run_A() { local nc=$1 d=$res/A_c$1; mkdir -p $d; probe_gemm "A_c$nc"
  echo "RUN_BEGIN A $nc $(date -Is)"; local t=$(date +%s)
  (cd $d && cpu_env python -u $AB/cpu/run_large_link2.py $nc 1e-12 0.2 > run.log 2>&1); local rc=$?
  echo "RUN_END A $nc exit=$rc wall_s=$(( $(date +%s) - t )) $(date -Is)"
  grep -h "LARGE_RESULT\|Traceback\|Error\|MemoryError" $d/run.log | cut -c1-200 | tail -3; return $rc; }
run_B() { local nc=$1 d=$res/B_c$1; mkdir -p $d; probe_gemm "B_c$nc"
  echo "RUN_BEGIN B $nc $(date -Is)"; local t=$(date +%s)
  (cd $d && hyb_env /usr/bin/python3 -u $AB/hyb/run_hybrid_link.py $nc 1e-12 chefsi > run.log 2>&1); local rc=$?
  echo "RUN_END B $nc exit=$rc wall_s=$(( $(date +%s) - t )) $(date -Is)"
  grep -h "HYBRID_RESULT\|Traceback\|Error\|out of memory" $d/run.log | cut -c1-200 | tail -3; return $rc; }

# guard: tiny C6 run of each arm (seconds) before the long sequence
run_A 6 || { echo "ABORT smoke A failed"; exit 1; }
run_B 6 || { echo "ABORT smoke B failed"; exit 1; }
probe_full start
i=0; n=$#; half=$(( (n + 1) / 2 ))
for nc in "$@"; do
  if (( i % 2 == 0 )); then run_A $nc; run_B $nc; else run_B $nc; run_A $nc; fi
  i=$((i + 1)); (( i == half )) && probe_full middle
done
probe_full end
echo "exit=0 done $(date -Is)"
