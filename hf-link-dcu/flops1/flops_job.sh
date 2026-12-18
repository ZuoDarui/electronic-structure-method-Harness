#!/usr/bin/env bash
# flops_job.sh <tag> <carbons...>: hybrid SCF (ab1/hyb code, run_hybrid_link nc 1e-12 chefsi) with model FLOP
# counts of every J/K build (count_hybrid.py), plus hardware probes. One TI-ONE task (NTHR threads, default 48; 1 GPU).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
D=$PWD; tag=$1; shift; NTHR=${NTHR:-48}
FQ=/home/tione/notebook/home/zuodarui/fieldquantum
res="$D/results/$tag"; mkdir -p "$res"
exec > >(tee -a "$res/task.log") 2>&1
echo "start $(date -Is) host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cgroup=$(cat /sys/fs/cgroup/cpu.max) mem=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
echo "NODE_ID gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader 2>&1 | tr '\n' ' ') boot_id=$(cat /proc/sys/kernel/random/boot_id)"
lscpu | grep -E "Model name|Socket|Core|Thread|MHz|L3|Flags" | cut -c1-200 | sed 's/^/LSCPU /'
cpu_env() { (source $FQ/../miniforge3/bin/activate pyscf; export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=; "$@"); }
hyb_env() { (export OMP_NUM_THREADS=$NTHR OPENBLAS_NUM_THREADS=$NTHR MKL_NUM_THREADS=$NTHR PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export CUDA_CACHE_PATH=/tmp/nvcache_$tag CUDA_CACHE_MAXSIZE=4294967296 KCOUNT_SO=$res/kcount.so
  export PYTHONPATH=$D/hyb:$D:$FQ/pylibs/gpu4pyscf:$FQ/pylibs_pyscf214
  "$@"); }
(cd hyb && /usr/bin/python3 -c "import hashlib,json; from pathlib import Path; e=json.loads(Path('sha256.json').read_text()); b=[n for n,d in e.items() if hashlib.sha256(Path(n).read_bytes()).hexdigest()!=d]; print('SOURCE_SHA256 hyb', 'OK' if not b else 'MISMATCH', len(e), b); raise SystemExit(1 if b else 0)") || exit 1
gcc -O3 -march=native -fopenmp -shared -fPIC -o $res/kcount.so kcount.c || { echo "ABORT gcc"; exit 1; }
probe() {
  for t in 1 8 $NTHR; do cpu_env env OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t PROBE_N=$([ $t = 1 ] && echo 4096 || echo 8192) python -u $D/probe_hw.py cpu | sed "s/^/[$1] /"; done
  hyb_env /usr/bin/python3 -u $D/probe_hw.py gpu 2>&1 | grep "^HW" | sed "s/^/[$1] /"; }
probe start
for nc in "$@"; do
  mkdir -p $res/c$nc; echo "RUN_BEGIN $nc $(date -Is)"; t=$(date +%s)
  (cd $res/c$nc && hyb_env /usr/bin/python3 -u $D/count_hybrid.py $nc 1e-12 chefsi > run.log 2>&1); rc=$?
  echo "RUN_END $nc exit=$rc wall_s=$(( $(date +%s) - t )) $(date -Is)"
  grep -h "KCOUNT_VALIDATE\|HYBRID_RESULT\|Traceback\|Error\|out of memory" $res/c$nc/run.log | cut -c1-200 | tail -6
  [ $rc = 0 ] || [ $nc -gt 100 ] || { echo "ABORT"; exit 1; }
done
probe end
echo "exit=0 done $(date -Is)"
