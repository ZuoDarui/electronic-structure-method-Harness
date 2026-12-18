# stock_seq.sh <carbons...>: gpu4pyscf RHF (density_fit(weigend, only_dfj=True), conv_tol 1e-10), one process each
for nc in "$@"; do
  echo "STOCK_BEGIN $nc $(date -Is)"
  /usr/bin/python3 -u ../../run_gpu_link.py $nc --stock > stock_c$nc.log 2>&1
  echo "STOCK_END $nc exit=$? $(date -Is)"; grep -h "STOCK_RESULT\|Error\|Traceback\|OutOfMemory\|out of memory" stock_c$nc.log | cut -c1-300 | tail -3
done
