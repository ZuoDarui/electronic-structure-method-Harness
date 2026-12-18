# hybrid_seq.sh <carbons...>: HybridRHF, one process per system
for nc in "$@"; do
  echo "HYB_BEGIN $nc $(date -Is)"
  /usr/bin/python3 -u ../../run_hybrid_link.py $nc > hybrid_c$nc.log 2>&1
  echo "HYB_END $nc exit=$? $(date -Is)"; grep -h "HYBRID_RESULT\|FINAL\|Error\|Traceback\|OutOfMemory" hybrid_c$nc.log | cut -c1-300
done
