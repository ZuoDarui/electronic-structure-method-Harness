# hybrid_seq2.sh <carbons...>: HybridRHF with final K threshold TAU (default 1e-12), one process each
TAU=${TAU:-1e-12}
for nc in "$@"; do
  echo "HYB_BEGIN $nc tau=$TAU $(date -Is)"
  /usr/bin/python3 -u ../../run_hybrid_link.py $nc $TAU > hybrid_c$nc.log 2>&1
  echo "HYB_END $nc exit=$? $(date -Is)"; grep -h "HYBRID_RESULT\|Error\|Traceback\|OutOfMemory\|out of memory" hybrid_c$nc.log | cut -c1-300 | tail -3
done
