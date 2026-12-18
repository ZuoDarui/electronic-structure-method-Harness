# hybrid_seq3.sh <carbons...>: HybridRHF, final K threshold TAU (default 1e-12), occupied solver EIG (default chefsi)
TAU=${TAU:-1e-12}; EIG=${EIG:-chefsi}
for nc in "$@"; do
  echo "HYB_BEGIN $nc tau=$TAU eig=$EIG $(date -Is)"
  /usr/bin/python3 -u ../../run_hybrid_link.py $nc $TAU $EIG > hybrid_c$nc.log 2>&1
  echo "HYB_END $nc exit=$? $(date -Is)"; grep -h "HYBRID_RESULT\|Error\|Traceback\|OutOfMemory\|out of memory" hybrid_c$nc.log | cut -c1-300 | tail -3
done
