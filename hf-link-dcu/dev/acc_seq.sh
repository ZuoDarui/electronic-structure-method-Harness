# acc_seq.sh nc tau theta [nc tau theta ...]: CPU LinK runs with chosen K / J accuracy (flat triples), one process each
D=../..
python -u $D/node_probe.py 2>&1 | grep PROBE
while [ $# -ge 3 ]; do
  nc=$1; tau=$2; th=$3; shift 3; tag="c${nc}_tau${tau}_th${th}"
  mkdir -p $tag && cd $tag
  echo "ACC_BEGIN $nc $tau $th $(date -Is)"
  python -u $D/../run_large_link2.py $nc $tau $th > run.log 2>&1
  echo "ACC_END $nc $tau $th exit=$? $(date -Is)"
  grep -h "LARGE_RESULT\|FINAL" run.log | cut -c1-160
  cd ..
done
