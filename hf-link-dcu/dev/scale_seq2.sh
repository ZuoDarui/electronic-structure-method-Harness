# scale_seq2.sh <carbons...>: node-speed probe, then LinK lean SCF for each alkane on this node
D=../..
python -u $D/node_probe.py 2>&1 | grep PROBE
for nc in "$@"; do
  mkdir -p c$nc && cd c$nc
  echo "SCALE_BEGIN $nc $(date -Is)"
  python -u $D/../run_large_link.py $nc 1e-10 60 1e-8 > run.log 2>&1
  echo "SCALE_END $nc exit=$? $(date -Is)"
  grep -h "SYSTEM\|FINAL\|LARGE_RESULT" run.log
  cd ..
done
