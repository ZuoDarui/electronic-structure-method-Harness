# gpu_seq.sh: GPU driver for several alkanes (one process each), then gpu4pyscf stock RHF references
for nc in 43 86 172 258 344; do
  echo "GPU_BEGIN driver $nc $(date -Is)"
  /usr/bin/python3 -u ../../run_gpu_link.py $nc > driver_c$nc.log 2>&1
  echo "GPU_END driver $nc exit=$? $(date -Is)"; grep -h "GPU_RESULT\|FINAL\|Error\|Traceback" driver_c$nc.log | cut -c1-300
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
done
for nc in 43 86 172; do
  echo "GPU_BEGIN stock $nc $(date -Is)"
  /usr/bin/python3 -u ../../run_gpu_link.py $nc --stock > stock_c$nc.log 2>&1
  echo "GPU_END stock $nc exit=$? $(date -Is)"; grep -h "STOCK_RESULT\|Error\|Traceback" stock_c$nc.log | cut -c1-300
done
