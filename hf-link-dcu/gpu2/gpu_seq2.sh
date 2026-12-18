# gpu_seq2.sh: GPU driver with device-wide memory sampling; C516 tests the 72 GB limit
for nc in 172 258 344 516; do
  echo "GPU_BEGIN driver $nc $(date -Is)"
  /usr/bin/python3 -u ../../run_gpu_link.py $nc > driver_c$nc.log 2>&1
  echo "GPU_END driver $nc exit=$? $(date -Is)"; grep -h "GPU_RESULT\|FINAL\|Error\|Traceback\|OutOfMemory" driver_c$nc.log | cut -c1-300
done
