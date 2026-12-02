#!/usr/bin/env bash
# Strict Stage 2 chain: e2e -> snapshots -> operator benches -> integrate only if bench passed and >= 1.02x.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${CONTROLLER_PY:-python3}; CPY=${CANDIDATE_PY:-/usr/bin/python3}
R=runs/m2_water8_gpt6astra02
L=runs/optimize/stage2
OPS=harness/optimize/stage2/operators
P="$PY run.py pipeline --python $CPY"
V0=harness/optimize/variants/R7-occK-SADblock-noRebuild-mixed/solution.py
V1=harness/optimize/stage2/v1/solution.py
V2=harness/optimize/stage2/v2/solution.py
ok() { $PY -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d['passed'] and (d['aggregate_speedup'] or 0)>=1.02 else 1)" "$1"; }

$P e2e --candidate $V0 --reference-run $R --label v0-R7 --notes "Stage 1 winner R7, unchanged."
$P snapshot --candidate $V0 --reference-run $R --functions jk_occupied,jk_occupied32,_sad_atomic_blocks --output $L/snapshots_iter0
SN0=$(ls -d $L/snapshots_iter0/*/snapshots)
$P bench --snapshots $SN0 --original $V0 --replacement $OPS/jk_occupied_fused.py --function jk_occupied --output $L/bench_iter1_jk_occupied --repeat 3 || true
$P bench --snapshots $SN0 --original $V0 --replacement $OPS/jk_occupied32_fused.py --function jk_occupied32 --atol 1e-6 --rtol 1e-5 --output $L/bench_iter1_jk_occupied32 --repeat 3 || true
if ok $L/bench_iter1_jk_occupied/bench.json && ok $L/bench_iter1_jk_occupied32/bench.json; then
  $P e2e --candidate $V1 --reference-run $R --label v1-fusedJK --integrated jk_occupied,jk_occupied32 \
     --bench $L/bench_iter1_jk_occupied/bench.json $L/bench_iter1_jk_occupied32/bench.json \
     --notes "Operators jk_occupied and jk_occupied32: J and K fused into one pass over the DF tensor (FUSED_STEP=16)."
else echo "STOP: iteration-1 benches did not justify integration"; exit 3; fi
$P snapshot --candidate $V1 --reference-run $R --functions _sad_atomic_blocks --output $L/snapshots_iter1
SN1=$(ls -d $L/snapshots_iter1/*/snapshots)
$P bench --snapshots $SN1 --original $V1 --replacement $OPS/sad_atomic_blocks_gemm.py --function _sad_atomic_blocks --compare-outputs 0 --output $L/bench_iter2_sad --repeat 5 || true
if ok $L/bench_iter2_sad/bench.json; then
  $P e2e --candidate $V2 --reference-run $R --label v2-sadGEMM --integrated _sad_atomic_blocks --bench $L/bench_iter2_sad/bench.json \
     --notes "Operator _sad_atomic_blocks: atomic exchange as one GEMM instead of einsum(optimize=True); density compared (factor is gauge-free)."
else echo "STOP: iteration-2 bench did not justify integration"; exit 4; fi
$P milestones > $L/milestones_after_stage2.json
echo STAGE2_DONE
