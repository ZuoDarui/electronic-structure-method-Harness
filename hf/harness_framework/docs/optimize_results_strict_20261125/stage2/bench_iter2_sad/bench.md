# Sub-block bench: `_sad_atomic_blocks`

Passed: **True** on 5 snapshots; aggregate speedup 1.06x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/_sad_atomic_blocks.call0001.json | 22 | 1 | 0.0036 | 0.0026 | 1.40 | 0.4 | 0.3 | 4.33e-15 | True |
| h2-stretched-631g-df/_sad_atomic_blocks.call0001.json | 4 | 1 | 0.0012 | 0.0007 | 1.63 | 0.0 | 0.0 | 0.00e+00 | True |
| n2-ccpvdz-df/_sad_atomic_blocks.call0001.json | 28 | 1 | 0.0041 | 0.0034 | 1.20 | 0.8 | 0.6 | 5.11e-15 | True |
| water-ccpvdz-df/_sad_atomic_blocks.call0001.json | 24 | 1 | 0.0031 | 0.0023 | 1.33 | 0.5 | 0.4 | 2.44e-15 | True |
| water8-ccpvtz-df/_sad_atomic_blocks.call0001.json | 464 | 1 | 0.7755 | 0.7373 | 1.05 | 59.5 | 55.4 | 0.00e+00 | True |
