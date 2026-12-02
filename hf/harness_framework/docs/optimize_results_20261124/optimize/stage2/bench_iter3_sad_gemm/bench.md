# Sub-block bench: `_sad_atomic_blocks`

Passed: **True** on 5 snapshots; aggregate speedup 1.09x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/_sad_atomic_blocks.call0001.json | 22 | 1 | 0.0027 | 0.0021 | 1.28 | 0.4 | 0.3 | 5.21e-15 | True |
| h2-stretched-631g-df/_sad_atomic_blocks.call0001.json | 4 | 1 | 0.0009 | 0.0007 | 1.40 | 0.0 | 0.0 | 0.00e+00 | True |
| n2-ccpvdz-df/_sad_atomic_blocks.call0001.json | 28 | 1 | 0.0023 | 0.0019 | 1.22 | 0.8 | 0.6 | 5.22e-15 | True |
| water-ccpvdz-df/_sad_atomic_blocks.call0001.json | 24 | 1 | 0.0021 | 0.0017 | 1.29 | 0.5 | 0.4 | 3.22e-15 | True |
| water8-ccpvtz-df/_sad_atomic_blocks.call0001.json | 464 | 1 | 0.3411 | 0.3152 | 1.08 | 59.5 | 55.4 | 0.00e+00 | True |
