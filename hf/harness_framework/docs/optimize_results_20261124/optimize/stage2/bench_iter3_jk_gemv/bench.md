# Sub-block bench: `jk_occupied_fused`

Passed: **True** on 31 snapshots; aggregate speedup 1.01x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/jk_occupied_fused.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 1.32 | 0.1 | 0.1 | 3.55e-15 | True |
| formaldehyde-631g-df/jk_occupied_fused.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 1.30 | 0.1 | 0.1 | 7.11e-15 | True |
| formaldehyde-631g-df/jk_occupied_fused.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 1.31 | 0.1 | 0.1 | 5.33e-15 | True |
| formaldehyde-631g-df/jk_occupied_fused.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 1.30 | 0.1 | 0.1 | 3.55e-15 | True |
| formaldehyde-631g-df/jk_occupied_fused.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 1.31 | 0.1 | 0.1 | 1.78e-15 | True |
| formaldehyde-631g-df/jk_occupied_fused.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 1.29 | 0.1 | 0.1 | 3.55e-15 | True |
| formaldehyde-631g-df/jk_occupied_fused.call0015.json | 22 | 15 | 0.0001 | 0.0001 | 1.31 | 0.1 | 0.1 | 1.78e-15 | True |
| h2-stretched-631g-df/jk_occupied_fused.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 1.51 | 0.0 | 0.0 | 0.00e+00 | True |
| h2-stretched-631g-df/jk_occupied_fused.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 1.64 | 0.0 | 0.0 | 0.00e+00 | True |
| h2-stretched-631g-df/jk_occupied_fused.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 1.58 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/jk_occupied_fused.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 1.54 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/jk_occupied_fused.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 1.54 | 0.0 | 0.0 | 0.00e+00 | True |
| h2-stretched-631g-df/jk_occupied_fused.call0011.json | 4 | 11 | 0.0000 | 0.0000 | 1.52 | 0.0 | 0.0 | 2.22e-16 | True |
| n2-ccpvdz-df/jk_occupied_fused.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 1.21 | 0.1 | 0.1 | 1.78e-15 | True |
| n2-ccpvdz-df/jk_occupied_fused.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 1.26 | 0.1 | 0.1 | 3.55e-15 | True |
| n2-ccpvdz-df/jk_occupied_fused.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 1.25 | 0.1 | 0.1 | 3.55e-15 | True |
| n2-ccpvdz-df/jk_occupied_fused.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 1.23 | 0.1 | 0.1 | 3.55e-15 | True |
| n2-ccpvdz-df/jk_occupied_fused.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 1.26 | 0.1 | 0.1 | 3.55e-15 | True |
| n2-ccpvdz-df/jk_occupied_fused.call0013.json | 28 | 13 | 0.0001 | 0.0001 | 1.27 | 0.1 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/jk_occupied_fused.call0001.json | 24 | 1 | 0.0001 | 0.0000 | 1.30 | 0.1 | 0.1 | 3.55e-15 | True |
| water-ccpvdz-df/jk_occupied_fused.call0002.json | 24 | 2 | 0.0001 | 0.0000 | 1.30 | 0.1 | 0.1 | 8.88e-16 | True |
| water-ccpvdz-df/jk_occupied_fused.call0003.json | 24 | 3 | 0.0001 | 0.0000 | 1.28 | 0.1 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/jk_occupied_fused.call0004.json | 24 | 4 | 0.0001 | 0.0000 | 1.30 | 0.1 | 0.1 | 3.55e-15 | True |
| water-ccpvdz-df/jk_occupied_fused.call0008.json | 24 | 8 | 0.0001 | 0.0000 | 1.32 | 0.1 | 0.1 | 1.78e-15 | True |
| water-ccpvdz-df/jk_occupied_fused.call0014.json | 24 | 14 | 0.0001 | 0.0000 | 1.31 | 0.1 | 0.1 | 3.55e-15 | True |
| water8-ccpvtz-df/jk_occupied_fused.call0001.json | 464 | 1 | 0.1943 | 0.1921 | 1.01 | 10.6 | 10.7 | 1.42e-14 | True |
| water8-ccpvtz-df/jk_occupied_fused.call0002.json | 464 | 2 | 0.1950 | 0.1951 | 1.00 | 10.6 | 10.7 | 3.55e-14 | True |
| water8-ccpvtz-df/jk_occupied_fused.call0003.json | 464 | 3 | 0.1942 | 0.1919 | 1.01 | 10.6 | 10.7 | 1.42e-14 | True |
| water8-ccpvtz-df/jk_occupied_fused.call0004.json | 464 | 4 | 0.1956 | 0.1951 | 1.00 | 10.6 | 10.7 | 2.84e-14 | True |
| water8-ccpvtz-df/jk_occupied_fused.call0008.json | 464 | 8 | 0.1932 | 0.1937 | 1.00 | 10.6 | 10.7 | 2.84e-14 | True |
| water8-ccpvtz-df/jk_occupied_fused.call0012.json | 464 | 12 | 0.1975 | 0.1933 | 1.02 | 10.6 | 10.7 | 2.13e-14 | True |
