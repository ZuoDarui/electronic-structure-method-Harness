# Sub-block bench: `jk_occupied`

Passed: **True** on 31 snapshots; aggregate speedup 1.08x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/jk_occupied.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 0.53 | 0.3 | 0.1 | 5.33e-15 | True |
| formaldehyde-631g-df/jk_occupied.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 0.47 | 0.3 | 0.1 | 1.07e-14 | True |
| formaldehyde-631g-df/jk_occupied.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 0.49 | 0.3 | 0.1 | 7.11e-15 | True |
| formaldehyde-631g-df/jk_occupied.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 0.48 | 0.3 | 0.1 | 5.33e-15 | True |
| formaldehyde-631g-df/jk_occupied.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 0.48 | 0.3 | 0.1 | 8.88e-15 | True |
| formaldehyde-631g-df/jk_occupied.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 0.48 | 0.3 | 0.1 | 1.07e-14 | True |
| formaldehyde-631g-df/jk_occupied.call0015.json | 22 | 15 | 0.0001 | 0.0001 | 0.48 | 0.3 | 0.1 | 5.33e-15 | True |
| h2-stretched-631g-df/jk_occupied.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/jk_occupied.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.30 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/jk_occupied.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.29 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/jk_occupied.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.31 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/jk_occupied.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.28 | 0.0 | 0.0 | 0.00e+00 | True |
| h2-stretched-631g-df/jk_occupied.call0011.json | 4 | 11 | 0.0000 | 0.0000 | 0.30 | 0.0 | 0.0 | 2.22e-16 | True |
| n2-ccpvdz-df/jk_occupied.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 0.61 | 0.4 | 0.1 | 1.07e-14 | True |
| n2-ccpvdz-df/jk_occupied.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 0.53 | 0.3 | 0.1 | 3.55e-15 | True |
| n2-ccpvdz-df/jk_occupied.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 0.53 | 0.3 | 0.1 | 7.11e-15 | True |
| n2-ccpvdz-df/jk_occupied.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 0.51 | 0.3 | 0.1 | 2.13e-14 | True |
| n2-ccpvdz-df/jk_occupied.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 0.52 | 0.3 | 0.1 | 5.33e-15 | True |
| n2-ccpvdz-df/jk_occupied.call0013.json | 28 | 13 | 0.0001 | 0.0001 | 0.52 | 0.3 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/jk_occupied.call0001.json | 24 | 1 | 0.0000 | 0.0001 | 0.47 | 0.2 | 0.1 | 5.33e-15 | True |
| water-ccpvdz-df/jk_occupied.call0002.json | 24 | 2 | 0.0000 | 0.0001 | 0.47 | 0.1 | 0.1 | 4.00e-15 | True |
| water-ccpvdz-df/jk_occupied.call0003.json | 24 | 3 | 0.0000 | 0.0001 | 0.47 | 0.1 | 0.1 | 5.33e-15 | True |
| water-ccpvdz-df/jk_occupied.call0004.json | 24 | 4 | 0.0000 | 0.0001 | 0.48 | 0.1 | 0.1 | 3.55e-15 | True |
| water-ccpvdz-df/jk_occupied.call0008.json | 24 | 8 | 0.0000 | 0.0001 | 0.46 | 0.1 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/jk_occupied.call0014.json | 24 | 14 | 0.0000 | 0.0001 | 0.45 | 0.1 | 0.1 | 3.55e-15 | True |
| water8-ccpvtz-df/jk_occupied.call0001.json | 464 | 1 | 0.2297 | 0.2128 | 1.08 | 32.0 | 10.6 | 1.31e-13 | True |
| water8-ccpvtz-df/jk_occupied.call0002.json | 464 | 2 | 0.2308 | 0.2113 | 1.09 | 32.0 | 10.6 | 1.39e-13 | True |
| water8-ccpvtz-df/jk_occupied.call0003.json | 464 | 3 | 0.2299 | 0.2124 | 1.08 | 32.0 | 10.6 | 8.53e-14 | True |
| water8-ccpvtz-df/jk_occupied.call0004.json | 464 | 4 | 0.2297 | 0.2108 | 1.09 | 32.0 | 10.6 | 1.28e-13 | True |
| water8-ccpvtz-df/jk_occupied.call0008.json | 464 | 8 | 0.2275 | 0.2108 | 1.08 | 32.0 | 10.6 | 8.53e-14 | True |
| water8-ccpvtz-df/jk_occupied.call0012.json | 464 | 12 | 0.2290 | 0.2126 | 1.08 | 32.0 | 10.6 | 1.28e-13 | True |
