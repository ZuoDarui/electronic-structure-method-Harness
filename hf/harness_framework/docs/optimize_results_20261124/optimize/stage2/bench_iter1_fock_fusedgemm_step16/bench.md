# Sub-block bench: `fock_matrix`

Passed: **True** on 32 snapshots; aggregate speedup 1.10x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/fock_matrix.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 0.61 | 0.3 | 0.1 | 4.39e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 0.57 | 0.3 | 0.1 | 1.24e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 0.56 | 0.3 | 0.1 | 1.24e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 0.56 | 0.3 | 0.1 | 5.33e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 0.56 | 0.3 | 0.1 | 6.44e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 0.56 | 0.3 | 0.1 | 1.07e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0017.json | 22 | 17 | 0.0001 | 0.0001 | 0.56 | 0.3 | 0.1 | 1.07e-14 | True |
| h2-stretched-631g-df/fock_matrix.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.46 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.44 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.44 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.43 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.43 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.45 | 0.0 | 0.0 | 2.78e-16 | True |
| n2-ccpvdz-df/fock_matrix.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 0.68 | 0.4 | 0.1 | 7.11e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 0.62 | 0.3 | 0.1 | 7.11e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 0.63 | 0.3 | 0.1 | 5.66e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 0.62 | 0.3 | 0.1 | 1.78e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 0.62 | 0.3 | 0.1 | 1.78e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0014.json | 28 | 14 | 0.0001 | 0.0001 | 0.63 | 0.3 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0001.json | 24 | 1 | 0.0000 | 0.0001 | 0.62 | 0.2 | 0.1 | 6.66e-15 | True |
| water-ccpvdz-df/fock_matrix.call0002.json | 24 | 2 | 0.0000 | 0.0001 | 0.57 | 0.1 | 0.1 | 3.55e-15 | True |
| water-ccpvdz-df/fock_matrix.call0003.json | 24 | 3 | 0.0000 | 0.0001 | 0.57 | 0.1 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0004.json | 24 | 4 | 0.0000 | 0.0001 | 0.58 | 0.1 | 0.1 | 1.78e-14 | True |
| water-ccpvdz-df/fock_matrix.call0008.json | 24 | 8 | 0.0000 | 0.0001 | 0.58 | 0.1 | 0.1 | 1.07e-14 | True |
| water-ccpvdz-df/fock_matrix.call0015.json | 24 | 15 | 0.0000 | 0.0001 | 0.57 | 0.1 | 0.1 | 1.07e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0001.json | 464 | 1 | 0.2636 | 0.2445 | 1.08 | 37.7 | 12.0 | 3.89e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0002.json | 464 | 2 | 0.2478 | 0.2341 | 1.06 | 32.0 | 10.6 | 8.88e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0003.json | 464 | 3 | 0.2635 | 0.2114 | 1.25 | 32.0 | 10.6 | 9.59e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0004.json | 464 | 4 | 0.2561 | 0.2384 | 1.07 | 32.0 | 10.6 | 6.39e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0008.json | 464 | 8 | 0.2569 | 0.2327 | 1.10 | 32.0 | 10.6 | 7.82e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0016.json | 464 | 16 | 0.2537 | 0.2360 | 1.08 | 32.0 | 10.6 | 8.88e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0021.json | 464 | 21 | 0.2547 | 0.2338 | 1.09 | 32.0 | 10.6 | 4.57e-14 | True |
