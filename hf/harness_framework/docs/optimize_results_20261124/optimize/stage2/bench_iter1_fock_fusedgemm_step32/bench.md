# Sub-block bench: `fock_matrix`

Passed: **True** on 32 snapshots; aggregate speedup 1.05x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/fock_matrix.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 0.82 | 0.3 | 0.2 | 3.55e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 0.73 | 0.3 | 0.1 | 8.88e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 0.78 | 0.3 | 0.1 | 1.24e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 0.74 | 0.3 | 0.1 | 4.44e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 0.84 | 0.3 | 0.1 | 7.11e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 0.75 | 0.3 | 0.1 | 1.07e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0017.json | 22 | 17 | 0.0001 | 0.0001 | 0.78 | 0.3 | 0.1 | 1.07e-14 | True |
| h2-stretched-631g-df/fock_matrix.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.72 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.71 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.67 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.69 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.61 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.67 | 0.0 | 0.0 | 2.22e-16 | True |
| n2-ccpvdz-df/fock_matrix.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 0.83 | 0.4 | 0.2 | 7.11e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 0.71 | 0.3 | 0.2 | 3.89e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 0.78 | 0.3 | 0.2 | 7.11e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 0.73 | 0.3 | 0.2 | 1.42e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 0.75 | 0.3 | 0.2 | 1.60e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0014.json | 28 | 14 | 0.0001 | 0.0001 | 0.75 | 0.3 | 0.2 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0001.json | 24 | 1 | 0.0000 | 0.0001 | 0.77 | 0.2 | 0.1 | 8.22e-15 | True |
| water-ccpvdz-df/fock_matrix.call0002.json | 24 | 2 | 0.0000 | 0.0001 | 0.71 | 0.1 | 0.1 | 2.66e-15 | True |
| water-ccpvdz-df/fock_matrix.call0003.json | 24 | 3 | 0.0000 | 0.0001 | 0.71 | 0.1 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0004.json | 24 | 4 | 0.0000 | 0.0001 | 0.73 | 0.1 | 0.1 | 1.78e-14 | True |
| water-ccpvdz-df/fock_matrix.call0008.json | 24 | 8 | 0.0000 | 0.0001 | 0.72 | 0.1 | 0.1 | 1.07e-14 | True |
| water-ccpvdz-df/fock_matrix.call0015.json | 24 | 15 | 0.0000 | 0.0001 | 0.76 | 0.1 | 0.1 | 1.07e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0001.json | 464 | 1 | 0.2908 | 0.2773 | 1.05 | 37.7 | 20.6 | 4.25e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0002.json | 464 | 2 | 0.2585 | 0.2438 | 1.06 | 32.0 | 17.7 | 8.88e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0003.json | 464 | 3 | 0.2616 | 0.2402 | 1.09 | 32.0 | 17.7 | 8.17e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0004.json | 464 | 4 | 0.2592 | 0.2406 | 1.08 | 32.0 | 17.7 | 6.39e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0008.json | 464 | 8 | 0.2459 | 0.2523 | 0.97 | 32.0 | 17.7 | 8.88e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0016.json | 464 | 16 | 0.2650 | 0.2478 | 1.07 | 32.0 | 17.7 | 8.53e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0021.json | 464 | 21 | 0.2620 | 0.2538 | 1.03 | 32.0 | 17.7 | 4.62e-14 | True |
