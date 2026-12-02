# Sub-block bench: `fock_matrix`

Passed: **True** on 32 snapshots; aggregate speedup 1.05x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/fock_matrix.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 0.67 | 0.3 | 0.1 | 4.39e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 0.61 | 0.3 | 0.1 | 8.88e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 0.61 | 0.3 | 0.1 | 8.88e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 0.60 | 0.3 | 0.1 | 5.00e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 0.60 | 0.3 | 0.1 | 4.66e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 0.59 | 0.3 | 0.1 | 7.11e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0017.json | 22 | 17 | 0.0001 | 0.0001 | 0.61 | 0.3 | 0.1 | 1.78e-14 | True |
| h2-stretched-631g-df/fock_matrix.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.36 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 3.33e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 2.78e-16 | True |
| n2-ccpvdz-df/fock_matrix.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 0.80 | 0.4 | 0.1 | 5.33e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 0.66 | 0.3 | 0.1 | 1.07e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 0.67 | 0.3 | 0.1 | 5.66e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 0.66 | 0.3 | 0.1 | 1.07e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 0.65 | 0.3 | 0.1 | 7.11e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0014.json | 28 | 14 | 0.0001 | 0.0001 | 0.66 | 0.3 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0001.json | 24 | 1 | 0.0000 | 0.0001 | 0.62 | 0.2 | 0.0 | 4.88e-15 | True |
| water-ccpvdz-df/fock_matrix.call0002.json | 24 | 2 | 0.0000 | 0.0001 | 0.58 | 0.1 | 0.0 | 3.55e-15 | True |
| water-ccpvdz-df/fock_matrix.call0003.json | 24 | 3 | 0.0000 | 0.0001 | 0.56 | 0.1 | 0.0 | 1.07e-14 | True |
| water-ccpvdz-df/fock_matrix.call0004.json | 24 | 4 | 0.0000 | 0.0001 | 0.57 | 0.1 | 0.0 | 1.42e-14 | True |
| water-ccpvdz-df/fock_matrix.call0008.json | 24 | 8 | 0.0000 | 0.0001 | 0.58 | 0.1 | 0.0 | 3.55e-15 | True |
| water-ccpvdz-df/fock_matrix.call0015.json | 24 | 15 | 0.0000 | 0.0001 | 0.59 | 0.1 | 0.0 | 7.11e-15 | True |
| water8-ccpvtz-df/fock_matrix.call0001.json | 464 | 1 | 0.2929 | 0.2751 | 1.06 | 37.7 | 9.3 | 3.22e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0002.json | 464 | 2 | 0.2613 | 0.2517 | 1.04 | 32.0 | 8.3 | 7.46e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0003.json | 464 | 3 | 0.2614 | 0.2496 | 1.05 | 32.0 | 8.3 | 8.88e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0004.json | 464 | 4 | 0.2600 | 0.2475 | 1.05 | 32.0 | 8.3 | 1.17e-13 | True |
| water8-ccpvtz-df/fock_matrix.call0008.json | 464 | 8 | 0.2617 | 0.2493 | 1.05 | 32.0 | 8.3 | 9.95e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0016.json | 464 | 16 | 0.2641 | 0.2531 | 1.04 | 32.0 | 8.3 | 1.53e-13 | True |
| water8-ccpvtz-df/fock_matrix.call0021.json | 464 | 21 | 0.2624 | 0.2507 | 1.05 | 32.0 | 8.3 | 9.59e-14 | True |
