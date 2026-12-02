# Sub-block bench: `fock_matrix`

Passed: **True** on 32 snapshots; aggregate speedup 1.05x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/fock_matrix.call0001.json | 22 | 1 | 0.0001 | 0.0002 | 0.44 | 0.3 | 0.0 | 7.11e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0002.json | 22 | 2 | 0.0001 | 0.0002 | 0.34 | 0.3 | 0.0 | 1.07e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0003.json | 22 | 3 | 0.0001 | 0.0002 | 0.37 | 0.3 | 0.0 | 1.24e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0004.json | 22 | 4 | 0.0001 | 0.0002 | 0.37 | 0.3 | 0.0 | 5.55e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0008.json | 22 | 8 | 0.0001 | 0.0002 | 0.38 | 0.3 | 0.0 | 7.11e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0016.json | 22 | 16 | 0.0001 | 0.0002 | 0.38 | 0.3 | 0.0 | 7.11e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0017.json | 22 | 17 | 0.0001 | 0.0002 | 0.38 | 0.3 | 0.0 | 1.23e-14 | True |
| h2-stretched-631g-df/fock_matrix.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.34 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.32 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.30 | 0.0 | 0.0 | 1.67e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 4.44e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.33 | 0.0 | 0.0 | 2.78e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.34 | 0.0 | 0.0 | 2.78e-16 | True |
| n2-ccpvdz-df/fock_matrix.call0001.json | 28 | 1 | 0.0001 | 0.0002 | 0.49 | 0.4 | 0.1 | 7.11e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0002.json | 28 | 2 | 0.0001 | 0.0002 | 0.42 | 0.3 | 0.1 | 5.33e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0003.json | 28 | 3 | 0.0001 | 0.0002 | 0.43 | 0.3 | 0.1 | 8.88e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0004.json | 28 | 4 | 0.0001 | 0.0002 | 0.42 | 0.3 | 0.1 | 1.42e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0008.json | 28 | 8 | 0.0001 | 0.0002 | 0.42 | 0.3 | 0.1 | 1.24e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0014.json | 28 | 14 | 0.0001 | 0.0002 | 0.42 | 0.3 | 0.1 | 4.22e-15 | True |
| water-ccpvdz-df/fock_matrix.call0001.json | 24 | 1 | 0.0000 | 0.0001 | 0.40 | 0.2 | 0.0 | 8.66e-15 | True |
| water-ccpvdz-df/fock_matrix.call0002.json | 24 | 2 | 0.0000 | 0.0001 | 0.38 | 0.1 | 0.0 | 2.89e-15 | True |
| water-ccpvdz-df/fock_matrix.call0003.json | 24 | 3 | 0.0000 | 0.0001 | 0.38 | 0.1 | 0.0 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0004.json | 24 | 4 | 0.0000 | 0.0001 | 0.39 | 0.1 | 0.0 | 1.42e-14 | True |
| water-ccpvdz-df/fock_matrix.call0008.json | 24 | 8 | 0.0000 | 0.0001 | 0.38 | 0.1 | 0.0 | 1.07e-14 | True |
| water-ccpvdz-df/fock_matrix.call0015.json | 24 | 15 | 0.0000 | 0.0001 | 0.40 | 0.1 | 0.0 | 1.07e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0001.json | 464 | 1 | 0.2947 | 0.2863 | 1.03 | 37.7 | 8.0 | 4.64e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0002.json | 464 | 2 | 0.2609 | 0.2454 | 1.06 | 32.0 | 7.5 | 9.59e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0003.json | 464 | 3 | 0.2548 | 0.2437 | 1.05 | 32.0 | 7.5 | 9.24e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0004.json | 464 | 4 | 0.2640 | 0.2486 | 1.06 | 32.0 | 7.5 | 6.75e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0008.json | 464 | 8 | 0.2601 | 0.2348 | 1.11 | 32.0 | 7.5 | 9.24e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0016.json | 464 | 16 | 0.2260 | 0.2163 | 1.04 | 32.0 | 7.5 | 8.17e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0021.json | 464 | 21 | 0.2257 | 0.2227 | 1.01 | 32.0 | 7.5 | 6.04e-14 | True |
