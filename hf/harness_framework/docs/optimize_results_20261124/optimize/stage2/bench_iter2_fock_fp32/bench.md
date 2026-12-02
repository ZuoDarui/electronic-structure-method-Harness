# Sub-block bench: `fock_matrix`

Passed: **True** on 32 snapshots; aggregate speedup 2.33x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/fock_matrix.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 0.68 | 0.3 | 0.0 | 3.29e-06 | True |
| formaldehyde-631g-df/fock_matrix.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 0.59 | 0.3 | 0.0 | 1.92e-06 | True |
| formaldehyde-631g-df/fock_matrix.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 0.59 | 0.3 | 0.0 | 2.46e-06 | True |
| formaldehyde-631g-df/fock_matrix.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 0.60 | 0.3 | 0.0 | 1.68e-06 | True |
| formaldehyde-631g-df/fock_matrix.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 0.59 | 0.3 | 0.0 | 2.67e-06 | True |
| formaldehyde-631g-df/fock_matrix.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 0.59 | 0.3 | 0.0 | 2.53e-06 | True |
| formaldehyde-631g-df/fock_matrix.call0017.json | 22 | 17 | 0.0001 | 0.0001 | 0.59 | 0.3 | 0.0 | 2.53e-06 | True |
| h2-stretched-631g-df/fock_matrix.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.42 | 0.0 | 0.0 | 1.62e-07 | True |
| h2-stretched-631g-df/fock_matrix.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.41 | 0.0 | 0.0 | 1.46e-07 | True |
| h2-stretched-631g-df/fock_matrix.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.41 | 0.0 | 0.0 | 1.45e-07 | True |
| h2-stretched-631g-df/fock_matrix.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.40 | 0.0 | 0.0 | 1.04e-07 | True |
| h2-stretched-631g-df/fock_matrix.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.41 | 0.0 | 0.0 | 1.89e-07 | True |
| h2-stretched-631g-df/fock_matrix.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.42 | 0.0 | 0.0 | 1.78e-07 | True |
| n2-ccpvdz-df/fock_matrix.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 0.80 | 0.4 | 0.1 | 5.46e-06 | True |
| n2-ccpvdz-df/fock_matrix.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 0.67 | 0.3 | 0.0 | 1.26e-06 | True |
| n2-ccpvdz-df/fock_matrix.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 0.67 | 0.3 | 0.0 | 2.26e-06 | True |
| n2-ccpvdz-df/fock_matrix.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 0.66 | 0.3 | 0.0 | 2.45e-06 | True |
| n2-ccpvdz-df/fock_matrix.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 0.69 | 0.3 | 0.0 | 9.78e-07 | True |
| n2-ccpvdz-df/fock_matrix.call0014.json | 28 | 14 | 0.0001 | 0.0001 | 0.69 | 0.3 | 0.0 | 1.48e-06 | True |
| water-ccpvdz-df/fock_matrix.call0001.json | 24 | 1 | 0.0000 | 0.0001 | 0.59 | 0.2 | 0.0 | 2.59e-06 | True |
| water-ccpvdz-df/fock_matrix.call0002.json | 24 | 2 | 0.0000 | 0.0001 | 0.58 | 0.1 | 0.0 | 1.80e-06 | True |
| water-ccpvdz-df/fock_matrix.call0003.json | 24 | 3 | 0.0000 | 0.0001 | 0.57 | 0.1 | 0.0 | 1.88e-06 | True |
| water-ccpvdz-df/fock_matrix.call0004.json | 24 | 4 | 0.0000 | 0.0001 | 0.56 | 0.1 | 0.0 | 2.00e-06 | True |
| water-ccpvdz-df/fock_matrix.call0008.json | 24 | 8 | 0.0000 | 0.0001 | 0.58 | 0.1 | 0.0 | 1.20e-06 | True |
| water-ccpvdz-df/fock_matrix.call0015.json | 24 | 15 | 0.0000 | 0.0001 | 0.57 | 0.1 | 0.0 | 3.35e-06 | True |
| water8-ccpvtz-df/fock_matrix.call0001.json | 464 | 1 | 0.2432 | 0.1000 | 2.43 | 37.7 | 7.0 | 1.21e-05 | True |
| water8-ccpvtz-df/fock_matrix.call0002.json | 464 | 2 | 0.2200 | 0.0950 | 2.31 | 32.0 | 7.0 | 9.04e-05 | True |
| water8-ccpvtz-df/fock_matrix.call0003.json | 464 | 3 | 0.2207 | 0.0955 | 2.31 | 32.0 | 7.0 | 5.77e-05 | True |
| water8-ccpvtz-df/fock_matrix.call0004.json | 464 | 4 | 0.2217 | 0.0947 | 2.34 | 32.0 | 7.0 | 5.19e-05 | True |
| water8-ccpvtz-df/fock_matrix.call0008.json | 464 | 8 | 0.2202 | 0.0951 | 2.32 | 32.0 | 7.0 | 4.25e-05 | True |
| water8-ccpvtz-df/fock_matrix.call0016.json | 464 | 16 | 0.2216 | 0.0947 | 2.34 | 32.0 | 7.0 | 3.86e-05 | True |
| water8-ccpvtz-df/fock_matrix.call0021.json | 464 | 21 | 0.2189 | 0.0955 | 2.29 | 32.0 | 7.0 | 3.67e-05 | True |
