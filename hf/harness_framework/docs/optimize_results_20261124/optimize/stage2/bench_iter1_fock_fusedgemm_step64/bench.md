# Sub-block bench: `fock_matrix`

Passed: **True** on 32 snapshots; aggregate speedup 1.09x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| formaldehyde-631g-df/fock_matrix.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 1.27 | 0.3 | 0.3 | 3.55e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 1.07 | 0.3 | 0.3 | 1.24e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 1.06 | 0.3 | 0.3 | 1.07e-14 | True |
| formaldehyde-631g-df/fock_matrix.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 0.99 | 0.3 | 0.3 | 5.33e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 0.94 | 0.3 | 0.3 | 5.33e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 0.99 | 0.3 | 0.3 | 7.11e-15 | True |
| formaldehyde-631g-df/fock_matrix.call0017.json | 22 | 17 | 0.0001 | 0.0001 | 1.00 | 0.3 | 0.3 | 1.07e-14 | True |
| h2-stretched-631g-df/fock_matrix.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.68 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.68 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.71 | 0.0 | 0.0 | 1.11e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.70 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.70 | 0.0 | 0.0 | 2.22e-16 | True |
| h2-stretched-631g-df/fock_matrix.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.70 | 0.0 | 0.0 | 2.22e-16 | True |
| n2-ccpvdz-df/fock_matrix.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 1.02 | 0.4 | 0.4 | 3.55e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 0.93 | 0.3 | 0.3 | 3.55e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 0.91 | 0.3 | 0.3 | 3.55e-15 | True |
| n2-ccpvdz-df/fock_matrix.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 0.90 | 0.3 | 0.3 | 1.07e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 0.99 | 0.3 | 0.3 | 1.42e-14 | True |
| n2-ccpvdz-df/fock_matrix.call0014.json | 28 | 14 | 0.0001 | 0.0001 | 0.88 | 0.3 | 0.3 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0001.json | 24 | 1 | 0.0000 | 0.0000 | 0.87 | 0.2 | 0.2 | 5.33e-15 | True |
| water-ccpvdz-df/fock_matrix.call0002.json | 24 | 2 | 0.0000 | 0.0000 | 0.86 | 0.1 | 0.1 | 1.78e-15 | True |
| water-ccpvdz-df/fock_matrix.call0003.json | 24 | 3 | 0.0000 | 0.0000 | 0.82 | 0.1 | 0.1 | 3.55e-15 | True |
| water-ccpvdz-df/fock_matrix.call0004.json | 24 | 4 | 0.0000 | 0.0000 | 0.83 | 0.1 | 0.1 | 1.78e-14 | True |
| water-ccpvdz-df/fock_matrix.call0008.json | 24 | 8 | 0.0000 | 0.0000 | 0.83 | 0.1 | 0.1 | 7.11e-15 | True |
| water-ccpvdz-df/fock_matrix.call0015.json | 24 | 15 | 0.0000 | 0.0000 | 0.80 | 0.1 | 0.1 | 1.42e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0001.json | 464 | 1 | 0.2789 | 0.2418 | 1.15 | 37.7 | 37.7 | 3.91e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0002.json | 464 | 2 | 0.2340 | 0.2168 | 1.08 | 32.0 | 32.0 | 9.59e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0003.json | 464 | 3 | 0.2290 | 0.2133 | 1.07 | 32.0 | 32.0 | 7.82e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0004.json | 464 | 4 | 0.2326 | 0.2161 | 1.08 | 32.0 | 32.0 | 6.04e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0008.json | 464 | 8 | 0.2333 | 0.2175 | 1.07 | 32.0 | 32.0 | 7.46e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0016.json | 464 | 16 | 0.2352 | 0.2191 | 1.07 | 32.0 | 32.0 | 7.82e-14 | True |
| water8-ccpvtz-df/fock_matrix.call0021.json | 464 | 21 | 0.2355 | 0.2151 | 1.09 | 32.0 | 32.0 | 4.97e-14 | True |
