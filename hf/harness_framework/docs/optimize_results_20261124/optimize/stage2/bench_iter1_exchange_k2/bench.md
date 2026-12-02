# Sub-block bench: `exchange_occupied`

Passed: **True** on 32 snapshots; aggregate speedup 0.92x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| snapshots/exchange_occupied.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 1.17 | 0.3 | 0.2 | 1.33e-15 | True |
| snapshots/exchange_occupied.call0002.json | 22 | 2 | 0.0001 | 0.0000 | 1.18 | 0.3 | 0.2 | 8.88e-16 | True |
| snapshots/exchange_occupied.call0003.json | 22 | 3 | 0.0001 | 0.0000 | 1.16 | 0.3 | 0.2 | 1.22e-15 | True |
| snapshots/exchange_occupied.call0004.json | 22 | 4 | 0.0001 | 0.0000 | 1.07 | 0.3 | 0.2 | 1.11e-15 | True |
| snapshots/exchange_occupied.call0008.json | 22 | 8 | 0.0001 | 0.0000 | 1.16 | 0.3 | 0.2 | 8.88e-16 | True |
| snapshots/exchange_occupied.call0016.json | 22 | 16 | 0.0000 | 0.0000 | 1.16 | 0.3 | 0.2 | 9.99e-16 | True |
| snapshots/exchange_occupied.call0017.json | 22 | 17 | 0.0000 | 0.0000 | 1.12 | 0.3 | 0.2 | 1.11e-15 | True |
| snapshots/exchange_occupied.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.44 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.40 | 0.0 | 0.0 | 2.22e-16 | True |
| snapshots/exchange_occupied.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.38 | 0.0 | 0.0 | 2.22e-16 | True |
| snapshots/exchange_occupied.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.40 | 0.0 | 0.0 | 2.22e-16 | True |
| snapshots/exchange_occupied.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.45 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.40 | 0.0 | 0.0 | 1.11e-16 | True |
| snapshots/exchange_occupied.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 1.18 | 0.4 | 0.2 | 5.55e-16 | True |
| snapshots/exchange_occupied.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 1.03 | 0.3 | 0.2 | 7.77e-16 | True |
| snapshots/exchange_occupied.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 1.08 | 0.3 | 0.2 | 5.55e-16 | True |
| snapshots/exchange_occupied.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 1.05 | 0.3 | 0.2 | 8.88e-16 | True |
| snapshots/exchange_occupied.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 1.04 | 0.3 | 0.2 | 6.66e-16 | True |
| snapshots/exchange_occupied.call0014.json | 28 | 14 | 0.0001 | 0.0001 | 1.05 | 0.3 | 0.2 | 1.11e-15 | True |
| snapshots/exchange_occupied.call0001.json | 24 | 1 | 0.0000 | 0.0000 | 1.11 | 0.2 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0002.json | 24 | 2 | 0.0000 | 0.0000 | 0.93 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0003.json | 24 | 3 | 0.0000 | 0.0000 | 0.91 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0004.json | 24 | 4 | 0.0000 | 0.0000 | 1.01 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0008.json | 24 | 8 | 0.0000 | 0.0000 | 1.02 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0015.json | 24 | 15 | 0.0000 | 0.0000 | 0.99 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0001.json | 464 | 1 | 0.2388 | 0.2410 | 0.99 | 35.9 | 24.7 | 3.55e-15 | True |
| snapshots/exchange_occupied.call0002.json | 464 | 2 | 0.1845 | 0.2246 | 0.82 | 30.2 | 20.9 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0003.json | 464 | 3 | 0.2131 | 0.2389 | 0.89 | 30.2 | 20.9 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0004.json | 464 | 4 | 0.2186 | 0.2357 | 0.93 | 30.2 | 20.9 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0008.json | 464 | 8 | 0.2239 | 0.2380 | 0.94 | 30.2 | 20.9 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0016.json | 464 | 16 | 0.2154 | 0.2380 | 0.90 | 30.2 | 20.9 | 7.11e-15 | True |
| snapshots/exchange_occupied.call0021.json | 464 | 21 | 0.2135 | 0.2299 | 0.93 | 30.2 | 20.9 | 7.11e-15 | True |
