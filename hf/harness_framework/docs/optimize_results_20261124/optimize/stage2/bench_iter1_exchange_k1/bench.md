# Sub-block bench: `exchange_occupied`

Passed: **True** on 32 snapshots; aggregate speedup 1.02x

| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| snapshots/exchange_occupied.call0001.json | 22 | 1 | 0.0001 | 0.0001 | 0.95 | 0.3 | 0.3 | 1.33e-15 | True |
| snapshots/exchange_occupied.call0002.json | 22 | 2 | 0.0001 | 0.0001 | 0.94 | 0.3 | 0.3 | 8.88e-16 | True |
| snapshots/exchange_occupied.call0003.json | 22 | 3 | 0.0001 | 0.0001 | 1.00 | 0.3 | 0.3 | 1.22e-15 | True |
| snapshots/exchange_occupied.call0004.json | 22 | 4 | 0.0001 | 0.0001 | 0.98 | 0.3 | 0.3 | 1.11e-15 | True |
| snapshots/exchange_occupied.call0008.json | 22 | 8 | 0.0001 | 0.0001 | 1.02 | 0.3 | 0.3 | 8.88e-16 | True |
| snapshots/exchange_occupied.call0016.json | 22 | 16 | 0.0001 | 0.0001 | 1.02 | 0.3 | 0.3 | 9.99e-16 | True |
| snapshots/exchange_occupied.call0017.json | 22 | 17 | 0.0001 | 0.0001 | 0.98 | 0.3 | 0.3 | 1.11e-15 | True |
| snapshots/exchange_occupied.call0001.json | 4 | 1 | 0.0000 | 0.0000 | 0.45 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0002.json | 4 | 2 | 0.0000 | 0.0000 | 0.41 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0003.json | 4 | 3 | 0.0000 | 0.0000 | 0.36 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0004.json | 4 | 4 | 0.0000 | 0.0000 | 0.40 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0008.json | 4 | 8 | 0.0000 | 0.0000 | 0.40 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0012.json | 4 | 12 | 0.0000 | 0.0000 | 0.38 | 0.0 | 0.0 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0001.json | 28 | 1 | 0.0001 | 0.0001 | 1.03 | 0.4 | 0.4 | 5.55e-16 | True |
| snapshots/exchange_occupied.call0002.json | 28 | 2 | 0.0001 | 0.0001 | 0.95 | 0.3 | 0.3 | 6.66e-16 | True |
| snapshots/exchange_occupied.call0003.json | 28 | 3 | 0.0001 | 0.0001 | 1.04 | 0.3 | 0.3 | 7.77e-16 | True |
| snapshots/exchange_occupied.call0004.json | 28 | 4 | 0.0001 | 0.0001 | 1.05 | 0.3 | 0.3 | 8.88e-16 | True |
| snapshots/exchange_occupied.call0008.json | 28 | 8 | 0.0001 | 0.0001 | 0.99 | 0.3 | 0.3 | 6.11e-16 | True |
| snapshots/exchange_occupied.call0014.json | 28 | 14 | 0.0001 | 0.0001 | 1.12 | 0.3 | 0.3 | 1.11e-15 | True |
| snapshots/exchange_occupied.call0001.json | 24 | 1 | 0.0000 | 0.0000 | 1.14 | 0.2 | 0.2 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0002.json | 24 | 2 | 0.0000 | 0.0000 | 0.93 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0003.json | 24 | 3 | 0.0000 | 0.0000 | 0.92 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0004.json | 24 | 4 | 0.0000 | 0.0000 | 0.85 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0008.json | 24 | 8 | 0.0000 | 0.0000 | 0.87 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0015.json | 24 | 15 | 0.0000 | 0.0000 | 0.84 | 0.1 | 0.1 | 0.00e+00 | True |
| snapshots/exchange_occupied.call0001.json | 464 | 1 | 0.2144 | 0.2118 | 1.01 | 35.9 | 35.9 | 3.55e-15 | True |
| snapshots/exchange_occupied.call0002.json | 464 | 2 | 0.2149 | 0.2152 | 1.00 | 30.2 | 30.2 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0003.json | 464 | 3 | 0.2200 | 0.2119 | 1.04 | 30.2 | 30.2 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0004.json | 464 | 4 | 0.2186 | 0.2151 | 1.02 | 30.2 | 30.2 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0008.json | 464 | 8 | 0.2174 | 0.2143 | 1.01 | 30.2 | 30.2 | 5.33e-15 | True |
| snapshots/exchange_occupied.call0016.json | 464 | 16 | 0.2182 | 0.2147 | 1.02 | 30.2 | 30.2 | 7.11e-15 | True |
| snapshots/exchange_occupied.call0021.json | 464 | 21 | 0.2206 | 0.2181 | 1.01 | 30.2 | 30.2 | 7.11e-15 | True |
