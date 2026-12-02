# Stage 2 ledger

| iter | label | accuracy | integrated | water-ccpvdz-df s | water8-ccpvtz-df s | top sub-block (self share, slowest case) |
|---|---|---|---|---:|---:|---|
| 0 | v0-A4 | accepted 31/31 | - | 0.01 | 6.85 | water8-ccpvtz-df: `exchange_occupied` 65% |
| 1 | v1-fusedJK | accepted 31/31 | fock_matrix | 0.01 | 5.12 | water8-ccpvtz-df: `jk_occupied_fused` 79% |
| 2 | v2-mixedprec | accepted 31/31 | fock_matrix, solve | 0.01 | 4.38 | water8-ccpvtz-df: `jk_occupied_fused` 53% |
| 3 | v3-sadgemm | accepted 31/31 | _sad_atomic_blocks, solve | 0.01 | 4.30 | water8-ccpvtz-df: `jk_occupied_fused` 55% |
