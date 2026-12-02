# Stage 2 iteration 3: v3-sadgemm

Candidate `solution.py` (sha256 e90e83d97813), accuracy **accepted** 31/31, max |dE| 1.3926637620897964e-12

_sad_atomic_blocks: atomic exchange as one GEMM instead of einsum(optimize=True) (snapshot bench 1.09x, density identical to 5e-15; factor compared gauge-free); solve: float32 DF copy released after the switch. Rejected this round: jk GEMV charges (1.01x), jk32 GEMV (1.05x, noise), switch 3e-4 (+1 cycle) and 1e-4 (31 cycles).

Integrated sub-blocks: `_sad_atomic_blocks`, `solve`

### water8-ccpvtz-df

solve 4.30 s, 18 SCF cycles, nao=464, naux=568, peak RSS 1906 MB (after load 1906 MB), traced working-set peak 66 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `jk_occupied_fused` | 12 | 2.357 | 54.9% | 2.399 | 55.8% | 10.6 |
| `jk_occupied_fused32` | 8 | 0.777 | 18.1% | 0.845 | 19.7% | 495.8 |
| `_sad_atomic_blocks` | 1 | 0.368 | 8.6% | 0.384 | 8.9% | 55.5 |
| `numpy.linalg.eigh` | 334 | 0.236 | 5.5% | 0.236 | 5.5% | 6.9 |
| `solve` | 1 | 0.159 | 3.7% | 4.296 | 100.0% | 558.3 |
| `commutator` | 19 | 0.143 | 3.3% | 0.143 | 3.3% | 5.2 |
| `_single` | 8 | 0.056 | 1.3% | 0.056 | 1.3% | 489.2 |
| `numpy.einsum` | 720 | 0.054 | 1.2% | 0.054 | 1.2% | 0.0 |
| `pulay` | 18 | 0.048 | 1.1% | 0.051 | 1.2% | 17.3 |
| `density_from` | 20 | 0.038 | 0.9% | 0.038 | 0.9% | 3.4 |
| `diagonalize` | 19 | 0.035 | 0.8% | 0.238 | 5.5% | 6.9 |
| `_sym` | 637 | 0.012 | 0.3% | 0.012 | 0.3% | 1.8 |
| `canonicalize` | 1 | 0.005 | 0.1% | 0.014 | 0.3% | 7.4 |
| `fock_matrix` | 20 | 0.004 | 0.1% | 3.251 | 75.7% | 496.1 |
| `_fractional_occupations` | 288 | 0.003 | 0.1% | 0.003 | 0.1% | 0.0 |

### water-ccpvdz-df

solve 0.01 s, 12 SCF cycles, nao=24, naux=71, peak RSS 76 MB (after load 36 MB), traced working-set peak 0 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `_sad_atomic_blocks` | 1 | 0.002 | 29.6% | 0.002 | 42.0% | 0.4 |
| `numpy.linalg.eigh` | 55 | 0.001 | 19.6% | 0.001 | 19.6% | 0.0 |
| `jk_occupied_fused` | 14 | 0.001 | 16.9% | 0.001 | 20.6% | 0.1 |
| `pulay` | 12 | 0.001 | 11.5% | 0.001 | 11.9% | 0.1 |
| `_sym` | 115 | 0.000 | 4.4% | 0.000 | 4.4% | 0.0 |
| `solve` | 1 | 0.000 | 4.4% | 0.005 | 100.0% | 0.4 |
| `_fractional_occupations` | 36 | 0.000 | 3.9% | 0.000 | 3.9% | 0.0 |
| `numpy.einsum` | 70 | 0.000 | 3.7% | 0.000 | 3.7% | 0.0 |
| `commutator` | 13 | 0.000 | 1.3% | 0.000 | 1.3% | 0.0 |
| `fock_matrix` | 14 | 0.000 | 1.0% | 0.001 | 22.0% | 0.1 |
| `_atom_slices` | 1 | 0.000 | 0.9% | 0.000 | 0.9% | 0.0 |
| `density_from` | 14 | 0.000 | 0.7% | 0.000 | 0.7% | 0.0 |
| `orthogonalizer` | 1 | 0.000 | 0.7% | 0.000 | 4.3% | 0.0 |
| `diagonalize` | 13 | 0.000 | 0.5% | 0.001 | 9.5% | 0.0 |
| `energy_of` | 13 | 0.000 | 0.5% | 0.000 | 0.5% | 0.0 |

### Change vs previous iteration

| case | previous s | now s | speedup |
|---|---:|---:|---:|
| water8-ccpvtz-df | 4.38 | 4.30 | 1.02x |
| water-ccpvdz-df | 0.01 | 0.01 | 1.22x |
