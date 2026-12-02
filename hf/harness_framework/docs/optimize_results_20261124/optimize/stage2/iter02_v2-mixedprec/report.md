# Stage 2 iteration 2: v2-mixedprec

Candidate `solution.py` (sha256 a15f73285138), accuracy **accepted** 31/31, max |dE| 1.3926637620897964e-12

fock_matrix: float32 fused J/K (snapshot bench 2.3x on water8, Fock error ~5e-5) used only for nao>=200 while ||FDS-SDF||>1e-3, float64 afterwards; solve: redundant final Fock rebuild removed (canonical rotation preserves D).

Integrated sub-blocks: `fock_matrix`, `solve`

### water8-ccpvtz-df

solve 4.38 s, 18 SCF cycles, nao=464, naux=568, peak RSS 2251 MB (after load 1907 MB), traced working-set peak 555 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `jk_occupied_fused` | 12 | 2.339 | 53.4% | 2.383 | 54.4% | 10.6 |
| `jk_occupied_fused32` | 8 | 0.800 | 18.3% | 0.920 | 21.0% | 495.8 |
| `numpy.einsum` | 1008 | 0.314 | 7.2% | 0.314 | 7.2% | 8.2 |
| `numpy.linalg.eigh` | 334 | 0.236 | 5.4% | 0.236 | 5.4% | 6.9 |
| `solve` | 1 | 0.152 | 3.5% | 4.380 | 100.0% | 565.2 |
| `commutator` | 19 | 0.141 | 3.2% | 0.141 | 3.2% | 5.2 |
| `_sad_atomic_blocks` | 1 | 0.139 | 3.2% | 0.414 | 9.5% | 59.5 |
| `_single` | 8 | 0.106 | 2.4% | 0.106 | 2.4% | 489.2 |
| `pulay` | 18 | 0.053 | 1.2% | 0.056 | 1.3% | 17.3 |
| `density_from` | 20 | 0.037 | 0.8% | 0.037 | 0.8% | 3.4 |
| `diagonalize` | 19 | 0.035 | 0.8% | 0.236 | 5.4% | 6.9 |
| `_sym` | 637 | 0.012 | 0.3% | 0.012 | 0.3% | 1.8 |
| `canonicalize` | 1 | 0.005 | 0.1% | 0.014 | 0.3% | 7.4 |
| `fock_matrix` | 20 | 0.004 | 0.1% | 3.311 | 75.6% | 496.1 |
| `_fractional_occupations` | 288 | 0.003 | 0.1% | 0.003 | 0.1% | 0.0 |

### water-ccpvdz-df

solve 0.01 s, 12 SCF cycles, nao=24, naux=71, peak RSS 76 MB (after load 35 MB), traced working-set peak 0 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `_sad_atomic_blocks` | 1 | 0.002 | 23.8% | 0.003 | 48.7% | 0.5 |
| `numpy.linalg.eigh` | 55 | 0.001 | 18.1% | 0.001 | 18.1% | 0.0 |
| `numpy.einsum` | 106 | 0.001 | 15.8% | 0.001 | 15.8% | 0.2 |
| `jk_occupied_fused` | 14 | 0.001 | 14.9% | 0.001 | 18.0% | 0.1 |
| `pulay` | 12 | 0.001 | 9.7% | 0.001 | 10.1% | 0.1 |
| `_sym` | 115 | 0.000 | 4.3% | 0.000 | 4.3% | 0.0 |
| `solve` | 1 | 0.000 | 4.0% | 0.007 | 100.0% | 0.5 |
| `_fractional_occupations` | 36 | 0.000 | 3.8% | 0.000 | 3.8% | 0.0 |
| `commutator` | 13 | 0.000 | 1.1% | 0.000 | 1.1% | 0.0 |
| `fock_matrix` | 14 | 0.000 | 0.8% | 0.001 | 19.3% | 0.1 |
| `_atom_slices` | 1 | 0.000 | 0.8% | 0.000 | 0.8% | 0.0 |
| `orthogonalizer` | 1 | 0.000 | 0.8% | 0.000 | 3.5% | 0.0 |
| `density_from` | 14 | 0.000 | 0.6% | 0.000 | 0.6% | 0.0 |
| `diagonalize` | 13 | 0.000 | 0.5% | 0.001 | 8.9% | 0.0 |
| `energy_of` | 13 | 0.000 | 0.4% | 0.000 | 0.4% | 0.0 |

### Change vs previous iteration

| case | previous s | now s | speedup |
|---|---:|---:|---:|
| water8-ccpvtz-df | 5.12 | 4.38 | 1.17x |
| water-ccpvdz-df | 0.01 | 0.01 | 0.88x |
