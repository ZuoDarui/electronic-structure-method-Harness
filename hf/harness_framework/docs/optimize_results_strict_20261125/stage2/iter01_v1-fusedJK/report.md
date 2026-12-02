# Stage 2 iteration 1: v1-fusedJK

Candidate `solution.py` (sha256 d0b46f32ee76), accuracy **accepted** 31/31, max |dE| 1.5347723092418164e-12

Operators jk_occupied and jk_occupied32: J and K fused into one pass over the DF tensor (FUSED_STEP=16).

Integrated sub-blocks: `jk_occupied`, `jk_occupied32`

Operator-level boundary: **passed** (snapshot benches at precision-appropriate tolerance; identical SCF cycles on all cases; final energies within 1e-10 Eh)

- bench `jk_occupied`: passed=True, 31 snapshots, 1.08x, tol {'atol': 1e-10, 'rtol': 1e-12}
- bench `jk_occupied32`: passed=True, 6 snapshots, 1.10x, tol {'atol': 1e-06, 'rtol': 1e-05}

### water8-ccpvtz-df

solve 4.85 s, 18 SCF cycles, nao=464, naux=568, peak RSS 1907 MB (after load 1907 MB), traced working-set peak 558 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `jk_occupied` | 20 | 3.361 | 69.2% | 3.406 | 70.2% | 10.6 |
| `_sad_atomic_blocks` | 1 | 0.553 | 11.4% | 0.790 | 16.3% | 59.5 |
| `numpy.einsum` | 1008 | 0.268 | 5.5% | 0.268 | 5.5% | 8.2 |
| `numpy.linalg.eigh` | 334 | 0.230 | 4.7% | 0.230 | 4.7% | 1.7 |
| `solve` | 1 | 0.137 | 2.8% | 4.854 | 100.0% | 558.3 |
| `commutator` | 19 | 0.130 | 2.7% | 0.130 | 2.7% | 5.2 |
| `single_precision_tensor` | 8 | 0.043 | 0.9% | 0.043 | 0.9% | 489.2 |
| `pulay` | 18 | 0.039 | 0.8% | 0.042 | 0.9% | 17.3 |
| `density_from` | 20 | 0.034 | 0.7% | 0.034 | 0.7% | 3.4 |
| `diagonalize` | 19 | 0.032 | 0.7% | 0.232 | 4.8% | 3.4 |
| `_sym` | 637 | 0.012 | 0.3% | 0.012 | 0.3% | 1.8 |
| `canonicalize` | 1 | 0.005 | 0.1% | 0.013 | 0.3% | 4.9 |
| `fock_matrix` | 20 | 0.004 | 0.1% | 3.458 | 71.2% | 496.1 |
| `_fractional_occupations` | 288 | 0.002 | 0.0% | 0.002 | 0.0% | 0.0 |
| `energy_of` | 19 | 0.002 | 0.0% | 0.002 | 0.0% | 1.7 |

### water-ccpvdz-df

solve 0.01 s, 12 SCF cycles, nao=24, naux=71, peak RSS 75 MB (after load 37 MB), traced working-set peak 1 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `_sad_atomic_blocks` | 1 | 0.002 | 29.8% | 0.004 | 54.8% | 0.5 |
| `numpy.einsum` | 106 | 0.001 | 17.8% | 0.001 | 17.8% | 0.2 |
| `jk_occupied` | 14 | 0.001 | 15.0% | 0.001 | 17.6% | 0.1 |
| `numpy.linalg.eigh` | 55 | 0.001 | 14.4% | 0.001 | 14.4% | 0.0 |
| `pulay` | 12 | 0.001 | 8.4% | 0.001 | 8.8% | 0.1 |
| `_sym` | 115 | 0.000 | 3.5% | 0.000 | 3.5% | 0.0 |
| `solve` | 1 | 0.000 | 3.3% | 0.007 | 100.0% | 0.5 |
| `_fractional_occupations` | 36 | 0.000 | 3.2% | 0.000 | 3.2% | 0.0 |
| `commutator` | 13 | 0.000 | 1.0% | 0.000 | 1.0% | 0.0 |
| `fock_matrix` | 14 | 0.000 | 0.8% | 0.001 | 18.7% | 0.1 |
| `_atom_slices` | 1 | 0.000 | 0.6% | 0.000 | 0.6% | 0.0 |
| `density_from` | 14 | 0.000 | 0.6% | 0.000 | 0.6% | 0.0 |
| `orthogonalizer` | 1 | 0.000 | 0.5% | 0.000 | 2.7% | 0.0 |
| `diagonalize` | 13 | 0.000 | 0.4% | 0.000 | 7.3% | 0.0 |
| `energy_of` | 13 | 0.000 | 0.3% | 0.000 | 0.3% | 0.0 |

### Change vs previous iteration

| case | previous s | now s | speedup |
|---|---:|---:|---:|
| water8-ccpvtz-df | 5.11 | 4.85 | 1.05x |
| water-ccpvdz-df | 0.01 | 0.01 | 0.92x |
