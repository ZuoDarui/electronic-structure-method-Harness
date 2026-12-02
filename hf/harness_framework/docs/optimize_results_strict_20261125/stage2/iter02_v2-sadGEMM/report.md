# Stage 2 iteration 2: v2-sadGEMM

Candidate `solution.py` (sha256 d49ab724ef66), accuracy **accepted** 31/31, max |dE| 1.5347723092418164e-12

Operator _sad_atomic_blocks: atomic exchange as one GEMM instead of einsum(optimize=True); density compared (factor is gauge-free).

Integrated sub-blocks: `_sad_atomic_blocks`

Operator-level boundary: **passed** (snapshot benches at precision-appropriate tolerance; identical SCF cycles on all cases; final energies within 1e-10 Eh)

- bench `_sad_atomic_blocks`: passed=True, 5 snapshots, 1.06x, tol {'atol': 1e-10, 'rtol': 1e-12}

### water8-ccpvtz-df

solve 4.79 s, 18 SCF cycles, nao=464, naux=568, peak RSS 1908 MB (after load 1908 MB), traced working-set peak 558 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `jk_occupied` | 20 | 3.346 | 69.9% | 3.390 | 70.8% | 10.6 |
| `_sad_atomic_blocks` | 1 | 0.730 | 15.2% | 0.741 | 15.5% | 55.4 |
| `numpy.linalg.eigh` | 334 | 0.229 | 4.8% | 0.229 | 4.8% | 1.7 |
| `solve` | 1 | 0.137 | 2.9% | 4.788 | 100.0% | 558.3 |
| `commutator` | 19 | 0.130 | 2.7% | 0.130 | 2.7% | 5.2 |
| `numpy.einsum` | 720 | 0.044 | 0.9% | 0.044 | 0.9% | 0.0 |
| `single_precision_tensor` | 8 | 0.042 | 0.9% | 0.042 | 0.9% | 489.2 |
| `pulay` | 18 | 0.038 | 0.8% | 0.041 | 0.9% | 17.3 |
| `density_from` | 20 | 0.034 | 0.7% | 0.034 | 0.7% | 3.4 |
| `diagonalize` | 19 | 0.032 | 0.7% | 0.233 | 4.9% | 3.4 |
| `_sym` | 637 | 0.012 | 0.3% | 0.012 | 0.3% | 1.8 |
| `canonicalize` | 1 | 0.005 | 0.1% | 0.013 | 0.3% | 4.9 |
| `fock_matrix` | 20 | 0.004 | 0.1% | 3.439 | 71.8% | 496.1 |
| `energy_of` | 19 | 0.002 | 0.0% | 0.002 | 0.0% | 1.7 |
| `_fractional_occupations` | 288 | 0.002 | 0.0% | 0.002 | 0.0% | 0.0 |

### water-ccpvdz-df

solve 0.01 s, 12 SCF cycles, nao=24, naux=71, peak RSS 75 MB (after load 37 MB), traced working-set peak 0 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `_sad_atomic_blocks` | 1 | 0.002 | 37.4% | 0.003 | 47.7% | 0.4 |
| `jk_occupied` | 14 | 0.001 | 17.3% | 0.001 | 20.2% | 0.1 |
| `numpy.linalg.eigh` | 55 | 0.001 | 16.4% | 0.001 | 16.4% | 0.0 |
| `pulay` | 12 | 0.001 | 9.7% | 0.001 | 10.1% | 0.1 |
| `_sym` | 115 | 0.000 | 4.0% | 0.000 | 4.0% | 0.0 |
| `solve` | 1 | 0.000 | 3.8% | 0.006 | 100.0% | 0.4 |
| `_fractional_occupations` | 36 | 0.000 | 3.3% | 0.000 | 3.3% | 0.0 |
| `numpy.einsum` | 70 | 0.000 | 2.9% | 0.000 | 2.9% | 0.0 |
| `commutator` | 13 | 0.000 | 1.2% | 0.000 | 1.2% | 0.0 |
| `fock_matrix` | 14 | 0.000 | 0.9% | 0.001 | 21.6% | 0.1 |
| `density_from` | 14 | 0.000 | 0.7% | 0.000 | 0.7% | 0.0 |
| `_atom_slices` | 1 | 0.000 | 0.6% | 0.000 | 0.6% | 0.0 |
| `orthogonalizer` | 1 | 0.000 | 0.6% | 0.000 | 3.2% | 0.0 |
| `diagonalize` | 13 | 0.000 | 0.5% | 0.001 | 8.7% | 0.0 |
| `energy_of` | 13 | 0.000 | 0.4% | 0.000 | 0.4% | 0.0 |

### Change vs previous iteration

| case | previous s | now s | speedup |
|---|---:|---:|---:|
| water8-ccpvtz-df | 4.85 | 4.79 | 1.01x |
| water-ccpvdz-df | 0.01 | 0.01 | 1.15x |
