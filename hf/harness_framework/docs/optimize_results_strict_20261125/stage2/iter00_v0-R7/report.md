# Stage 2 iteration 0: v0-R7

Candidate `solution.py` (sha256 d1052edfe01c), accuracy **accepted** 31/31, max |dE| 1.5347723092418164e-12

Stage 1 winner R7, unchanged.

Stage 1 winner `R7-occK-SADblock-noRebuild-mixed`, byte-identical: **True**

### water8-ccpvtz-df

solve 5.11 s, 18 SCF cycles, nao=464, naux=568, peak RSS 1908 MB (after load 1908 MB), traced working-set peak 558 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `exchange_occupied` | 20 | 3.053 | 59.8% | 3.053 | 59.8% | 30.2 |
| `coulomb` | 20 | 0.621 | 12.2% | 0.621 | 12.2% | 1.7 |
| `_sad_atomic_blocks` | 1 | 0.539 | 10.5% | 0.768 | 15.0% | 59.5 |
| `numpy.linalg.eigh` | 334 | 0.229 | 4.5% | 0.229 | 4.5% | 1.7 |
| `numpy.einsum` | 288 | 0.217 | 4.2% | 0.217 | 4.2% | 8.2 |
| `solve` | 1 | 0.139 | 2.7% | 5.110 | 100.0% | 558.3 |
| `commutator` | 19 | 0.131 | 2.6% | 0.131 | 2.6% | 5.2 |
| `pulay` | 18 | 0.042 | 0.8% | 0.045 | 0.9% | 17.3 |
| `single_precision_tensor` | 8 | 0.042 | 0.8% | 0.042 | 0.8% | 489.2 |
| `density_from` | 20 | 0.034 | 0.7% | 0.034 | 0.7% | 3.4 |
| `diagonalize` | 19 | 0.032 | 0.6% | 0.231 | 4.5% | 3.4 |
| `_sym` | 637 | 0.013 | 0.2% | 0.013 | 0.2% | 1.8 |
| `fock_matrix` | 20 | 0.005 | 0.1% | 3.728 | 73.0% | 508.1 |
| `canonicalize` | 1 | 0.005 | 0.1% | 0.014 | 0.3% | 4.9 |
| `jk_occupied32` | 8 | 0.002 | 0.0% | 0.947 | 18.5% | 508.1 |

### water-ccpvdz-df

solve 0.01 s, 12 SCF cycles, nao=24, naux=71, peak RSS 74 MB (after load 37 MB), traced working-set peak 1 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `_sad_atomic_blocks` | 1 | 0.002 | 33.0% | 0.004 | 60.6% | 0.5 |
| `numpy.einsum` | 36 | 0.001 | 16.7% | 0.001 | 16.7% | 0.2 |
| `numpy.linalg.eigh` | 55 | 0.001 | 16.0% | 0.001 | 16.0% | 0.0 |
| `pulay` | 12 | 0.001 | 8.9% | 0.001 | 9.3% | 0.1 |
| `exchange_occupied` | 14 | 0.000 | 6.7% | 0.000 | 6.7% | 0.2 |
| `_sym` | 115 | 0.000 | 4.2% | 0.000 | 4.2% | 0.0 |
| `solve` | 1 | 0.000 | 3.6% | 0.006 | 100.0% | 0.5 |
| `_fractional_occupations` | 36 | 0.000 | 3.5% | 0.000 | 3.5% | 0.0 |
| `coulomb` | 14 | 0.000 | 1.8% | 0.000 | 1.8% | 0.0 |
| `commutator` | 13 | 0.000 | 1.1% | 0.000 | 1.1% | 0.0 |
| `fock_matrix` | 14 | 0.000 | 0.8% | 0.001 | 10.2% | 0.2 |
| `orthogonalizer` | 1 | 0.000 | 0.7% | 0.000 | 3.3% | 0.0 |
| `_atom_slices` | 1 | 0.000 | 0.7% | 0.000 | 0.7% | 0.0 |
| `density_from` | 14 | 0.000 | 0.6% | 0.000 | 0.6% | 0.0 |
| `diagonalize` | 13 | 0.000 | 0.5% | 0.000 | 7.9% | 0.0 |
