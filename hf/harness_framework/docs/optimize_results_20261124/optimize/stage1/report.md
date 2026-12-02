# Stage 1: pure-algorithm comparison

Rules: one BLAS/OpenMP thread; NumPy/SciPy only (AST import guard); no GPU, threads or processes; same accuracy gate and tolerances as M1/M2; efficiency = solve() wall time; SCF cycles, J/K builds and memory reported

Winner (fastest accepted on `water8-ccpvtz-df`): **A4-occK-blockSAD**

## water8-ccpvtz-df

| variant | algorithm | accuracy | solve s (best) | speedup | SCF cycles | J/K builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | generated baseline: DF-K from density O(naux n^3); core guess; Pulay DIIS | accepted 31/31 | 70.533 | 1.00x | 22 | 24 | 69.56 | 1907 | 59 |
| A1-occK | DF-K from occupied orbitals O(naux n^2 nocc); core guess; Pulay DIIS | accepted 31/31 | 6.531 | 10.80x | 22 | 24 | 5.66 | 1907 | 69 |
| A2-occK-SAD | A1 + SAD guess (atomic blocks, embedded J) | accepted 31/31 | 8.540 | 8.26x | 18 | 21 | 5.70 | 1907 | 73 |
| A3-occK-SAD-ADIIS | A2 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 8.139 | 8.67x | 17 | 20 | 5.36 | 1907 | 73 |
| A4-occK-blockSAD | A1 + SAD guess evaluated on atomic DF blocks only | accepted 31/31 | 5.906 | 11.94x | 18 | 21 | 4.73 | 1907 | 73 |
| A5-occK-blockSAD-ADIIS | A4 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 6.346 | 11.11x | 17 | 20 | 5.03 | 1907 | 73 |

## water-ccpvdz-df

| variant | algorithm | accuracy | solve s (best) | speedup | SCF cycles | J/K builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | generated baseline: DF-K from density O(naux n^3); core guess; Pulay DIIS | accepted 31/31 | 0.006 | 1.00x | 14 | 16 | 0.00 | 37 | 0 |
| A1-occK | DF-K from occupied orbitals O(naux n^2 nocc); core guess; Pulay DIIS | accepted 31/31 | 0.003 | 1.83x | 14 | 16 | 0.00 | 76 | 0 |
| A2-occK-SAD | A1 + SAD guess (atomic blocks, embedded J) | accepted 31/31 | 0.007 | 0.86x | 12 | 15 | 0.00 | 77 | 0 |
| A3-occK-SAD-ADIIS | A2 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 0.009 | 0.66x | 13 | 16 | 0.00 | 77 | 0 |
| A4-occK-blockSAD | A1 + SAD guess evaluated on atomic DF blocks only | accepted 31/31 | 0.006 | 0.92x | 12 | 15 | 0.00 | 77 | 0 |
| A5-occK-blockSAD-ADIIS | A4 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 0.008 | 0.72x | 13 | 16 | 0.00 | 77 | 0 |

## n2-ccpvdz-exact

| variant | algorithm | accuracy | solve s (best) | speedup | SCF cycles | J/K builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | generated baseline: DF-K from density O(naux n^3); core guess; Pulay DIIS | accepted 31/31 | 0.011 | 1.00x | 13 | 15 | 0.01 | 46 | 0 |
| A1-occK | DF-K from occupied orbitals O(naux n^2 nocc); core guess; Pulay DIIS | accepted 31/31 | 0.010 | 1.07x | 13 | 15 | 0.01 | 85 | 0 |
| A2-occK-SAD | A1 + SAD guess (atomic blocks, embedded J) | accepted 31/31 | 0.016 | 0.66x | 11 | 14 | 0.01 | 86 | 0 |
| A3-occK-SAD-ADIIS | A2 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 0.017 | 0.61x | 11 | 14 | 0.01 | 86 | 0 |
| A4-occK-blockSAD | A1 + SAD guess evaluated on atomic DF blocks only | accepted 31/31 | 0.019 | 0.56x | 11 | 14 | 0.01 | 86 | 0 |
| A5-occK-blockSAD-ADIIS | A4 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 0.017 | 0.62x | 11 | 14 | 0.01 | 86 | 0 |

Accuracy: unchanged single-shot gate (30 small-molecule cases + water8/cc-pVTZ DF) against PySCF.
Timing: solve() only, fresh process, one BLAS/OpenMP thread, best of repeats; problem loading excluded.
