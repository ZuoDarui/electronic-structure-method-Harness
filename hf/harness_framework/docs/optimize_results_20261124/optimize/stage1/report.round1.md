# Stage 1: pure-algorithm comparison

Rules: one BLAS/OpenMP thread; NumPy/SciPy only (AST import guard); no GPU, threads or processes; same accuracy gate and tolerances as M1/M2; efficiency = solve() wall time; SCF cycles, J/K builds and memory reported

Winner (fastest accepted on `water8-ccpvtz-df`): **A1-occK**

## water8-ccpvtz-df

| variant | algorithm | accuracy | solve s (best) | speedup | SCF cycles | J/K builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | generated baseline: DF-K from density O(naux n^3); core guess; Pulay DIIS | accepted 31/31 | 57.78 | 1.00x | 22 | 24 | 57.00 | 3106 | 59 |
| A1-occK | DF-K from occupied orbitals O(naux n^2 nocc); core guess; Pulay DIIS | accepted 31/31 | 5.82 | 9.92x | 22 | 24 | 5.04 | 3121 | 69 |
| A2-occK-SAD | A1 + SAD guess (atomic blocks, embedded J) | accepted 31/31 | 7.66 | 7.54x | 18 | 21 | 5.13 | 1907 | 73 |
| A3-occK-SAD-ADIIS | A2 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 7.72 | 7.48x | 17 | 20 | 5.00 | 1907 | 73 |

## water-ccpvdz-df

| variant | algorithm | accuracy | solve s (best) | speedup | SCF cycles | J/K builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | generated baseline: DF-K from density O(naux n^3); core guess; Pulay DIIS | accepted 31/31 | 0.00 | - | 14 | 16 | 0.00 | 3106 | 0 |
| A1-occK | DF-K from occupied orbitals O(naux n^2 nocc); core guess; Pulay DIIS | accepted 31/31 | 0.00 | - | 14 | 16 | 0.00 | 76 | 0 |
| A2-occK-SAD | A1 + SAD guess (atomic blocks, embedded J) | accepted 31/31 | 0.01 | - | 12 | 15 | 0.00 | 77 | 0 |
| A3-occK-SAD-ADIIS | A2 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 0.01 | - | 13 | 16 | 0.00 | 77 | 0 |

## n2-ccpvdz-exact

| variant | algorithm | accuracy | solve s (best) | speedup | SCF cycles | J/K builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | generated baseline: DF-K from density O(naux n^3); core guess; Pulay DIIS | accepted 31/31 | 0.01 | - | 13 | 15 | 0.01 | 3106 | 0 |
| A1-occK | DF-K from occupied orbitals O(naux n^2 nocc); core guess; Pulay DIIS | accepted 31/31 | 0.01 | - | 13 | 15 | 0.01 | 86 | 0 |
| A2-occK-SAD | A1 + SAD guess (atomic blocks, embedded J) | accepted 31/31 | 0.02 | - | 11 | 14 | 0.01 | 86 | 0 |
| A3-occK-SAD-ADIIS | A2 + ADIIS far from convergence, DIIS near it | accepted 31/31 | 0.02 | - | 11 | 14 | 0.01 | 87 | 0 |

Accuracy: unchanged single-shot gate (30 small-molecule cases + water8/cc-pVTZ DF) against PySCF.
Timing: solve() only, fresh process, one BLAS/OpenMP thread, best of repeats; problem loading excluded.
