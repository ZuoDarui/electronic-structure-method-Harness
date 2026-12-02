# Stage 1: pure-algorithm comparison

Rules: algorithm variants = one template + switches (byte-verified); one BLAS/OpenMP thread; NumPy/SciPy only (AST import guard); no GPU, threads or processes; same accuracy gate and tolerances as M1/M2; efficiency = solve() wall time, best of repeats; SCF cycles, Fock builds and memory reported

Boundary check: **passed** — every algorithm variant is `make_variants.py` (sha256 d8c0a0a41976) rendered with its switches (k_algo, guess, accel, final_rebuild, precision); operator code is identical.

Winner (fastest accepted on `water8-ccpvtz-df`): **R7-occK-SADblock-noRebuild-mixed**

## water8-ccpvtz-df

| variant | role | algorithm | accuracy | solve s (best) | speedup | SCF cycles | Fock builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | implementation_reference | harness-generated program; same algorithm as R0 (K from density, core guess, DIIS, final rebuild, fp64) | accepted 31/31 | 54.265 | 0.99x | 22 | 24 | 53.52 | 1908 | 217 |
| R0-densK | algorithm | A0's algorithm: K from the density, core guess, DIIS, final rebuild, float64. | accepted 31/31 | 53.936 | 1.00x | 22 | 24 | 53.20 | 1907 | 396 |
| R1-occK | algorithm | R0 with K from occupied orbitals. | accepted 31/31 | 6.297 | 8.57x | 22 | 24 | 5.55 | 1907 | 92 |
| R2-occK-SADfull | algorithm | R1 + SAD guess on the full DF tensor. | accepted 31/31 | 7.516 | 7.18x | 18 | 21 | 4.86 | 1907 | 96 |
| R3-occK-SADblock | algorithm | R1 + SAD guess on atomic DF blocks. | accepted 31/31 | 6.280 | 8.59x | 18 | 21 | 4.88 | 1908 | 96 |
| R4-occK-SADblock-ADIIS | algorithm | R3 + ADIIS/DIIS. | accepted 31/31 | 5.996 | 9.00x | 17 | 20 | 4.64 | 1907 | 96 |
| R5-occK-SADblock-noRebuild | algorithm | R3 without the final Fock rebuild. | accepted 31/31 | 6.049 | 8.92x | 18 | 20 | 4.66 | 1908 | 92 |
| R6-occK-SADblock-mixed | algorithm | R3 + mixed float32/float64 SCF. | accepted 31/31 | 5.334 | 10.11x | 18 | 21 | 3.95 | 1908 | 558 |
| R7-occK-SADblock-noRebuild-mixed | algorithm | R3 without the final rebuild + mixed float32/float64 SCF. | accepted 31/31 | 5.078 | 10.62x | 18 | 20 | 3.70 | 1907 | 558 |

## water-ccpvdz-df

| variant | role | algorithm | accuracy | solve s (best) | speedup | SCF cycles | Fock builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | implementation_reference | harness-generated program; same algorithm as R0 (K from density, core guess, DIIS, final rebuild, fp64) | accepted 31/31 | 0.006 | 0.71x | 14 | 16 | 0.00 | 39 | 1 |
| R0-densK | algorithm | A0's algorithm: K from the density, core guess, DIIS, final rebuild, float64. | accepted 31/31 | 0.004 | 1.00x | 14 | 16 | 0.00 | 74 | 1 |
| R1-occK | algorithm | R0 with K from occupied orbitals. | accepted 31/31 | 0.003 | 1.52x | 14 | 16 | 0.00 | 74 | 0 |
| R2-occK-SADfull | algorithm | R1 + SAD guess on the full DF tensor. | accepted 31/31 | 0.006 | 0.66x | 12 | 15 | 0.00 | 74 | 0 |
| R3-occK-SADblock | algorithm | R1 + SAD guess on atomic DF blocks. | accepted 31/31 | 0.006 | 0.69x | 12 | 15 | 0.00 | 74 | 1 |
| R4-occK-SADblock-ADIIS | algorithm | R3 + ADIIS/DIIS. | accepted 31/31 | 0.008 | 0.55x | 13 | 16 | 0.00 | 75 | 1 |
| R5-occK-SADblock-noRebuild | algorithm | R3 without the final Fock rebuild. | accepted 31/31 | 0.006 | 0.70x | 12 | 14 | 0.00 | 74 | 1 |
| R6-occK-SADblock-mixed | algorithm | R3 + mixed float32/float64 SCF. | accepted 31/31 | 0.006 | 0.69x | 12 | 15 | 0.00 | 74 | 1 |
| R7-occK-SADblock-noRebuild-mixed | algorithm | R3 without the final rebuild + mixed float32/float64 SCF. | accepted 31/31 | 0.006 | 0.70x | 12 | 14 | 0.00 | 74 | 1 |

## n2-ccpvdz-exact

| variant | role | algorithm | accuracy | solve s (best) | speedup | SCF cycles | Fock builds | J/K s | peak RSS MB | working set MB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0-generated | implementation_reference | harness-generated program; same algorithm as R0 (K from density, core guess, DIIS, final rebuild, fp64) | accepted 31/31 | 0.006 | 1.01x | 13 | 15 | 0.00 | 47 | 0 |
| R0-densK | algorithm | A0's algorithm: K from the density, core guess, DIIS, final rebuild, float64. | accepted 31/31 | 0.006 | 1.00x | 13 | 15 | 0.00 | 79 | 0 |
| R1-occK | algorithm | R0 with K from occupied orbitals. | accepted 31/31 | 0.006 | 1.00x | 13 | 15 | 0.00 | 79 | 0 |
| R2-occK-SADfull | algorithm | R1 + SAD guess on the full DF tensor. | accepted 31/31 | 0.012 | 0.54x | 11 | 14 | 0.00 | 79 | 1 |
| R3-occK-SADblock | algorithm | R1 + SAD guess on atomic DF blocks. | accepted 31/31 | 0.012 | 0.53x | 11 | 14 | 0.00 | 80 | 1 |
| R4-occK-SADblock-ADIIS | algorithm | R3 + ADIIS/DIIS. | accepted 31/31 | 0.012 | 0.54x | 11 | 14 | 0.00 | 80 | 1 |
| R5-occK-SADblock-noRebuild | algorithm | R3 without the final Fock rebuild. | accepted 31/31 | 0.012 | 0.54x | 11 | 13 | 0.00 | 79 | 1 |
| R6-occK-SADblock-mixed | algorithm | R3 + mixed float32/float64 SCF. | accepted 31/31 | 0.012 | 0.54x | 11 | 14 | 0.00 | 79 | 1 |
| R7-occK-SADblock-noRebuild-mixed | algorithm | R3 without the final rebuild + mixed float32/float64 SCF. | accepted 31/31 | 0.012 | 0.55x | 11 | 13 | 0.00 | 80 | 1 |

Roles: `algorithm` variants compete (only switches differ); `implementation_reference` rows (e.g. the harness-generated A0) are measured for provenance only and never win: their difference to the template variant with the same switches is implementation, not algorithm.
Accuracy: unchanged single-shot gate (30 small-molecule cases + water8/cc-pVTZ DF) against PySCF.
Timing: solve() only, fresh process, one BLAS/OpenMP thread, best of repeats; problem loading excluded.
