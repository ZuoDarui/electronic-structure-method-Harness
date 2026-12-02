# RHF single-shot accuracy gate

Status: **accepted**  
Task: `rhf-small-accuracy-v1`  
Candidate: supplied_candidate; model `None`, reasoning `None`  
Scope: Accuracy only: one program, CPU/NumPy, small molecules plus operator-selected large systems (DF only: water8-ccpvtz), PySCF references. No speed or GPU assessment.

Cases passed: 31 / 31

| case | nao | E candidate (Eh) | E PySCF (Eh) | abs dE | max dD | max dJ/K | FDS-SDF | cycles | result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| h2-sto3g-exact | 2 | -1.1167593074 | -1.1167593074 | 2.22e-16 | 2.22e-16 | 1.11e-16 | 0.00e+00 | 1 | passed |
| h2-sto3g-df | 2 | -1.1167936337 | -1.1167936337 | 6.66e-16 | 2.22e-16 | 1.11e-16 | 2.22e-16 | 1 | passed |
| h2-stretched-631g-exact | 4 | -0.9974972943 | -0.9974972943 | 1.33e-15 | 9.97e-12 | 2.22e-16 | 9.84e-12 | 9 | passed |
| h2-stretched-631g-df | 4 | -0.9975855761 | -0.9975855761 | 1.55e-15 | 1.00e-11 | 1.67e-16 | 9.90e-12 | 9 | passed |
| heh-cation-631g-exact | 4 | -2.9098416314 | -2.9098416314 | 1.78e-15 | 1.88e-13 | 2.22e-16 | 2.64e-13 | 10 | passed |
| heh-cation-631g-df | 4 | -2.9098864626 | -2.9098864626 | 0.00e+00 | 2.97e-12 | 2.22e-16 | 2.72e-13 | 10 | passed |
| he-ccpvdz-exact | 5 | -2.8551604772 | -2.8551604772 | 8.88e-16 | 1.00e-12 | 1.11e-16 | 3.24e-14 | 2 | passed |
| he-ccpvdz-df | 5 | -2.8551621890 | -2.8551621890 | 8.88e-16 | 1.00e-12 | 1.11e-16 | 3.33e-14 | 2 | passed |
| be-631g-exact | 9 | -14.5667640335 | -14.5667640335 | 1.24e-14 | 1.09e-10 | 1.67e-16 | 1.03e-11 | 3 | passed |
| be-631g-df | 9 | -14.5667340869 | -14.5667340869 | 2.49e-14 | 1.09e-10 | 2.22e-16 | 1.03e-11 | 3 | passed |
| lih-631g-exact | 11 | -7.9793215650 | -7.9793215650 | 3.55e-15 | 5.13e-10 | 3.33e-16 | 1.12e-10 | 10 | passed |
| lih-631g-df | 11 | -7.9793201450 | -7.9793201450 | 1.78e-15 | 5.28e-10 | 4.44e-16 | 1.14e-10 | 10 | passed |
| hf-631g-exact | 11 | -99.9834089333 | -99.9834089333 | 1.42e-14 | 1.41e-10 | 4.44e-16 | 1.59e-10 | 12 | passed |
| hf-631g-df | 11 | -99.9786560600 | -99.9786560600 | 5.68e-14 | 1.43e-10 | 1.11e-15 | 1.66e-10 | 12 | passed |
| water-631gs-exact | 18 | -76.0091080324 | -76.0091080324 | 4.26e-14 | 2.55e-10 | 1.33e-15 | 4.71e-11 | 13 | passed |
| water-631gs-df | 18 | -76.0083061218 | -76.0083061218 | 1.42e-14 | 1.99e-10 | 1.22e-15 | 4.93e-11 | 13 | passed |
| water-ccpvdz-exact | 24 | -76.0267656731 | -76.0267656731 | 0.00e+00 | 2.35e-10 | 8.60e-16 | 1.57e-10 | 12 | passed |
| water-ccpvdz-df | 24 | -76.0259362997 | -76.0259362997 | 9.95e-14 | 2.40e-10 | 1.67e-15 | 1.62e-10 | 12 | passed |
| ammonia-sto3g-exact | 8 | -55.4540856696 | -55.4540856696 | 1.42e-14 | 4.05e-10 | 5.55e-16 | 6.22e-12 | 12 | passed |
| ammonia-sto3g-df | 8 | -55.4524391342 | -55.4524391342 | 4.26e-14 | 4.36e-10 | 5.00e-16 | 6.01e-12 | 12 | passed |
| methane-631g-exact | 17 | -40.1804877661 | -40.1804877661 | 2.84e-14 | 1.17e-10 | 9.99e-16 | 1.05e-10 | 10 | passed |
| methane-631g-df | 17 | -40.1803495068 | -40.1803495068 | 7.11e-15 | 8.83e-11 | 2.00e-15 | 1.05e-10 | 10 | passed |
| n2-ccpvdz-exact | 28 | -108.9541280137 | -108.9541280137 | 1.42e-13 | 2.71e-10 | 1.26e-15 | 3.19e-11 | 11 | passed |
| n2-ccpvdz-df | 28 | -108.9508991106 | -108.9508991106 | 4.55e-13 | 2.76e-10 | 1.11e-15 | 3.14e-11 | 11 | passed |
| co-631g-exact | 18 | -112.6672045589 | -112.6672045589 | 5.68e-14 | 5.89e-10 | 6.66e-16 | 2.02e-11 | 13 | passed |
| co-631g-df | 18 | -112.6662414054 | -112.6662414054 | 8.53e-14 | 5.83e-10 | 9.99e-16 | 2.01e-11 | 13 | passed |
| ethylene-sto3g-exact | 14 | -77.0720877977 | -77.0720877977 | 0.00e+00 | 9.32e-11 | 7.77e-16 | 1.75e-11 | 11 | passed |
| ethylene-sto3g-df | 14 | -77.0720364419 | -77.0720364419 | 2.84e-14 | 1.11e-10 | 6.66e-16 | 1.75e-11 | 11 | passed |
| formaldehyde-631g-exact | 22 | -113.8072564136 | -113.8072564136 | 5.68e-14 | 3.92e-10 | 3.11e-15 | 5.84e-11 | 14 | passed |
| formaldehyde-631g-df | 22 | -113.8063484055 | -113.8063484055 | 0.00e+00 | 3.91e-10 | 1.78e-15 | 5.80e-11 | 14 | passed |
| water8-ccpvtz-df | 464 | -608.4431073780 | -608.4431073780 | 3.41e-13 | 9.46e-11 | 1.78e-14 | 4.07e-11 | 18 | passed |

Worst-case metrics vs tolerance:

- `energy_max_abs`: 4.547e-13 (tol 1e-08) ok
- `jk_max_abs`: 1.776e-14 (tol 1e-09) ok
- `jk_symmetry_max_abs`: 0.000e+00 (tol 1e-11) ok
- `jk_linearity_max_abs`: 1.599e-14 (tol 1e-09) ok
- `density_max_abs`: 5.894e-10 (tol 1e-08) ok
- `density_symmetry_max_abs`: 0.000e+00 (tol 1e-11) ok
- `electron_count_abs`: 2.842e-14 (tol 1e-09) ok
- `idempotency_max_abs`: 1.599e-14 (tol 1e-08) ok
- `residual_max_abs`: 1.661e-10 (tol 1e-07) ok
- `orthogonality_max_abs`: 3.712e-14 (tol 1e-10) ok
- `orbital_equation_max_abs`: 8.385e-11 (tol 1e-07) ok
- `density_reconstruction_max_abs`: 2.602e-18 (tol 1e-10) ok
- `energy_reconstruction_abs`: 4.547e-13 (tol 1e-09) ok
- `occupation_max_abs`: 0.000e+00 (tol 1e-12) ok
- `orbital_order_error`: 0.000e+00 (tol 1e-12) ok
- `anchor_energy_abs`: 2.220e-16 (tol 1e-09) ok

Accepted source: `accepted/solution.py`.

Correctness is limited to the listed cases: small molecules in exact/DF modes and the selected large systems (water8-ccpvtz) in DF mode only, CPU float64. References are PySCF RHF/DF-RHF from the same integrals; no speed claim is made.
