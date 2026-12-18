# LinK exchange on hf_torch vs optimized hf_cfmm_torch (windowed SGX)

RHF/cc-pVTZ straight-chain alkanes, atoms sorted along the chain. TI-ONE `infra`, one task each:
48 CPU cores, 256 GiB cgroup (CPU-only tasks, `--gpus 0`), AMD EPYC 9A75 nodes shared with other tenants.

## What was built (nothing in hf_cfmm_torch was changed; its files are copied unchanged)

* `dev/link_k.c`, `dev/link_k.py` - LinK (Ochsenfeld/White/Head-Gordon 1998) on libcint
  four-centre integrals: Schwarz pair lists sorted by Q, per-shell density lists sorted by
  |D| Qmax, generated (never scanned) quartets with early breaks, 8-fold permutational symmetry,
  per-atom OpenMP tasks accumulating into private dense windows flushed under row-stripe
  locks (no N x N per-thread copies), optional QQR-like distance screen (default on).
* `dev/hf_link_torch.py` - copy of the original `hf_torch.py` with `k_engine="link"`
  (single SCF stage, no grid; full K builds once |dE| < 1e-5).
* `dev/large_link_scf.py` - the memory-lean driver of the optimized run (`large_scf.LargeRHF`,
  imported unchanged) with K -> LinK; same CFMM-RI-J, DIIS and occupied-only eigensolver.
  Program-level additions: energy-driven LinK threshold (1e-8 -> 1e-10, forced full build when it
  tightens 10x), full builds near convergence, float32 delta-encoded sparse DIIS history,
  in-place (Fortran-view) eigensolver input, optional per-phase RSS trace.

## Accuracy of one K build (C43H88, 2522 AO, DF-RHF density, 48 threads)

| method | seconds | dE_x vs exact K (Ha) | max abs dK |
|---|---|---|---|
| PySCF exact K | 133.4 | 0 | 0 |
| LinK tau=1e-9 + QQR | 15.1 | 1.0e-7 | 4.9e-8 |
| LinK tau=1e-10 + QQR | 20.4 | 9.6e-9 | 5.6e-9 |
| windowed SGX 30x110 | 26.4 | 3.3e-3 | 6.5e-4 |
| windowed SGX 35x302 | 67.4 | -2.0e-5 | 2.4e-5 |

## Full SCF (tol 1e-8 on dE and orbital gradient), same J / DIIS / eigensolver

| system | run | total (s) | K total (s) | iterations | peak RSS (GiB) | E (Ha) |
|---|---|---|---|---|---|---|
| C344H690, 19980 AO | cfmm lean (SGX) | 13104 | 11918 | 11 (2 grids) | 61.4 | -13433.600263974 |
| | LinK bench4 | 2618 | 1639 | 10 | 62.1 | -13433.600078980 |
| | LinK bench8 | 2684 | 1686 | 10 | **55.3** | -13433.600078980 |
| C862H1726, 50024 AO | cfmm lean (SGX), bench_large_v2 | 34340 | 23226 | 11 (2 grids) | 244.7 | -33660.359109205 |
| | LinK bench4 | 20627 | 6496 | 10 | 251.9 | -33660.358639680 |
| | LinK bench7 | **15575** | **~4030** | 10 | 254.3 | -33660.358639680 |
| | LinK bench8 (final code) | 21712 | 6785 | 10 | **234.3** | -33660.358639680 |

* Node speed varies by up to ~1.5x between tasks (same code: C344 2618-4026 s). bench7 ran on a
  node as fast as the cfmm reference (eigensolver ~900-950 s/iteration vs 880-940 s): 2.2x total,
  5.8x K. bench8 ran on a slower node (eigensolver 1090-1170 s/iteration) and is still 1.58x / 3.4x.
* The energy difference LinK - SGX (+1.85e-4 Ha at C344, +4.7e-4 Ha at C862, linear in size) is
  the COSX grid error; LinK at tau=1e-10 is within ~1e-8 Ha per 43 carbons of exact K.
* Memory: the K build itself needs less than SGX (no grids / AO values; initial Fock RSS 140 vs
  152 GiB). The excess in bench4/7 came from the single-stage SCF never resetting its sparse DIIS
  history (50 GB) and from the eigensolver's Fortran copy (18.6 GiB); bench8 fixes both.
* Lesson: LinK drops terms below tau in absolute size, so a Delta-D build carries an error as
  large as a full build's; incremental builds therefore stop once |dE| < 1e-5.

Logs: `bench*/results/<c43|c344|c862>/task.log`; reference logs in `../hf-cfmm-torch-20261124/`.

## Scaling of the LinK version (2026-11-30, `scale1/`, plots in `plots/`)

`plot_scaling.py` -> `plots/scaling_cpu.png`, `plots/scaling_gpu.png`, `plots/scaling_data.csv`.
Least-squares fit of log10 t on log10 N (C43 ... C862, 2522 ... 50024 AO), 48 cores:
SCF wall time t ~ N^1.31 (C43-C344 on one node alone: N^1.14); K, all builds ~ N^0.96;
eigensolver ~ N^2.61 (dense, the term that takes over above ~30000 AO).

| system | N | wall (s) | K (s) | J (s) | eigh (s) | peak RSS (GiB) |
|---|---|---|---|---|---|---|
| C43 | 2522 | 346 | 327 | 151 | 5 | 3.9 |
| C86 | 5016 | 687 | 626 | 354 | 22 | 9.1 |
| C172 | 10004 | 1351 | 1097 | 685 | 148 | 22.1 |
| C258 | 14992 | 2298 | 1658 | 1089 | 432 | 38.9 |
| C344 | 19980 | 4010 | 2581 | 1993 | 1030 | 55.2 |
| C516 | 29956 | 5463 | 2614 | 2236 | 2204 | 100.7 |
| C862 | 50024 | 21712 | 6785 | 7382 | 11791 | 234.3 |

## GPU-main version (`dev/hf_gpu_link.py`, `dev/run_gpu_link.py`; runs in `gpu1/`, `gpu2/`)

Same driver algorithm on one RTX PRO 5000 72GB (+16 CPU cores), built only from gpu4pyscf 1.9.2
functions: get_hcore, int1e_ovlp, init_guess_by_atom, df_jk.get_j (direct RI-J, weigend),
jk.get_k (screened exact K; final threshold 1e-11 - at 1e-10 its error is ~1e-8 Ha at C16),
eigh(F, S), CDIIS, make_rdm1, get_grad. Nothing had to fall back to PySCF on the CPU.

| system | GPU wall (s) | CPU wall, same day (s) | speed-up | gpu4pyscf stock RHF (s) | GPU peak (GiB) | E_GPU - E_CPU | E_GPU - E_stock | E_CPU - E_stock |
|---|---|---|---|---|---|---|---|---|
| C43 | 86 | 346 | 4.0x | 164 | - | -3.3e-9 | 1.6e-9 | 4.9e-9 |
| C86 | 234 | 687 | 2.9x | 459 | - | -5.8e-9 | 3.3e-9 | 9.1e-9 |
| C172 | 679 (672) | 1351 | 2.0x | 1235 | 18.5 | -1.1e-8 | 6.7e-9 | 1.8e-8 |
| C258 | 1225 (1216) | 2298 | 1.9x | - | 33.2 | -1.7e-8 | - | - |
| C344 | 2200 (2189) | 4010 | 1.8x | - | 58.2 | -2.1e-8 | - | - |
| C516 | out of GPU memory in the first RI-J build (15 GiB used after setup) | 5463 | - | - | - | - | - | - |

GPU wall time ~ N^1.54 (CPU ~ N^1.31): gpu4pyscf's K screens quartets inside its kernels without
LinK's linear pair/density lists (K at C344: 843 s GPU vs 2581 s CPU), and the dense eigensolver,
DIIS (moved to host memory by CDIIS above ~15000 AO) and gradient take ~1100 s of the 2200 s at C344.

## Hybrid GPU/CPU version (2026-12-01, `dev/hf_hybrid_link.py`, `dev/run_hybrid_link.py`, runs in `hyb1/`)

J and K (gpu4pyscf) and the eigensolver (gpu4pyscf eigh while N <= 23150, its cuSOLVER limit; above it the
CPU version's occupied-only solver) on 1 GPU; DIIS (DeltaSparseDIIS), DIIS error, gradient, energy on 32 CPU
cores (the CPU LinK version's own code). Job: 1 GPU, 32 cores, 192 GB.

| system | hybrid (s) | GPU-only (s) | CPU 48 cores (s) | J / K / eigh / CPU part (s) | GPU peak (GiB) | host peak (GB) | E_hybrid - E_CPU (Ha) |
|---|---|---|---|---|---|---|---|
| C344 | 1789 | 2189-2200 | 4010 (same-day node), 2618-2684 (fast nodes) | 228 / 868 / 542 (GPU) / 137 | 30.8 | 34.3 | -2.2e-8 (E_hybrid - E_GPU-only = -8e-10) |
| C516 | 4211 | out of GPU memory | 5463 (fast node) | 511 / 1408 / 1918 (CPU) / 342 | 60.5 | 67.7 | -3.3e-8 |

## Refit with all CPU points (2026-12-01, `plot_scaling2.py` -> `plots/scaling2_*.png`, `scaling2_data.csv`)

New runs: seqC (C129 7510 AO, C258 again, C431 25026 AO) and seqD (C603 35002 AO), each starting with a
node probe (FP64 GEMM TFLOP/s; occupied eigensolver at C172): seqC 1.97 / 18.8 s, seqD 3.96 / 14.2 s.
All 11 runs: wall t ~ N^1.30, R^2 0.968 (per iteration: 1.30, 0.973); K ~ N^0.94, R^2 0.966;
eigensolver ~ N^2.62, R^2 0.996. C258 on two nodes: 2298 vs 2483 s (+8%).

## Latest hybrid HF vs gpu4pyscf RHF (2026-12-02, `gs1/`, `plot_scaling3.py` -> `plots/scaling3.png`, `scaling3_data.csv`)

gpu4pyscf 1.9.2 `RHF(mol).density_fit(auxbasis='weigend', only_dfj=True)` (same RI-J + exact-K model),
conv_tol 1e-10, default screening, 1 GPU + 16 cores. Hybrid with final K threshold 1e-12 (tightened from
1e-11 to keep |dE| <= 1e-8), 1 GPU + 16 cores (C43-C258) / 32 cores (C344-C516). Same geometries.

| system | N | gpu4pyscf (s) | hybrid (s) | speed-up | GPU peak gpu4pyscf / hybrid (GiB) | E_hybrid - E_gpu4pyscf (Ha) | E_CPU-LinK - E_gpu4pyscf (Ha) |
|---|---|---|---|---|---|---|---|
| C43 | 2522 | 167 | 98 | 1.7x | 3.1 / 1.8 | +1.6e-10 | +4.9e-9 |
| C86 | 5016 | 469 | 269 | 1.7x | 6.3 / 3.2 | +2.9e-10 | +9.1e-9 |
| C129 | 7510 | 831 | 410 | 2.0x | 11.8 / 5.5 | +5.8e-10 | +1.3e-8 |
| C172 | 10004 | 1261 | 616 | 2.0x | 21.0 / 8.8 | +7.6e-10 | +1.8e-8 |
| C258 | 14992 | 2402 | 1143 | 2.1x | 31.6 / 18.1 | +4.4e-9 | +2.7e-8 |
| C344 | 19980 | 4025 | 1913 | 2.1x | 55.1 / 30.8 | +7.0e-9 | +3.5e-8 |
| C431 | 25026 | out of GPU memory | 4143 (eigh on CPU) | - | - / 42.7 | - | - |
| C516 | 29956 | out of GPU memory | 6156 (eigh on CPU) | - | - / 60.5 | - | - |

Fits over C43-C344: gpu4pyscf t ~ N^1.52 (R^2 0.999), hybrid t ~ N^1.40 (R^2 0.996). Above 23150 AO the
hybrid's eigensolver moves to the CPU (gpu4pyscf's cuSOLVER limit); with tau 1e-12 the hybrid C516 run
(6156 s, 10 iterations) is slower than the tau 1e-11 run (4211 s, 9 iterations) and than the CPU LinK
version on a fast node (5463 s). The CPU LinK version (tau 1e-10, CFMM-J) differs from gpu4pyscf by more
than 1e-8 Ha from C129 on.

## CPU LinK version at the hybrid's accuracy (2026-12-03, `acc1/`, `plot_scaling4.py` -> `plots/scaling4.png`, `scaling4_data.csv`)

Error sources of the CPU version (C86 / C172, E - E_gpu4pyscf): tau 1e-10 + CFMM theta 0.3 (default)
+9.1e-9 / +1.8e-8; tau 1e-12 + theta 0.3 -1.0e-8 / -2.2e-8; tau 1e-10 + theta 0.2 +1.9e-8 / -;
tau 1e-12 + theta 0.2 +4.6e-13 / +2.0e-10. LinK at tau 1e-10 raises E_x (~+2.9e-8 at C86), CFMM at
theta 0.3 lowers J (~-1.0e-8); both must be tightened. theta 0.2 costs almost nothing (J runs
concurrently with K); tau 1e-12 costs ~30% over tau 1e-10. `dev/run_large_link2.py <nc> <tau> <theta>`.

| system | N | CPU tau 1e-12, theta 0.2 (s) | hybrid tau 1e-12 (s) | gpu4pyscf (s) | CPU / hybrid | E_CPU - E_gpu4pyscf | E_hybrid - E_gpu4pyscf |
|---|---|---|---|---|---|---|---|
| C43 | 2522 | 464 | 98 | 167 | 4.8x | +3.0e-11 | +1.6e-10 |
| C86 | 5016 | 1027 | 269 | 469 | 3.8x | +4.6e-13 | +2.9e-10 |
| C129 | 7510 | 1544 | 410 | 831 | 3.8x | -1.9e-11 | +5.8e-10 |
| C172 | 10004 | 1898 | 616 | 1261 | 3.1x | +2.0e-10 | +7.6e-10 |
| C258 | 14992 | 3084 | 1143 | 2402 | 2.7x | +1.8e-10 | +4.4e-9 |
| C344 | 19980 | 4475 | 1913 | 4025 | 2.3x | +2.0e-10 | +7.0e-9 |
| C431 | 25026 | 4848 (fast node) | 4143 (eigh on CPU) | OOM | 1.2x | E_hybrid - E_CPU = +1.6e-9 | |
| C516 | 29956 | 5725 (fast node) | 6156 (eigh on CPU) | OOM | 0.9x | E_hybrid - E_CPU = +1.2e-9 | |

CPU C43-C344 ran on nodes of equal speed (probe 2.0 TFLOP/s, slope 1.07); C431/C516 on a 3.9 TFLOP/s node.

## Per-iteration log format (from 2026-12-03, all runners in `dev/`)

Every run log starts with a `LOG_DEFINITIONS` line (field meanings) and has one line per SCF iteration:
CPU LinK / hybrid / GPU-only `ITER ... {json}`, gpu4pyscf reference `STOCK_ITER {json}` (plus `STOCK_SETUP`).
Each iteration line carries
* errors: `delta_e`, `delta_dm` (or `ddm`), `diis_err` (NaN in iteration 1), `grad` (rms; stock: `grad_norm`, `grad_rms`);
* energy and its terms: `energy`, `one_electron`, `coulomb`, `exchange` (and `electrons`);
* time: `iter_s`, `phases.<part>.s` with call counts - CPU/hybrid: `jk`, `eigh`, `diis_err`, `diis_push`,
  `diis_extrap`, `fock_energy`, `grad`; GPU-only: `j`, `k`, `eigh`, `diis`, `density`, `fock_energy`, `grad`;
  stock: `j`, `k`, `eigh`, `diis`, `fock_build`, `occ`, `density`, `energy`, `grad` - and `other_s` (the rest);
* memory: per phase `rss_peak_gib` (and `gpu_peak_gib` on GPU runs), `rss_gib`, `peak_gib`, `gpu_used_gib`;
* builds: every J/K build with `kind` (full / incremental) and `tau`; CPU: J/K times, LinK statistics
  (quartets, candidates, QQR-skipped, ...) and CFMM-J pass times; hybrid: upload / compute / download times of J and K.
Implementation: `dev/iterlog.py` (IterRecorder: wrapped calls + 0.05 s memory sampler with entry/exit samples).

## Hybrid with occupied-subspace eigensolver (CheFSI) instead of a dense eigensolver every iteration (2026-12-07, `chefsi2/`)

`dev/chefsi.py`, `eig="chefsi"` in `HybridRHF` / `LargeLinKRHF`, `run_hybrid_link.py <nc> <tau> chefsi`. Iteration 1 is
the dense eigensolver (GPU while N <= 23150, else CPU); afterwards Chebyshev-filtered subspace iteration on the CPU from
the previous Ritz block (m = nocc + 5%): F' X = L^-1 F L^-T X with the banded Cholesky of S (one dense N x N x m dgemm
per product, banded solves as dgemm with inverted diagonal blocks), adaptive filter degree (4-24), CholQR2,
Rayleigh-Ritz, Lanczos upper bound (Fock spectrum top ~20.5 Ha). Targets for the rms residual
2||F'Y - Y Theta||/sqrt(nocc nvir) (= the driver's orbital gradient measure for the Fock passed in):
hard 0.05 x previous grad (dense fallback if not met: never happened), soft min(hard, tau of the next K build), pursued
while a pass halves the residual. DIIS errors stored factored (`FactoredError`/`FactoredDIIS`):
F D S - S D F = 2 (R B^T - B R^T), R = F C - S C (C^T F C), B = S C, Gram from nocc x nocc products (exact).
Convergence is still accepted on the exact Fock matrix (|dE|, grad < 1e-8). Jobs as `gs1/` (1 GPU + 16 cores / 22 GB for
C43-C258, 1 GPU + 32 cores / 96 GB for C344-C516), tau_final 1e-12.

Lessons: (1) without the soft cap (first version, `chefsi1/`, chefS2/chefL2) the residual (~1e-5 early) leaves
density errors spread over the whole chain; they defeat the K screening (incremental builds 1.8x, full 1.14x, K +57%
at C516) and make the final energy wobble (C516 last |dE| 9.5e-9 at grad 1e-9, E - E_dense +1.1e-8); with the cap K
returns to the dense-run cost and the energies to the dense ones. (2) The same nonlocal errors fill the sparse DIIS
error matrices (60% vs 30% of entries > 1e-8; first chefS run OOM at C258/22 GB) -> factored errors. (3) pyscf
`lib.dot` is 3.5x slower than `np.dot` for (N x N)(N x m); scipy `solve_triangular` on C-ordered blocks costs as much
as the product.

| system | N | dense hybrid (s) | CheFSI+cap (s) | eigensolver s/iter dense / CheFSI (iters 2-) | K total dense / CheFSI (s) | iterations | E - E_gpu4pyscf dense / CheFSI | peak RSS dense / CheFSI (GiB) |
|---|---|---|---|---|---|---|---|---|
| C43 | 2522 | 98 | 101 | 0.2 / 0.7 | 85 / 84 | 10 / 10 | +1.6e-10 / +1.5e-10 | 2.3 / 2.0 |
| C86 | 5016 | 269 | 273 | 1.3 / 2.3 | 219 / 217 | 10 / 10 | +2.9e-10 / +2.9e-10 | 4.6 / 3.6 |
| C129 | 7510 | 410 | 418 | 4.2 / 5.9 | 304 / 301 | 9 / 9 | +5.8e-10 / +5.9e-10 | 7.8 / 6.3 |
| C172 | 10004 | 616 | 610 | 9.1 / 9.1 | 424 / 420 | 9 / 9 | +7.5e-10 / +7.7e-10 | 12.0 / 9.7 |
| C258 | 14992 | 1143 | 1080 | 27.4 / 22.1 | 648 / 642 | 9 / 9 | +4.4e-9 / +4.4e-9 | 21.7 / 18.3 |
| C344 | 19980 | 1913 | 1678 | 62.0 / 37.4 | 894 / 908 | 9 / 9 | +7.0e-9 / +6.8e-9 | 34.3 / 30.6 |
| C431 | 25026 | 4143 | 3014 | 186.8 / 72.8 | 1411 / 1432 | 10 / 10 | E_CheFSI - E_dense = -4.0e-11 | 52.6 / 46.8 |
| C516 | 29956 | 6156 | 4203 | 307.9 / 111.7 | 1799 / 1830 | 10 / 10 | E_CheFSI - E_dense = -8.0e-11 | 67.9 / 62.4 |

Dense eigensolver: GPU (gpu4pyscf cuSOLVER) up to C344, CPU above. CheFSI runs on the CPU (16 cores to C258, 32 above).
At C516 one product (N x N x 2169) takes ~3 s on 32 cores (~1.3 TFLOP/s incl. banded solves); most iterations need
2 passes (degrees 24 + 5-14) to reach the soft target, 1 pass when the K threshold is loose relative to the residual.

## Same-node A/B: CPU LinK vs hybrid (2026-12-08, `ab1/`, one TI-ONE task train-1734880905510903680)

Why: the earlier series were not same-node. CPU `acc1/` used 4 tasks (matchB C431/C516 on a node with GEMM probe
3.91 vs 2.01 TFLOP/s -> the all-points CPU fit N^1.02 was a node artifact); hybrid `chefsi2/` used 2 tasks with
16 / 32 threads. `ab1/ab_job.sh`: one task (48 cores, 256 GB, 1 GPU: RTX PRO 5000, GPU-828ec173..., one boot_id),
A = CPU LinK (`cpu/`: chefsi2 code, dense eigensolver, `run_large_link2.py <nc> 1e-12 0.2`, conda env PySCF 2.14 /
numpy 2.5.4, 48 threads, no GPU), B = hybrid CheFSI (`hyb/`: chefsi2 code, `run_hybrid_link.py <nc> 1e-12 chefsi`,
image python + gpu4pyscf 1.9.2, 48 threads). Per size the order alternates AB / BA; GEMM probe before every run
1.94-2.24 TFLOP/s, C172 eigh probe 18.3 / 19.8 / 19.5 s (start / middle / end). Summary: `ab1/ab_summary.csv`,
`ab1/analyze_ab.py results/ab1`.

| system | N | CPU (s) | hybrid (s) | CPU / hybrid | iterations | E_hyb - E_CPU | eig share CPU / hybrid |
|---|---|---|---|---|---|---|---|
| C43 | 2522 | 443 | 100 | 4.44x | 10 / 10 | +1.3e-10 | 1% / 5% |
| C86 | 5016 | 916 | 267 | 3.43x | 10 / 10 | +2.7e-10 | 2% / 7% |
| C129 | 7510 | 1443 | 400 | 3.61x | 10 / 9 | +5.6e-10 | 4% / 10% |
| C172 | 10004 | 1768 | 592 | 2.99x | 9 / 9 | +5.7e-10 | 8% / 12% |
| C258 | 14992 | 2827 | 1030 | 2.74x | 9 / 9 | +4.2e-9 | 15% / 17% |
| C344 | 19980 | 4264 | 1617 | 2.64x | 9 / 9 | +6.7e-9 | 21% / 22% |
| C431 | 25026 | 7285 | 2790 | 2.61x | 10 / 10 | +1.6e-9 | 26% / 27% |
| C516 | 29956 | 8081 | 3856 | 2.10x | 9 / 10 | +1.2e-9 | 34% / 29% |

Measured exponents (least squares in log t vs log N; same node):

| quantity | CPU all 8 | CPU C43-C344 | CPU C172-C516 | hybrid all 8 | hybrid C43-C344 | hybrid C172-C516 |
|---|---|---|---|---|---|---|
| SCF wall | 1.18 (R^2 0.986) | 1.07 | 1.46 | 1.44 (0.989) | 1.32 | 1.73 |
| per iteration | 1.22 | 1.13 | 1.42 | 1.45 | 1.38 | 1.62 |
| SCF wall minus eigensolver | 1.02 | | | 1.32 | | |
| one K build at tau 1e-8 (1st) | 0.99 | | 0.98 | 1.16 | | 1.19 |
| last K build (tau 1e-12) | 1.10 | | 1.06 | 1.24 | | 1.17 |
| one J build (1st) | 1.23 | | 1.29 | 1.91 | | 1.94 |
| eigensolver per iteration (median, it >= 2) | 2.69 | | 2.65 | 2.08 | | 2.28 |

Reading: K is linear on both (CPU LinK ~N^1.0-1.1; GPU K ~N^1.2). The CPU total is ~N^1.0 without the dense
eigensolver, which grows N^2.7 and takes 34% at C516 -> local slope rises to ~1.5 above C172. Hybrid J (gpu4pyscf
density-fitted J) is ~N^1.9 and CheFSI ~N^2.1-2.3, so the hybrid scales worse (1.44) but is 2.1-4.4x faster in this range.
Totals per size also move with the K-threshold schedule (CPU C431: 10 iterations, two final 1e-12 builds; C516: 9),
which is why C344->C431->C516 local slopes jump (2.38, 0.58); per-build times are the cleaner scaling measure.
Versus the old series: CPU C431/C516 were 1.50x / 1.41x slower here than on the matchB fast node; hybrid at 48 threads
is 3-8% faster than chefsi2 (16/32 threads).
