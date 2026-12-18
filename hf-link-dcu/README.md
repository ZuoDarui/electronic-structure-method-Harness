# hf-link-torch

RHF (cc-pVTZ, RI-J) for long n-alkanes on top of `hf_torch.py`, with analytic **LinK** exchange
replacing the windowed seminumerical (SGX) exchange of the optimized `hf_cfmm_torch` version, plus a
GPU-only (gpu4pyscf) and a hybrid GPU/CPU version.

* `BENCHMARK.md` - all results: LinK vs SGX (C344, C862 = 50024 AO), scaling, GPU-only, hybrid.
* `dev/` - current code
  * `link_k.c`, `link_k.py` - LinK exchange (C/OpenMP on libcint)
  * `hf_link_torch.py` - `hf_torch.py` with `k_engine="link"` (original `hf_torch.py` kept unchanged)
  * `large_link_scf.py`, `run_large_link.py` - memory-lean SCF for 50000+ AO (CPU LinK version)
  * `hf_gpu_link.py`, `run_gpu_link.py` - GPU-only version (gpu4pyscf functions only)
  * `hf_hybrid_link.py`, `run_hybrid_link.py` - hybrid: J, K, eigensolver on GPU; DIIS, gradient on CPU
  * `plot_scaling2.py`, `node_probe.py`, `cpu_micro.py` - scaling plots and benchmarks
* `plots/` - `scaling2_cpu.png`, `scaling2_gpu.png`, `scaling2_data.csv`
* `bench1`-`bench8`, `scale1`, `gpu1`, `gpu2`, `hyb1` - code snapshot and logs of every cluster run

The scripts assume the cluster layout (`~/fieldquantum/...`, a conda `pyscf` env, gpu4pyscf 1.9.2);
`hf_cfmm_torch.py` and its modules are included unchanged as dependencies of the lean driver.
