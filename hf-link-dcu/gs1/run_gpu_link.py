"""run_gpu_link.py <carbons> [--stock] [--no-warmup]

GPU-main SCF (hf_gpu_link.GPULinKRHF) on the same axis-sorted alkane as
run_large_link.py (CPU LinK version).  --stock runs gpu4pyscf's own
RHF().density_fit(auxbasis='weigend', only_dfj=True) instead (reference).
A C2H6 warm-up first compiles the CUDA kernels (JIT), outside the timing."""
import sys, time
from pathlib import Path
import numpy as np
from pyscf import lib, scf
import hf_gpu_link as G
import hf_cfmm_torch as h
from make_alkane_xyz import write_xyz
from local_sgx import principal_axis


def sorted_mol(nc):
    xyz = write_xyz(nc, f"c{nc}h{2*nc+2}.xyz")
    lines = Path(xyz).read_text().splitlines()
    atoms = [l.split() for l in lines[2:] if l.strip()]
    xyz_arr = np.array([[float(v) for v in a[1:4]] for a in atoms])
    order = np.argsort(xyz_arr @ principal_axis(xyz_arr), kind="stable")
    p = Path(f"c{nc}h{2*nc+2}_sorted.xyz")
    p.write_text("\n".join([lines[0], lines[1]] + [lines[2 + i] for i in order]) + "\n")
    mol, _ = h.build_molecule_from_xyz(str(p))
    return mol


def run(nc, stock, log=True, tau=1e-10):
    mol = sorted_mol(nc)
    pr = (lambda m: print(m, flush=True)) if log else (lambda m: None)
    pr(f"SYSTEM {nc} nao {mol.nao} nelectron {mol.nelectron} mode {'stock' if stock else 'driver'}")
    t = time.perf_counter()
    if stock:
        import threading
        from gpu4pyscf import scf as gscf
        peak = [0]; running = [True]
        def sample():                       # device-wide used GPU memory (dedicated GPU)
            while running[0]:
                f, tt = G.cp.cuda.runtime.memGetInfo(); peak[0] = max(peak[0], tt - f); time.sleep(0.1)
        threading.Thread(target=sample, daemon=True).start()
        mf = gscf.RHF(mol).density_fit(auxbasis="weigend", only_dfj=True)
        mf.conv_tol = 1e-10; mf.max_cycle = 100; mf.verbose = 4 if log else 0
        cycles = [0]
        mf.callback = lambda env: cycles.__setitem__(0, cycles[0] + 1)
        e = mf.kernel()
        running[0] = False
        pr(f"STOCK_RESULT {nc} {mol.nao} {e!r} converged {mf.converged} cycles {cycles[0]} seconds {time.perf_counter() - t:.2f} "
           f"gpu_peak_gib {peak[0] / 1024**3:.2f} peak_rss_gib {G.peak_gib():.2f}")
        return e
    solver = G.GPULinKRHF(mol, link_tau=tau, max_iteration=60, diis_space=6, log=pr)
    e, _ = solver.kernel()
    pr(f"GPU_RESULT {nc} {mol.nao} tau {tau:g} {e!r} seconds_total {time.perf_counter() - t:.2f} "
       f"gpu_peak_gib {solver.gpu_peak / 1024**3:.2f} peak_rss_gib {G.peak_gib():.2f}")
    return e


if __name__ == "__main__":
    nc = int(sys.argv[1]); stock = "--stock" in sys.argv
    print("DEVICE", G.cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "gpu4pyscf", G.gpu4pyscf.__version__,
          "threads", lib.num_threads(), flush=True)
    if "--no-warmup" not in sys.argv:
        t = time.perf_counter(); run(2, stock, log=False); print(f"WARMUP {time.perf_counter() - t:.1f} s", flush=True)
    taus = [float(a.split("=")[1]) for a in sys.argv if a.startswith("--tau=")] or [1e-11]
    for tau in ([None] if stock else taus):
        run(nc, stock, tau=tau)
