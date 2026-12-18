"""run_hybrid_link.py <carbons> [tau_final] [eig]  (eig: dense (default) | chefsi): HybridRHF (J, K, eigensolver on the GPU; DIIS, gradient on
the CPU) on the same axis-sorted alkane as run_large_link.py.  A C2H6 run first compiles the CUDA kernels."""
import os, sys, time
from pathlib import Path
import numpy as np
from pyscf import lib, scf
import hf_cfmm_torch as h
from large_scf import peak_gib, rss_gib
from hf_hybrid_link import HybridRHF
from make_alkane_xyz import write_xyz
from local_sgx import principal_axis


def sorted_mol(nc):
    xyz = write_xyz(nc, f"c{nc}h{2*nc+2}.xyz")
    lines = Path(xyz).read_text().splitlines()
    atoms = [l.split() for l in lines[2:] if l.strip()]
    x = np.array([[float(v) for v in a[1:4]] for a in atoms])
    o = np.argsort(x @ principal_axis(x), kind="stable")
    p = Path(f"c{nc}h{2*nc+2}_sorted.xyz")
    p.write_text("\n".join([lines[0], lines[1]] + [lines[2 + i] for i in o]) + "\n")
    return h.build_molecule_from_xyz(str(p))[0]


def run(nc, tau, log=True, eig="dense"):
    mol = sorted_mol(nc)
    pr = (lambda m: print(m, flush=True)) if log else (lambda m: None)
    pr(f"SYSTEM {nc} nao {mol.nao} nelectron {mol.nelectron} tau_final {tau} threads {lib.num_threads()} eig {eig}")
    t = time.perf_counter(); dm0 = scf.hf.init_guess_by_atom(mol)
    pr(f"SAD {time.perf_counter() - t:.1f} s")
    nt = lib.num_threads()
    solver = HybridRHF(mol, link_tau=tau, max_iteration=60, diis_space=6, j_threads=nt, k_threads=nt, log=pr,
                       eig=eig)
    e, _ = solver.kernel(dm0)
    pr(f"HYBRID_RESULT {nc} {mol.nao} {e!r} gpu_eigh {solver.gpu_eigh} gpu_peak_gib {solver.gpu_peak / 1024**3:.2f} "
       f"peak_rss_gib {peak_gib():.2f} eig {eig}")


if __name__ == "__main__":
    nc = int(sys.argv[1]); tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-11
    eig = sys.argv[3] if len(sys.argv) > 3 else "dense"
    lib.num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    t = time.perf_counter(); run(2, tau, log=False, eig=eig); print(f"WARMUP {time.perf_counter() - t:.1f} s", flush=True)
    run(nc, tau, eig=eig)
