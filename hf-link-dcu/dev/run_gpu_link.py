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
        import json
        import numpy as np
        from gpu4pyscf import scf as gscf
        from gpu4pyscf.scf import hf as ghf_mod
        from iterlog import IterRecorder, other_seconds
        mf = gscf.RHF(mol).density_fit(auxbasis="weigend", only_dfj=True)
        mf.conv_tol = 1e-10; mf.max_cycle = 100; mf.verbose = 4 if log else 0
        rec = IterRecorder(gpu=True)
        # J: the DF object (only_dfj); K: SCF.get_k, called unbound by _DFHF.get_jk -> patch the class
        rec.wrap(mf.with_df, "get_jk", "j")
        orig_get_k = rec.wrap(ghf_mod.SCF, "get_k", "k")
        orig_get_fock = mf.get_fock
        def get_fock(*a, **k):        # the call with a DIIS object is the extrapolation step
            return (fock_diis if (len(a) > 5 and a[5] is not None) or k.get("diis") is not None
                    else fock_plain)(*a, **k)
        fock_diis = lambda *a, **k: orig_get_fock(*a, **k)
        fock_plain = lambda *a, **k: orig_get_fock(*a, **k)
        holder = type("H", (), {})(); holder.fock_diis, holder.fock_plain = fock_diis, fock_plain
        rec.wrap(holder, "fock_diis", "diis"); rec.wrap(holder, "fock_plain", "fock_build")
        fock_diis, fock_plain = holder.fock_diis, holder.fock_plain
        mf.get_fock = get_fock
        rec.wrap(mf, "eig", "eigh"); rec.wrap(mf, "get_occ", "occ"); rec.wrap(mf, "make_rdm1", "density")
        rec.wrap(mf, "energy_tot", "energy"); rec.wrap(mf, "get_grad", "grad")
        nocc = mol.nelectron // 2
        state = {"t": time.perf_counter(), "first": True}
        stock_gpu_peak = [0.0]
        def track(phases):
            for v in phases.values():
                g = v.get("gpu_peak_gib")
                if g == g and g is not None:            # skip NaN
                    stock_gpu_peak[0] = max(stock_gpu_peak[0], g)
        pr("STOCK_LOG_DEFINITIONS " + json.dumps({
            "delta_e": "E_n - E_(n-1) (Ha, signed as gpu4pyscf prints it)", "ddm": "Frobenius norm of D_n - D_(n-1)",
            "grad_norm": "norm of 2 C_vir^T F C_occ (gpu4pyscf |g|)", "grad_rms": "grad_norm / sqrt(nocc nvir)",
            "diis_err": "norm of CDIIS error vector (packed lower triangle of S D F - F D S, orthonormal basis) NaN in the first iteration: no DIIS error vector exists yet.",
            "phases": "own time s, calls, peak host RSS, peak device GPU memory per phase",
            "phases.j / k": "DF J (with_df.get_jk) / exact K (SCF.get_k) inside get_veff (incremental Fock)",
            "phases.diis": "get_fock with DIIS", "phases.fock_build": "get_fock without DIIS (H + V)",
            "other_s": "iter_s minus the phases (get_veff bookkeeping, norms, logging)",
            "setup": "first STOCK_ITER line also reports setup_s: hcore, overlap, guess, initial J/K"}))
        def callback(env):
            now = time.perf_counter()
            phases = rec.take(); track(phases)
            it_s = now - state["t"]; state["t"] = now
            d = env.get("mf_diis")
            diis_err = float("nan")
            if d is not None and getattr(d, "_H", None) is not None:
                diis_err = float(np.sqrt(abs(d._H[d._head, d._head])))
            nmo = env["mo_coeff"].shape[1]
            g = float(env["norm_gorb"])
            summ = mf.scf_summary
            out = {"cycle": int(env["cycle"]) + 1, "energy": float(env["e_tot"]),
                   "delta_e": float(env["e_tot"] - env["last_hf_e"]), "ddm": float(env["norm_ddm"]),
                   "grad_norm": g, "grad_rms": g / np.sqrt(nocc * (nmo - nocc)), "diis_err": diis_err,
                   "one_electron": float(summ.get("e1", np.nan)), "coulomb": float(summ.get("coul", np.nan)),
                   "exchange": float(summ.get("exc", np.nan)), "iter_s": round(it_s, 3), "phases": phases,
                   "other_s": other_seconds(it_s, phases), "rss_gib": round(G.rss_gib(), 2),
                   "peak_gib": round(G.peak_gib(), 2)}
            pr("STOCK_ITER " + json.dumps(out, default=float))
        mf.callback = callback
        orig_kernel_t = time.perf_counter()
        # setup time = everything before the first cycle starts (first DIIS-free get_fock call)
        first_cycle_start = {}
        def mark_first(*a, **k):
            if "t" not in first_cycle_start:
                first_cycle_start["t"] = time.perf_counter()
                st = rec.take(); track(st)
                state["t"] = first_cycle_start["t"]
                pr("STOCK_SETUP " + json.dumps({"setup_s": round(first_cycle_start["t"] - orig_kernel_t, 3),
                                                "phases": st, "rss_gib": round(G.rss_gib(), 2)}, default=float))
            return get_fock(*a, **k)
        mf.get_fock = mark_first
        try:
            e = mf.kernel()
        finally:
            ghf_mod.SCF.get_k = orig_get_k
            rec.stop()
        pr(f"STOCK_RESULT {nc} {mol.nao} {e!r} converged {mf.converged} cycles {mf.cycles} "
           f"seconds {time.perf_counter() - t:.2f} gpu_peak_gib {stock_gpu_peak[0]:.2f} peak_rss_gib {G.peak_gib():.2f}")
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
