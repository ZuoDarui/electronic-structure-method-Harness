"""bench_k.py <carbons> <threads> [taus] [--sgx] [--exact] [--dm file]

Exchange-only comparison on one density (RHF/cc-pVTZ alkane, atoms sorted
along the chain): LinK at several tau vs PySCF exact K and/or the windowed
SGX K of the optimized hf_cfmm_torch (coarse 30x110 and fine 35x302 grids).
The density is DF-RHF converged (n <= 60) or SAD.
"""
import json, sys, time, resource
from pathlib import Path
import numpy as np
from pyscf import lib, scf, gto
sys.path.insert(0, str(Path(__file__).resolve().parent))
from link_k import LinKExchange
from make_alkane_xyz import write_xyz
import os
TMP = os.environ.get("LINK_TMP", "/tmp/zdr_link")
os.makedirs(TMP, exist_ok=True)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2

def sorted_mol(nc):
    xyz = write_xyz(nc, f"{TMP}/c{nc}.xyz")
    lines = Path(xyz).read_text().splitlines()
    atoms = [l.split() for l in lines[2:] if l.strip()]
    xyz_arr = np.array([[float(v) for v in a[1:4]] for a in atoms])
    c = xyz_arr - xyz_arr.mean(0); ax = np.linalg.svd(c, full_matrices=False)[2][0]
    order = np.argsort(xyz_arr @ ax, kind="stable")
    atom = [(atoms[i][0], tuple(xyz_arr[i])) for i in order]
    return gto.M(atom=atom, basis="cc-pvtz", unit="Angstrom", verbose=0, max_memory=200000)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
nc, nthr = int(args[0]), int(args[1])
taus = [float(t) for t in args[2].split(",")] if len(args) > 2 else [1e-8, 1e-9, 1e-10, 1e-11]
lib.num_threads(nthr)
mol = sorted_mol(nc)
out = {"carbons": nc, "nao": mol.nao, "nbas": mol.nbas, "threads": nthr}
print("SYSTEM", out, flush=True)
dmfile = Path(f"{TMP}/dm_c{nc}.npy")
if "--dm" in sys.argv and dmfile.exists():
    dm = np.load(dmfile); out["dm"] = "file"
elif nc <= 60 and "--sad" not in sys.argv:
    t = time.perf_counter()
    mf = scf.RHF(mol).density_fit(auxbasis="cc-pvtz-jkfit"); mf.conv_tol = 1e-9; mf.verbose = 0
    mf.kernel(); dm = mf.make_rdm1(); np.save(dmfile, dm)
    out["dm"] = "df-rhf"; out["df_rhf_s"] = round(time.perf_counter() - t, 1)
else:
    dm = scf.hf.init_guess_by_atom(mol); out["dm"] = "sad"
print("DM", out.get("dm"), flush=True)
kref = None
if "--exact" in sys.argv:
    t = time.perf_counter()
    kfile = Path(f"{TMP}/kref_c{nc}.npy")
    if out.get("dm") == "file" and kfile.exists():
        kref = np.load(kfile)
    else:
        kref = scf.hf.get_jk(mol, dm, hermi=1, with_j=False)[1]
        np.save(kfile, kref)
    out["exact_s"] = round(time.perf_counter() - t, 1)
    out["Ex_exact"] = float(-0.25 * np.vdot(dm, kref))
    print("EXACT", out["exact_s"], out["Ex_exact"], flush=True)
res = []
lk = None
for tau in taus:
    if lk is None:
        lk = LinKExchange(mol, tau=min(taus), nthreads=nthr)
        out["link_setup"] = lk.setup_stats
    for qqr in ((False, True) if "--qqr" in sys.argv else (False,)):
        t = time.perf_counter(); k = lk.build(dm, tau=tau, qqr=qqr); tl = time.perf_counter() - t
        r = {"tau": tau, "qqr": qqr, "s": round(tl, 2), **lk.last_stats, "Ex": float(-0.25 * np.vdot(dm, k))}
        if kref is not None:
            r["max_dK"] = float(np.abs(k - kref).max()); r["dEx"] = r["Ex"] - out["Ex_exact"]
        print("LINK", json.dumps(r), flush=True); res.append(r)
        del k
out["link"] = res
if "--sgx" in sys.argv:
    import hf_cfmm_torch as h
    hf = h.Hartree_Fock(mol, max_memory=65536, jk_engine="cfmm_rij", dense_backend="cpu",
                        j_threads=8, k_threads=nthr, k_engine="local_sgx",
                        cfmm_options={"order": 12, "theta": 0.3, "box_bohr": 6.0})
    sg = []
    for grid in ((30, 110), (35, 302)):
        for rep in range(2):
            t = time.perf_counter()
            k = hf.build_cosx_k(dm, grid[0], grid[1], cosx_tol=1e-13, auxbasis="weigend")
            r = {"grid": grid, "call": rep, "s": round(time.perf_counter() - t, 2),
                 "Ex": float(-0.25 * np.vdot(dm, k))}
            if kref is not None:
                r["max_dK"] = float(np.abs(k - kref).max()); r["dEx"] = r["Ex"] - out["Ex_exact"]
            print("SGX", json.dumps(r), flush=True); sg.append(r)
            del k
        hf.release_grid("weigend", grid[0], grid[1], True)
    out["sgx"] = sg
out["peak_gib"] = round(rss(), 2)
print("RESULT", json.dumps(out), flush=True)
