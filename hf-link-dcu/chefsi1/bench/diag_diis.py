"""diag_diis.py <carbons> <eig>: hybrid SCF (tau 1e-12) recording, for every DIIS push, the fraction
of entries of the error matrix and of F - F_ref above several thresholds (what the sparse history keeps)."""
import os, sys, time, json, numpy as np
sys.path.insert(0, os.environ["B"])
from pyscf import lib, scf
import run_hybrid_link as R
from hf_hybrid_link import HybridRHF
nc, eig = int(sys.argv[1]), sys.argv[2]
mol = R.sorted_mol(nc)
dm0 = scf.hf.init_guess_by_atom(mol)
nt = lib.num_threads()
s = HybridRHF(mol, link_tau=1e-12, max_iteration=60, diis_space=6, j_threads=nt, k_threads=nt,
              log=lambda m: None, eig=eig)
TH = (1e-12, 1e-11, 1e-10, 1e-9, 1e-8)
d = s.diis
orig = d.push
def frac(a, t):
    n = 0
    for r0 in range(0, a.shape[0], 1024):
        n += int(np.count_nonzero(np.abs(a[r0:r0 + 1024]) > t))
    return round(n / a.size, 4)
def push(err, fock):
    rec = {"err": {f"{t:.0e}": frac(err, t) for t in TH}}
    if d.ref is not None:
        diff = np.empty_like(fock)
        for r0 in range(0, fock.shape[0], 1024):
            diff[r0:r0 + 1024] = fock[r0:r0 + 1024] - d.ref[r0:r0 + 1024].toarray()
        rec["fdiff"] = {f"{t:.0e}": frac(diff, t) for t in TH}
        diff = None
    rec["n"] = len(d.errors) + 1
    print("PUSH", json.dumps(rec), flush=True)
    return orig(err, fock)
d.push = push
e, _ = s.kernel(dm0)
print("RESULT", nc, eig, repr(e), "diis_mb", round(d.nbytes() / 1e6, 1), flush=True)
