"""Check LinK K against PySCF's exact K: test_link.py <xyz or alkane n> [tau]"""
import sys, time
import numpy as np
from pyscf import gto, scf, lib
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from link_k import LinKExchange
from make_alkane_xyz import write_xyz
n = int(sys.argv[1]); tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-10
xyz = write_xyz(n, f"/tmp/link_c{n}.xyz")
mol = gto.M(atom=str(xyz), basis="cc-pvtz", verbose=0)
print("nao", mol.nao, "nbas", mol.nbas, flush=True)
dm = scf.hf.init_guess_by_minao(mol)
rng = np.random.default_rng(1)
dm2 = dm + 0.01 * (lambda a: a + a.T)(rng.standard_normal(dm.shape)) * np.exp(-0.0)
for name, d in (("minao", dm), ("perturbed", dm2)):
    t = time.perf_counter(); kref = scf.hf.get_jk(mol, d, hermi=1, with_j=False)[1]; tr = time.perf_counter() - t
    lk = LinKExchange(mol, tau=tau, nthreads=lib.num_threads())
    t = time.perf_counter(); k = lk.build(d); tl = time.perf_counter() - t
    err = np.abs(k - kref).max(); de = np.einsum("ij,ij", d, k - kref) * 0.25
    print(name, "max|dK|", err, "dE_x", de, "pyscf_s", round(tr, 2), "link_s", round(tl, 2), lk.last_stats, flush=True)
