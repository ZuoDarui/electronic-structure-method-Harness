import os, sys, time, numpy as np
from pyscf import lib
sys.path.insert(0, os.environ["B"])
import run_hybrid_link as R
from chefsi import SubspaceMetric
nc = int(sys.argv[1])
mol = R.sorted_mol(nc)
n = mol.nao; nocc = mol.nelectron // 2; m = int(nocc * 1.05) + 1
print("nao", n, "m", m, "threads", lib.num_threads(), np.__version__, flush=True)
np.show_config() if len(sys.argv) > 2 else None
rng = np.random.default_rng(0)
F = rng.standard_normal((n, n)); F = F + F.T
Z = rng.standard_normal((n, m))
flop = 2.0 * n * n * m
def t(name, f, k=3):
    f(); ts = []
    for _ in range(k):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    print(f"{name:28s} {min(ts):7.3f} s  {flop/min(ts)/1e12:6.3f} TFLOP/s-equiv", flush=True)
t("np.dot(F,Z)", lambda: np.dot(F, Z))
t("lib.dot(F,Z)", lambda: lib.dot(F, Z))
Zf = np.asfortranarray(Z)
t("np.dot(F,Zfortran)", lambda: np.dot(F, Zf))
t("np.dot(Z.T,F).T", lambda: np.dot(Z.T, F))
met = SubspaceMetric(mol)
met._fock = F
print("identity perm", met.identity, "blocks", met.S.nblk)
t("_upper_solve", lambda: met._upper_solve(Z.copy()))
t("_lower_solve", lambda: met._lower_solve(Z.copy()))
t("_apply", lambda: met._apply(Z))
t("_upper_gemm", lambda: met._upper_gemm(Z.copy()))
t("_lower_gemm", lambda: met._lower_gemm(Z.copy()))
# correctness vs the exact reduced Fock on a few columns
fp = met.reduced_fock(F)
x = Z[:, :8].copy()
ref = fp @ x; got = met._apply(x)
print("apply rel err", float(np.abs(got - ref).max() / np.abs(ref).max()))
