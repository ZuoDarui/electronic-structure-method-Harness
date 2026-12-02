import numpy as np, time, sys
sys.path.insert(0, "/tmp/zdr-esm-w64/src/harness_framework")
from harness_engineering.optimize.large_problem import load_panels
P = load_panels("/dev/shm/zdr-esm-w64/water64/panels")
c = np.load("/dev/shm/zdr-esm-w64/work/refs/water64.npz")["mo_coeff"][:, :320].copy()
items = list(zip(P["atom_rows"], P["cols"], P["blocks"]))
n, naux, ncol = 3712, 4544, 320
def sweep(mode, h=None):
    g = w = 0.0
    for (a0, a1), cols, b in items:
        na = a1 - a0; cc = c[cols]
        if mode == "rows":
            t0 = time.perf_counter()
            for r in range(na): np.matmul(b[:, r, :], cc, out=h[a0 + r])
            g += time.perf_counter() - t0
        else:
            t0 = time.perf_counter(); half = b.reshape(naux * na, cols.size) @ cc; t1 = time.perf_counter(); g += t1 - t0
            if h is not None:
                h[a0:a1] = half.reshape(naux, na, ncol).transpose(1, 0, 2); w += time.perf_counter() - t1
    return g, w
def report(label, r): print("%-46s gemm %.1f s  write %.1f s" % (label, r[0], r[1]), flush=True)
report("E1 plain sweep", sweep("atom"))
h = np.empty((n, naux, ncol)); report("E2 plain sweep, untouched 43 GB h exists", sweep("atom"))
report("E3 sweep + transpose into fresh h", sweep("atom", h))
report("E4 sweep + transpose into touched h", sweep("atom", h))
h2 = np.empty((n, naux, ncol)); report("E5 rows into fresh h", sweep("rows", h2))
report("E6 rows into touched h", sweep("rows", h2))
del h2
import scipy.linalg.blas
report("E7 plain sweep after importing scipy", sweep("atom"))
report("E8 rows into touched h after scipy", sweep("rows", h))
