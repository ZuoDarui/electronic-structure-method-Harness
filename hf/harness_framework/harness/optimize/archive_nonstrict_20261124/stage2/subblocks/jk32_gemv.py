"""jk_occupied_fused32 with GEMV charges (float32 contractions, cached float32 DF tensor)."""
import numpy as np

FUSED_STEP = 16
_CACHE = {}


def _single(integrals):
    key = (id(integrals), integrals.shape)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = (integrals, integrals.astype(np.float32))
    return _CACHE[key][1]


def jk_occupied_fused32(integrals, c_occ, step=FUSED_STEP):
    b32 = _single(integrals)
    naux, n, _ = b32.shape
    nocc = c_occ.shape[1]
    c32 = c_occ.astype(np.float32)
    cvec = 2.0 * np.ascontiguousarray(c32).reshape(n * nocc)
    j = np.zeros((n, n), dtype=np.float32)
    k = np.zeros((n, n), dtype=np.float32)
    for start in range(0, naux, step):
        b = b32[start:start + step]
        p = b.shape[0]
        half = (b.reshape(p * n, n) @ c32).reshape(p, n, nocc)
        charges = half.reshape(p, n * nocc) @ cvec
        j += (charges @ b.reshape(p, n * n)).reshape(n, n)
        flat = half.transpose(1, 0, 2).reshape(n, p * nocc)
        k += flat @ flat.T
    return j.astype(np.float64), 2.0 * k.astype(np.float64)
