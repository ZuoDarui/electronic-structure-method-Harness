"""jk_occupied_fused (float64) with the auxiliary charges as one GEMV per block instead of einsum."""
import numpy as np

FUSED_STEP = 16


def jk_occupied_fused(integrals, c_occ, step=FUSED_STEP):
    naux, n, _ = integrals.shape
    nocc = c_occ.shape[1]
    cvec = 2.0 * np.ascontiguousarray(c_occ).reshape(n * nocc)
    j = np.zeros((n, n))
    k = np.zeros((n, n))
    for start in range(0, naux, step):
        b = integrals[start:start + step]
        p = b.shape[0]
        half = (b.reshape(p * n, n) @ c_occ).reshape(p, n, nocc)
        charges = half.reshape(p, n * nocc) @ cvec                 # <B_P, 2 C C^T> as GEMV
        j += (charges @ b.reshape(p, n * n)).reshape(n, n)
        flat = half.transpose(1, 0, 2).reshape(n, p * nocc)
        k += flat @ flat.T
    return j, 2.0 * k
