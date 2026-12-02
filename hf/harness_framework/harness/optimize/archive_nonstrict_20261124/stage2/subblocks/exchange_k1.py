"""exchange_occupied, K1: one large GEMM for the half transform, transpose copy, DSYRK."""
import numpy as np
from scipy.linalg.blas import dsyrk


def exchange_occupied(integrals, c_occ, block_size):
    naux, n, _ = integrals.shape
    nocc = c_occ.shape[1]
    step = max(int(block_size), 64)
    k = np.zeros((n, n), order="F")
    for start in range(0, naux, step):
        b = integrals[start:start + step]
        p = b.shape[0]
        half = (b.reshape(p * n, n) @ c_occ).reshape(p, n, nocc)   # half[P,p,i] = (B_P C)[p,i]
        flat = np.ascontiguousarray(half.transpose(1, 0, 2)).reshape(n, p * nocc)
        # flat.T is F-contiguous with logical shape (P*nocc, n): trans=1 gives flat @ flat^T, no copy.
        k = dsyrk(1.0, flat.T, beta=1.0, c=k, trans=1, lower=0, overwrite_c=1)
    k = np.triu(k)
    return 2.0 * (k + np.triu(k, 1).T)
