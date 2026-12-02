"""exchange_occupied, K2: Y_P = C^T B_P (B_P symmetric) stacked contiguously, DSYRK with no copy."""
import numpy as np
from scipy.linalg.blas import dsyrk


def exchange_occupied(integrals, c_occ, block_size):
    naux, n, _ = integrals.shape
    ct = np.ascontiguousarray(c_occ.T)            # (nocc, n)
    step = max(int(block_size), 64)
    k = np.zeros((n, n), order="F")
    for start in range(0, naux, step):
        y = np.matmul(ct, integrals[start:start + step])   # (P, nocc, n): Y[P,i,p] = (C^T B_P)[i,p]
        y = y.reshape(-1, n)                                # (P*nocc, n), C-contiguous
        # y.T is F-contiguous with logical shape (n, P*nocc): trans=0 gives y^T y, no copy.
        k = dsyrk(1.0, y.T, beta=1.0, c=k, trans=0, lower=0, overwrite_c=1)
    k = np.triu(k)
    return 2.0 * (k + np.triu(k, 1).T)
