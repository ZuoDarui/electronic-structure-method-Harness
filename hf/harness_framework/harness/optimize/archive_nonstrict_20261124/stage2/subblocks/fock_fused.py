"""fock_matrix with a fused single pass over the DF tensor (J and K from the same blocks).

For D = 2 C C^T the auxiliary charges c_P = <B_P, D> = 2 sum_{i,p} Y[P,i,p] C[p,i] come
from the exchange half transform Y_P = C^T B_P, and J += sum_P c_P B_P is accumulated while
the block is still cache resident. The DF tensor is read once per Fock build instead of
three times (two for J, one for K). Exact mode and densities without an occupied factor
fall back to the reference contractions.
"""
import numpy as np
from scipy.linalg.blas import dsyrk

STEP = 16  # auxiliary functions per block (~nao^2*8*STEP bytes)


def _sym(a):
    return 0.5 * (a + a.T)


def _coulomb(mode, integrals, density):
    if mode == "exact":
        return np.einsum("pqrs,rs->pq", integrals, density, optimize=True)
    naux, n, _ = integrals.shape
    flat = integrals.reshape(naux, n * n)
    return (flat.T @ (flat @ density.reshape(n * n))).reshape(n, n)


def _exchange_density(mode, integrals, density, block_size):
    if mode == "exact":
        return np.einsum("prqs,rs->pq", integrals, density, optimize=True)
    n = density.shape[0]
    k = np.zeros((n, n))
    for start in range(0, integrals.shape[0], block_size):
        b = integrals[start:start + block_size]
        k += np.einsum("Pps,Pqs->pq", b @ density, b, optimize=True)
    return k


def jk_occupied_fused(integrals, c_occ, step=STEP):
    naux, n, _ = integrals.shape
    ct = np.ascontiguousarray(c_occ.T)
    j = np.zeros((n, n))
    k = np.zeros((n, n), order="F")
    for start in range(0, naux, step):
        b = integrals[start:start + step]
        y = np.matmul(ct, b)                                  # (P, nocc, n)
        charges = 2.0 * np.einsum("Pip,ip->P", y, ct)         # <B_P, 2 C C^T>
        j += np.tensordot(charges, b, axes=(0, 0))
        k = dsyrk(1.0, y.reshape(-1, n).T, beta=1.0, c=k, trans=0, lower=0, overwrite_c=1)
    k = np.triu(k)
    return j, 2.0 * (k + np.triu(k, 1).T)


def fock_matrix(mode, integrals, hcore, density, c_occ, block_size):
    if mode == "df" and c_occ is not None:
        j, k = jk_occupied_fused(integrals, c_occ)
    else:
        j = _coulomb(mode, integrals, density)
        k = _exchange_density(mode, integrals, density, block_size)
    return _sym(hcore + j - 0.5 * k)
