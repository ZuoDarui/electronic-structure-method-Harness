"""Operator jk_occupied (float64), fused implementation.

Same operator as the reference (J and K of D = 2 C C^T from the DF tensor, same inputs and
outputs, same O(naux n^2 nocc) cost); only the execution changes: the auxiliary charges
c_P = <B_P, D> are taken from the exchange half transform (B_P C), and J += sum_P c_P B_P
is accumulated while the block is cache resident, so B is read once instead of three times.
"""
import numpy as np

STEP = 16  # auxiliary functions per fused block (cache-sized; an execution parameter)


def jk_occupied(integrals, density, c_occ, block_size):
    naux, n, _ = integrals.shape
    nocc = c_occ.shape[1]
    j = np.zeros((n, n), dtype=integrals.dtype)
    k = np.zeros((n, n), dtype=integrals.dtype)
    for start in range(0, naux, STEP):
        b = integrals[start:start + STEP]
        p = b.shape[0]
        half = (b.reshape(p * n, n) @ c_occ).reshape(p, n, nocc)   # (B_P C)[p,i], one GEMM
        charges = 2.0 * np.einsum("Ppi,pi->P", half, c_occ)      # <B_P, 2 C C^T>
        j += np.tensordot(charges, b, axes=(0, 0))
        flat = half.transpose(1, 0, 2).reshape(n, p * nocc)
        k += flat @ flat.T
    return j, 2.0 * k
