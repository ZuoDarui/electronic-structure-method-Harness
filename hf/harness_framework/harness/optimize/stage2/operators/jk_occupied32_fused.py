"""Operator jk_occupied32 (float32), fused implementation: the jk_occupied_fused kernel on the
cached float32 DF tensor. Same inputs/outputs as the reference float32 operator."""
import numpy as np

STEP = 16
_SINGLE = {}


def single_precision_tensor(integrals):
    key = (id(integrals), integrals.shape)
    if key not in _SINGLE:
        _SINGLE.clear()
        _SINGLE[key] = (integrals, integrals.astype(np.float32))
    return _SINGLE[key][1]


def _fused(integrals, c_occ):
    naux, n, _ = integrals.shape
    nocc = c_occ.shape[1]
    j = np.zeros((n, n), dtype=integrals.dtype)
    k = np.zeros((n, n), dtype=integrals.dtype)
    for start in range(0, naux, STEP):
        b = integrals[start:start + STEP]
        p = b.shape[0]
        half = (b.reshape(p * n, n) @ c_occ).reshape(p, n, nocc)
        charges = 2.0 * np.einsum("Ppi,pi->P", half, c_occ)
        j += np.tensordot(charges, b, axes=(0, 0))
        flat = half.transpose(1, 0, 2).reshape(n, p * nocc)
        k += flat @ flat.T
    return j, 2.0 * k


def jk_occupied32(integrals, density, c_occ, block_size):
    j, k = _fused(single_precision_tensor(integrals), c_occ.astype(np.float32))
    return j.astype(np.float64), k.astype(np.float64)
