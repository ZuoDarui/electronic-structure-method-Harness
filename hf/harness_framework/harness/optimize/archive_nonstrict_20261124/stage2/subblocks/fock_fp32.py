"""fock_matrix with the fused DF J/K pass in float32 (for SCF cycles far from convergence).

A float32 copy of the DF tensor is made once per tensor and cached (+50% DF memory).
Contractions run in float32; the Fock matrix is returned in float64. This sub-block is
NOT expected to match the float64 reference to 1e-10: the bench measures its error and
speed, and the integrated program only uses it while the SCF residual is large.
"""
import numpy as np

STEP = 16
_CACHE = {}


def _sym(a):
    return 0.5 * (a + a.T)


def _single(integrals):
    key = (id(integrals), integrals.shape)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = (integrals, integrals.astype(np.float32))
    return _CACHE[key][1]


def jk_occupied_fused32(integrals, c_occ, step=STEP):
    b32 = _single(integrals)
    naux, n, _ = b32.shape
    nocc = c_occ.shape[1]
    c32 = c_occ.astype(np.float32)
    j = np.zeros((n, n), dtype=np.float32)
    k = np.zeros((n, n), dtype=np.float32)
    for start in range(0, naux, step):
        b = b32[start:start + step]
        p = b.shape[0]
        half = (b.reshape(p * n, n) @ c32).reshape(p, n, nocc)
        charges = 2.0 * np.einsum("Ppi,pi->P", half, c32)
        j += np.tensordot(charges, b, axes=(0, 0))
        flat = half.transpose(1, 0, 2).reshape(n, p * nocc)
        k += flat @ flat.T
    return j.astype(np.float64), 2.0 * k.astype(np.float64)


def fock_matrix(mode, integrals, hcore, density, c_occ, block_size):
    if mode != "df" or c_occ is None:
        raise ValueError("float32 sub-block covers DF with an occupied factor only")
    j, k = jk_occupied_fused32(integrals, c_occ)
    return _sym(hcore + j - 0.5 * k)
