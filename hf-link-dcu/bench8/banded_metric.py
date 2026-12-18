"""Overlap metric of a chain molecule as a block-tridiagonal Cholesky factor.

With the AOs ordered along the molecule's principal axis (the order used by
``local_sgx``), S couples only AOs a few tens of bohr apart, so on blocks of
~1000 functions it is block tridiagonal and its Cholesky factor L is block
lower-bidiagonal.  This gives the occupied-space operations of a closed-shell
SCF without any dense N x N factorisation:

* reduced Fock  F' = L^-1 F L^-T            (block solves, O(N^2 b))
* occupied MOs  C = L^-T Y, Y = lowest nocc eigenvectors of F'
* DIIS error    F D S - S D F with F D S = 2 (F C)(S C)^T      (O(N^2 nocc))
* orbital gradient without virtual orbitals,
      ||g||^2 = 4 ||L^-1 R||^2,  R = Y - (S C)(C^T Y),  Y = F C,
  the same quantity as pyscf.scf.hf.get_grad (g_ai = 2 C_v^T F C_o) because
  C_v C_v^T = S^-1 - C_o C_o^T and C^T R = 0.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
from pyscf import lib

from local_sgx import BlockTridiagonal, principal_axis


class BandedMetric:
    def __init__(self, mol, block_ao=1024):
        self.mol = mol
        atom_t = mol.atom_coords(unit="Bohr") @ principal_axis(mol.atom_coords(unit="Bohr"))
        shell_t = atom_t[mol._bas[:, 0]]
        self.shell_perm = np.argsort(shell_t, kind="stable")
        loc = mol.ao_loc_nr()
        self.perm = np.concatenate([np.arange(loc[s], loc[s + 1]) for s in self.shell_perm])
        self.nao = int(loc[-1])
        self.identity = bool(np.array_equal(self.perm, np.arange(self.nao)))
        mol_s = mol.copy()
        mol_s._bas = np.ascontiguousarray(mol._bas[self.shell_perm])
        loc_s = mol_s.ao_loc_nr()
        bounds, shells = [0], [0]
        for sh in range(1, mol_s.nbas):
            if loc_s[sh] - bounds[-1] >= block_ao:
                bounds.append(int(loc_s[sh])); shells.append(sh)
        if self.nao - bounds[-1] < block_ao // 2 and len(bounds) > 1:
            bounds.pop(); shells.pop()
        bounds.append(self.nao); shells.append(mol_s.nbas)
        s = BlockTridiagonal(bounds)
        for k in range(s.nblk):
            s.diag[k] = mol_s.intor("int1e_ovlp", hermi=1,
                                    shls_slice=(shells[k], shells[k + 1], shells[k], shells[k + 1]))
            if k < s.nblk - 1:
                s.off[k] = mol_s.intor("int1e_ovlp", shls_slice=(
                    shells[k + 1], shells[k + 2], shells[k], shells[k + 1]))
        if s.nblk > 2:
            far = mol_s.intor("int1e_ovlp", shls_slice=(shells[2], shells[3], shells[0], shells[1]))
            s.dropped = float(np.abs(far).max())
            if s.dropped > 1e-12:
                raise RuntimeError(f"S couples AOs beyond one block ({s.dropped:.1e}); "
                                   f"increase block_ao={block_ao}")
        s.factorize()
        self.S = s
        self.bounds = s.bounds

    # -------------------------------------------------------- block helpers
    def _lower_solve(self, r):
        """r <- L^-1 r (block forward substitution), r C-ordered (N, m) in sorted order."""
        lkk, lsub = self.S.chol
        b = self.bounds
        for k in range(self.S.nblk):
            rk = r[b[k]:b[k + 1]]
            if k > 0:
                lib.dot(lsub[k - 1], r[b[k - 1]:b[k]], alpha=-1.0, c=rk, beta=1.0)
            rk[:] = scipy.linalg.solve_triangular(lkk[k], rk, lower=True, check_finite=False)
        return r

    def _upper_solve(self, r):
        """r <- L^-T r (block backward substitution)."""
        lkk, lsub = self.S.chol
        b = self.bounds
        for k in range(self.S.nblk - 1, -1, -1):
            rk = r[b[k]:b[k + 1]]
            if k < self.S.nblk - 1:
                lib.dot(lsub[k].T, r[b[k + 1]:b[k + 2]], alpha=-1.0, c=rk, beta=1.0)
            rk[:] = scipy.linalg.solve_triangular(lkk[k], rk, lower=True, trans="T",
                                                  check_finite=False)
        return r

    def _transpose_inplace(self, a):
        b = self.bounds
        for i in range(len(b) - 1):
            ri = slice(b[i], b[i + 1])
            a[ri, ri] = a[ri, ri].T.copy()
            for j in range(i + 1, len(b) - 1):
                rj = slice(b[j], b[j + 1])
                tmp = a[ri, rj].copy()
                a[ri, rj] = a[rj, ri].T
                a[rj, ri] = tmp.T
        return a

    def s_times(self, x_s):
        """S @ x for x in the sorted order."""
        b = self.bounds
        out = np.empty_like(x_s)
        for k in range(self.S.nblk):
            out[b[k]:b[k + 1]] = self.S.matmul_rows(k, lambda l: x_s[b[l]:b[l + 1]])
        return out

    # -------------------------------------------------------- SCF operations
    def reduced_fock(self, fock):
        """F' = L^-1 F_s L^-T in a new sorted-order buffer."""
        p = self.perm
        fp = np.empty((self.nao, self.nao))
        b = self.bounds
        if self.identity:
            np.copyto(fp, fock)
        else:
            for k in range(self.S.nblk):             # F_s, one block row at a time
                fp[b[k]:b[k + 1]] = fock[p[b[k]:b[k + 1]]][:, p]
        self._lower_solve(fp)                         # L^-1 F_s
        self._transpose_inplace(fp)                   # (L^-1 F_s)^T = F_s L^-T
        self._lower_solve(fp)                         # L^-1 F_s L^-T
        return fp

    def occupied(self, fock, nocc):
        """Lowest nocc orbital energies and the occupied MOs C (AO order of mol)."""
        fp = self.reduced_fock(fock)
        e, y = scipy.linalg.eigh(fp, subset_by_index=[0, nocc - 1], driver="evr",
                                 overwrite_a=True, check_finite=False)
        del fp
        y = np.ascontiguousarray(y)
        self._upper_solve(y)                          # C_s = L^-T Y
        if self.identity:
            return e, y
        c = np.empty_like(y)
        c[self.perm] = y
        return e, c

    def s_inverse_norm2(self, y):
        """tr(Y^T S^-1 Y) = ||L^-1 Y_s||^2."""
        z = np.ascontiguousarray(y[self.perm])
        self._lower_solve(z)
        return float(np.einsum("ij,ij->", z, z))

    def sc(self, c):
        """S @ C (AO order) through the block-tridiagonal S."""
        if self.identity:
            return self.s_times(np.ascontiguousarray(c))
        sc_s = self.s_times(np.ascontiguousarray(c[self.perm]))
        out = np.empty_like(sc_s)
        out[self.perm] = sc_s
        return out
