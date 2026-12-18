"""Memory-lean closed-shell RIJCOSX SCF for long chain molecules (50000+ AOs on one node).

Same method as ``hf_cfmm_torch.Hartree_Fock.solve_rhf`` with jk_engine
"cfmm_rij" and k_engine "local_sgx": a coarse and a fine COSX grid, DIIS,
incremental exchange with a full rebuild every ``kfull_every`` iterations and
before convergence is accepted.  What differs is the storage:

* H and S are CSR matrices built shell block by shell block;
* the SCF loop holds at most four dense N x N matrices (D, Delta D, K, F);
  the Coulomb matrix is turned into the Fock matrix in place;
* the DIIS history is sparse (entries below ``diis_tol`` dropped);
* orbitals: block-tridiagonal Cholesky of S, occupied eigenvectors of
  L^-1 F L^-T only; the DIIS error F D S - S D F = 2 (F C)(S C)^T - h.c. and
  the orbital gradient come from the occupied MOs (banded_metric).
"""

from __future__ import annotations

import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.linalg.blas
import scipy.sparse
from pyscf import lib, scf

import hf_cfmm_torch as h
from banded_metric import BandedMetric


def rss_gib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024 ** 2
    return float("nan")


def peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def sparse_int1e(mol, intors, tol=1e-14, rows=256):
    """CSR sum of one-electron integrals, computed one shell row block at a time."""
    loc = mol.ao_loc_nr()
    parts, s0 = [], 0
    while s0 < mol.nbas:
        s1 = s0
        while s1 < mol.nbas and loc[s1 + 1] - loc[s0] <= rows:
            s1 += 1
        s1 = max(s1, s0 + 1)
        block = sum(mol.intor(name, shls_slice=(s0, s1, 0, mol.nbas)) for name in intors)
        parts.append(scipy.sparse.csr_matrix(np.where(np.abs(block) > tol, block, 0.0)))
        s0 = s1
    return scipy.sparse.vstack(parts, format="csr")


def add_sparse_inplace(dense, sp, rows=2048):
    for r0 in range(0, dense.shape[0], rows):
        dense[r0:r0 + rows] += sp[r0:r0 + rows].toarray()


def trace_sparse(sp, dense):
    """tr(S D) = sum_ij S_ij D_ji for symmetric D."""
    coo = sp.tocoo()
    return float(np.dot(coo.data, dense[coo.row, coo.col]))


def axpy_rows(y, x, a, rows=2048):
    """y += a x, row block by row block.

    BLAS daxpy on the flattened matrices takes a 32-bit length: at N = 50024
    (N^2 = 2.5e9 > 2^31) it silently updates only part of the matrix.
    """
    for r0 in range(0, y.shape[0], rows):
        if a == 1.0:
            y[r0:r0 + rows] += x[r0:r0 + rows]
        else:
            y[r0:r0 + rows] += a * x[r0:r0 + rows]
    return y


def dot_rows(a, b, rows=2048):
    """sum(a * b) in row blocks (no length limit)."""
    return float(sum(np.vdot(a[r0:r0 + rows], b[r0:r0 + rows])
                     for r0 in range(0, a.shape[0], rows)))


def norm_rows(a, rows=2048):
    return float(np.sqrt(dot_rows(a, a, rows)))


def antisymmetrize_inplace(a, bs=2048):
    """a <- a - a^T, block by block (no N x N temporary)."""
    n = a.shape[0]
    for i0 in range(0, n, bs):
        i1 = min(n, i0 + bs)
        d = a[i0:i1, i0:i1]
        d[:] = d - d.T.copy()
        for j0 in range(i1, n, bs):
            j1 = min(n, j0 + bs)
            upper = a[i0:i1, j0:j1] - a[j0:j1, i0:i1].T
            a[i0:i1, j0:j1] = upper
            a[j0:j1, i0:i1] = -upper.T
    return a


class SparseDIIS:
    def __init__(self, space=8, tol=1e-12):
        self.space, self.tol = int(space), float(tol)
        self.errors, self.focks = [], []
        self.gram = np.zeros((0, 0))

    def _csr(self, a, rows=1024):
        parts = []
        for r0 in range(0, a.shape[0], rows):
            b = a[r0:r0 + rows]
            parts.append(scipy.sparse.csr_matrix(np.where(np.abs(b) > self.tol, b, 0.0)))
        return scipy.sparse.vstack(parts, format="csr")

    def push(self, err, fock):
        e, f = self._csr(err), self._csr(fock)
        n = len(self.errors)
        g = np.zeros((n + 1, n + 1))
        g[:n, :n] = self.gram
        g[n, :n] = g[:n, n] = [float(e.multiply(o).sum()) for o in self.errors]
        g[n, n] = float(e.data @ e.data)
        self.errors.append(e); self.focks.append(f); self.gram = g
        if n + 1 > self.space:
            self.errors.pop(0); self.focks.pop(0); self.gram = self.gram[1:, 1:].copy()

    def extrapolate(self):
        if len(self.errors) < 2:
            return None
        c = h._diis_coefficients(self.gram)
        if c is None:
            return None
        acc = self.focks[0] * float(c[0])
        for ci, f in zip(c[1:], self.focks[1:]):
            acc = acc + f * float(ci)
        return acc.toarray()

    def nbytes(self):
        return int(sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
                       for m in self.errors + self.focks))

    def clear(self):
        self.__init__(self.space, self.tol)


class LargeRHF:
    def __init__(self, mol, auxbasis="weigend", grids=((30, 110), (35, 302)), tol=1e-8,
                 grid_switch_energy_tol=1e-5, kfull_every=5, max_iteration=60,
                 j_threads=8, k_threads=48, cfmm_options=None, local_sgx_options=None,
                 diis_space=8, diis_tol=1e-12, max_memory_mb=65536, log=print):
        self.mol, self.auxbasis, self.grids = mol, auxbasis, [tuple(g) for g in grids]
        self.tol, self.switch_tol = float(tol), float(grid_switch_energy_tol)
        self.kfull_every, self.max_iteration = int(kfull_every), int(max_iteration)
        self.log = log
        self.hf = h.Hartree_Fock(
            mol, max_memory=max_memory_mb, jk_engine="cfmm_rij", dense_backend="cpu",
            j_threads=j_threads, k_threads=k_threads, k_engine="local_sgx",
            cfmm_options=cfmm_options or {"order": 12, "theta": 0.3, "box_bohr": 6.0},
            local_sgx_options=local_sgx_options)
        self.diis = SparseDIIS(diis_space, diis_tol)
        self.records = []

    def note(self, msg, **kv):
        kv.update(rss_gib=round(rss_gib(), 2), peak_gib=round(peak_gib(), 2))
        self.log(f"{msg} " + json.dumps(kv, default=float))

    # J and K together, as in solve_rhf
    def _jk(self, dm_j, dm_k, grid, screen_dm=None):
        def coulomb():
            lib.num_threads(self.hf.j_threads)
            t = time.perf_counter()
            return self.hf.build_ri_j(dm_j, self.auxbasis), time.perf_counter() - t
        def exchange():
            lib.num_threads(self.hf.k_threads)
            t = time.perf_counter()
            k = self.hf.build_cosx_k(dm_k, grid[0], grid[1], cosx_tol=1e-13,
                                     screen_dm=screen_dm, auxbasis=self.auxbasis)
            return k, time.perf_counter() - t
        with ThreadPoolExecutor(max_workers=2) as pool:
            fj, fk = pool.submit(coulomb), pool.submit(exchange)
            (j, tj), (k, tk) = fj.result(), fk.result()
        return j, k, tj, tk

    def _fock_energy(self, dm, j, k):
        """Energy of dm; j is overwritten by the Fock matrix H + J - K/2 and returned."""
        e_h = trace_sparse(self.H, dm)
        e_j = dot_rows(dm, j); e_k = dot_rows(dm, k)
        energy = self.enuc + e_h + 0.5 * e_j - 0.25 * e_k
        axpy_rows(j, k, -0.5)
        add_sparse_inplace(j, self.H)
        terms = {"one_electron": e_h, "coulomb": 0.5 * e_j, "exchange": -0.25 * e_k,
                 "electrons": trace_sparse(self.S, dm)}
        if not (terms["coulomb"] > 0 and terms["exchange"] < 0 and energy < 0):
            raise RuntimeError(f"unphysical energy terms {terms}")
        return energy, j, terms

    def _grad(self, fock, c):
        y = lib.dot(fock, c)
        r = y - lib.dot(self.metric.sc(c), lib.dot(c.T, y))
        nocc, nao = c.shape[1], c.shape[0]
        return float(np.sqrt(max(4.0 * self.metric.s_inverse_norm2(r), 0.0) / (nocc * (nao - nocc))))

    def _diis_error(self, fock, c):
        half = 2.0 * lib.dot(lib.dot(fock, c), self.metric.sc(c).T)
        return antisymmetrize_inplace(half)

    def kernel(self, dm0):
        mol = self.mol
        t0 = time.perf_counter()
        self.H = sparse_int1e(mol, ("int1e_kin", "int1e_nuc"))
        self.S = sparse_int1e(mol, ("int1e_ovlp",))
        self.metric = BandedMetric(mol)
        self.enuc = mol.energy_nuc()
        nocc = mol.nelectron // 2
        self.note("SETUP one-electron + metric", seconds=round(time.perf_counter() - t0, 1),
                  h_nnz_frac=self.H.nnz / mol.nao ** 2, s_blocks=self.metric.S.nblk)
        dm = np.asarray(dm0, dtype=np.float64)
        total_it = 0
        energy = None
        for stage, grid in enumerate(self.grids):
            last = stage == len(self.grids) - 1
            t = time.perf_counter()
            j, k, tj, tk = self._jk(dm, dm, grid)
            e_old, fock, terms = self._fock_energy(dm, j, k)
            j = None
            self.note(f"STAGE {grid[0]}x{grid[1]} initial Fock", energy=e_old, j_s=round(tj, 1),
                      k_s=round(tk, 1), k=self.hf.last_k_stats, **terms)
            self.diis.clear()
            c = None
            since_full = 0
            for it in range(1, self.max_iteration + 1):
                total_it += 1
                ti = time.perf_counter()
                if c is not None:
                    err = self._diis_error(fock, c)
                    err_norm = norm_rows(err)
                    self.diis.push(err, fock)
                    err = None
                    f_diag = self.diis.extrapolate()
                else:
                    err_norm, f_diag = float("nan"), None
                td = time.perf_counter()
                mo_e, c = self.metric.occupied(fock if f_diag is None else f_diag, nocc)
                f_diag = None
                dm_new = 2.0 * lib.dot(c, c.T)
                np.subtract(dm_new, dm, out=dm)            # dm now holds Delta D
                ddm = dm
                dm_err = norm_rows(ddm)
                fock = None
                teig = time.perf_counter() - td
                since_full += 1
                full = since_full >= self.kfull_every
                if full:
                    ddm = None; k = None
                    j, k, tj, tk = self._jk(dm_new, dm_new, grid)
                    since_full = 0
                else:
                    j, dk, tj, tk = self._jk(dm_new, ddm, grid, screen_dm=dm_new)
                    ddm = None
                    axpy_rows(k, dk, 1.0)
                    dk = None
                dm = dm_new; dm_new = None
                energy, fock, terms = self._fock_energy(dm, j, k)
                j = None
                grad = self._grad(fock, c)
                de = abs(energy - e_old)
                converged = de < self.tol and grad < self.tol
                if converged and not full:          # confirm with a full exchange build
                    fock = None; k = None
                    j, k, tj2, tk2 = self._jk(dm, dm, grid)
                    energy, fock, terms = self._fock_energy(dm, j, k)
                    j = None
                    grad = self._grad(fock, c)
                    de = abs(energy - e_old)
                    converged = de < self.tol and grad < self.tol
                    tj += tj2; tk += tk2; since_full = 0; full = True
                switch = (not last) and de < self.switch_tol
                self.note(f"ITER {grid[0]}x{grid[1]} {it}", energy=energy, delta_e=de,
                          delta_dm=dm_err, diis_err=err_norm, grad=grad,
                          k_build="full" if full else "incremental", j_s=round(tj, 1),
                          k_s=round(tk, 1), eigh_s=round(teig, 1),
                          iter_s=round(time.perf_counter() - ti, 1),
                          homo=float(mo_e[-1]), diis_mb=round(self.diis.nbytes() / 1e6, 1), **terms)
                e_old = energy
                if switch or converged:
                    break
            else:
                raise RuntimeError(f"no convergence on grid {grid}")
            if not last:
                self.hf.release_grid(self.auxbasis, grid[0], grid[1], True)
                fock = None; k = None
        self.note("FINAL", energy=energy, iterations=total_it,
                  seconds=round(time.perf_counter() - t0, 1), **terms)
        return energy, dm
