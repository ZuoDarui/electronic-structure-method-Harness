"""Spatially windowed SGX exchange built from PySCF's own SGX kernels.

PySCF's ``sgx_jk.get_k_only`` loops over every shell (and an nbas x nbas
bound matrix) for each 224-point grid batch, and its two sparse dot products
scan every shell per grid block, so one exchange build costs O(N^2) to
O(N^3) in the molecule size even though the physics is local.

Here the grid is split into slabs along the molecule's principal axis.  Each
slab ("window") keeps

* its own grid points, with the full-molecule Becke weights unchanged;
* a sub-molecule made of the shells whose centres lie within the slab plus a
  buffer on both sides (a ``_bas`` slice of the sorted molecule);
* its own ``sgx_jk.SGXData`` (integral bounds, density screening), whose
  per-block energy tolerance is reset to the full-molecule value
  ``etol / nblk_total`` so the C screening sees the same thresholds.

For one density the exchange is then, with P the overlap-fit projector and
X the AO values on the window grid (all on window shells only):

    fg = (P D)[W, W]^T X^T            dense local GEMM
    gv = SGXnr_direct_k_drv(fg)        PySCF integral kernel on the window
    K[W, W] += (w X)^T gv^T            dense local GEMM

and finally K <- P^T K, K <- (K + K^T) / 2, exactly as ``get_k_only`` does.
Every grid point belongs to exactly one window, so nothing is double counted.
Truncation enters only through the buffer: products X_u(g) (PD)_uj A_ij(g)
with j or i farther than ``buffer_bohr`` from the slab are dropped.

The overlap-fit metric sn = sum_g w X^T X is accumulated window by window;
P = (sn^-1 S + 1) / 2 is still formed with a dense solve (the PySCF form).
"""

from __future__ import annotations

import math
import time

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.dft import gen_grid
from pyscf.sgx import sgx_jk
from pyscf.sgx.sgx_jk import SGX_BLKSIZE, BLKSIZE, SGXData, _gen_k_direct


def principal_axis(points):
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axis = vt[0]
    # Deterministic sign: the largest component positive.
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    return axis


class BlockTridiagonal:
    """Symmetric block-tridiagonal matrix on shell-aligned AO blocks.

    In the axis-sorted AO order the numerical overlap sn and the analytic
    overlap S couple only AOs whose centres are a few tens of bohr apart, so
    with blocks wider than that coupling both are block tridiagonal.  The
    overlap-fit projector P = (sn^-1 S + 1) / 2 is then applied with a block
    Cholesky factorisation (BLAS-3, O(N^2 b) for N right-hand sides) instead
    of a dense O(N^3) solve, and P itself is never formed.
    """

    def __init__(self, bounds):
        self.bounds = np.asarray(bounds, dtype=np.int64)   # AO block edges
        self.nblk = len(self.bounds) - 1
        size = np.diff(self.bounds)
        self.diag = [np.zeros((n, n)) for n in size]
        self.off = [np.zeros((size[k + 1], size[k])) for k in range(self.nblk - 1)]
        self.chol = None
        self.dropped = 0.0                                  # largest entry outside the pattern

    def block_of(self, ao):
        return int(np.searchsorted(self.bounds, ao, side="right") - 1)

    def add_dense(self, a0, mat):
        """Add a dense square block whose top-left AO is ``a0``."""
        a1 = a0 + mat.shape[0]
        k0, k1 = self.block_of(a0), self.block_of(a1 - 1)
        b = self.bounds
        for k in range(k0, k1 + 1):
            r0, r1 = max(a0, b[k]), min(a1, b[k + 1])
            for l in range(k0, k1 + 1):
                c0, c1 = max(a0, b[l]), min(a1, b[l + 1])
                part = mat[r0 - a0:r1 - a0, c0 - a0:c1 - a0]
                if k == l:
                    self.diag[k][r0 - b[k]:r1 - b[k], c0 - b[l]:c1 - b[l]] += part
                elif k == l + 1:
                    self.off[l][r0 - b[k]:r1 - b[k], c0 - b[l]:c1 - b[l]] += part
                elif k + 1 == l:
                    continue                                  # upper triangle: symmetric copy
                elif part.size:
                    self.dropped = max(self.dropped, float(np.abs(part).max()))

    def symmetrize(self):
        for k in range(self.nblk):
            self.diag[k] = 0.5 * (self.diag[k] + self.diag[k].T)

    def factorize(self):
        """Block Cholesky: L_kk L_kk^T = A_kk - L_k,k-1 L_k,k-1^T, L_k+1,k = A_k+1,k L_kk^-T."""
        lkk, lsub = [], []
        for k in range(self.nblk):
            a = self.diag[k].copy()
            if k > 0:
                a -= lib.dot(lsub[k - 1], lsub[k - 1].T)
            l = scipy.linalg.cholesky(a, lower=True, overwrite_a=True)
            lkk.append(l)
            if k < self.nblk - 1:
                lsub.append(scipy.linalg.solve_triangular(l, self.off[k].T, lower=True).T)
        self.chol = (lkk, lsub)

    def solve_inplace(self, r):
        """r <- A^-1 r for a C-ordered (N, m) right-hand side."""
        lkk, lsub = self.chol
        b = self.bounds
        for k in range(self.nblk):                            # forward: L y = r
            rk = r[b[k]:b[k + 1]]
            if k > 0:
                lib.dot(lsub[k - 1], r[b[k - 1]:b[k]], alpha=-1.0, c=rk, beta=1.0)
            rk[:] = scipy.linalg.solve_triangular(lkk[k], rk, lower=True)
        for k in range(self.nblk - 1, -1, -1):                # backward: L^T x = y
            rk = r[b[k]:b[k + 1]]
            if k < self.nblk - 1:
                lib.dot(lsub[k].T, r[b[k + 1]:b[k + 2]], alpha=-1.0, c=rk, beta=1.0)
            rk[:] = scipy.linalg.solve_triangular(lkk[k], rk, lower=True, trans="T")
        return r

    def matmul_rows(self, k, rows_of):
        """(A @ X)[block k, :] where ``rows_of(l)`` returns X[block l, :]."""
        out = lib.dot(self.diag[k], rows_of(k))
        if k > 0:
            lib.dot(self.off[k - 1], rows_of(k - 1), c=out, beta=1.0)
        if k < self.nblk - 1:
            lib.dot(self.off[k].T, rows_of(k + 1), c=out, beta=1.0)
        return out


class _Window:
    __slots__ = ("g0", "g1", "s0", "s1", "a0", "a1", "mol", "grids", "data",
                 "k_part", "nao", "ao_t")


class LocalSGXK:
    """Windowed SGX exchange; same mathematics as PySCF SGX (sym. overlap fit)."""

    def __init__(self, mol, coords, weights, direct_scf_tol=1e-13,
                 core_bohr=40.0, buffer_bohr=60.0, chunk_grids=128 * SGX_BLKSIZE,
                 potential_screen=True, fit_ovlp=True, max_memory_mb=8000,
                 block_ao=1024, screen_etol=None, screen_vtol=None,
                 taper_bohr=20.0):
        self.mol = mol
        self.direct_scf_tol = float(direct_scf_tol)
        self.core_bohr = float(core_bohr)
        self.buffer_bohr = float(buffer_bohr)
        self.chunk = max(SGX_BLKSIZE, int(chunk_grids) // SGX_BLKSIZE * SGX_BLKSIZE)
        self.potential_screen = bool(potential_screen)
        self.fit_ovlp = bool(fit_ovlp)
        self.max_memory_mb = float(max_memory_mb)
        self.block_ao = int(block_ao)
        # Screening tolerances of the per-window SGXData; None keeps PySCF's
        # defaults (etol = direct_scf_tol, vtol = sqrt(etol)).
        self.screen_etol = screen_etol
        self.screen_vtol = screen_vtol
        # Smooth range limit along the axis between a grid point and an AO
        # centre: weight 1 below buffer_bohr - taper_bohr, cos^2 down to 0 at
        # buffer_bohr.  The same weight multiplies fg[j, g] and gv[i, g], so
        # the exchange form stays symmetric and positive semidefinite and no
        # longer depends on where the window edges are.  None keeps the hard
        # window truncation.
        self.taper_bohr = None if taper_bohr is None else float(taper_bohr)
        self.stats = {}

        t0 = time.perf_counter()
        atom_xyz = mol.atom_coords(unit="Bohr")
        self.axis = principal_axis(atom_xyz)
        atom_t = atom_xyz @ self.axis
        shell_t = atom_t[mol._bas[:, 0]]
        self.shell_perm = np.argsort(shell_t, kind="stable")
        self.shell_t = shell_t[self.shell_perm]
        ao_loc = mol.ao_loc_nr()
        self.ao_perm = np.concatenate([np.arange(ao_loc[s], ao_loc[s + 1])
                                       for s in self.shell_perm])
        # Atoms already ordered along the axis: no AO permutation at all.
        self.identity = bool(np.array_equal(self.ao_perm, np.arange(self.ao_perm.size)))
        mol_s = mol.copy()
        mol_s._bas = np.ascontiguousarray(mol._bas[self.shell_perm])
        self.mol_s = mol_s
        self.ao_loc_s = mol_s.ao_loc_nr()
        self.nao = int(self.ao_loc_s[-1])

        coords = np.asarray(coords, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        grid_t = coords @ self.axis
        order = np.argsort(grid_t, kind="stable")
        self.coords = np.ascontiguousarray(coords[order])
        self.weights = np.ascontiguousarray(weights[order])
        self.grid_t = grid_t[order]
        self.ngrids = int(self.weights.size)
        self.nblk_total = (self.ngrids + SGX_BLKSIZE - 1) // SGX_BLKSIZE
        self.nblk_ni_total = (self.ngrids + BLKSIZE - 1) // BLKSIZE
        self.windows = None
        self.proj = None
        self.stats["init_s"] = time.perf_counter() - t0

    # ----------------------------------------------------------------- setup
    def _make_windows(self):
        t_lo, t_hi = float(self.grid_t[0]), float(self.grid_t[-1])
        nwin = max(1, int(math.ceil((t_hi - t_lo) / self.core_bohr)))
        edges = np.linspace(t_lo, t_hi, nwin + 1)
        edges[-1] = np.inf
        windows = []
        g_start = 0
        for k in range(nwin):
            g_end = int(np.searchsorted(self.grid_t, edges[k + 1], side="left"))
            if k == nwin - 1:
                g_end = self.ngrids
            if g_end <= g_start:
                continue
            w = _Window()
            w.g0, w.g1 = g_start, g_end
            lo = self.grid_t[g_start] - self.buffer_bohr
            hi = self.grid_t[g_end - 1] + self.buffer_bohr
            w.s0 = int(np.searchsorted(self.shell_t, lo, side="left"))
            w.s1 = int(np.searchsorted(self.shell_t, hi, side="right"))
            windows.append(w)
            g_start = g_end
        return windows

    def _window_mol(self, s0, s1):
        mol_w = self.mol_s.copy()
        mol_w._bas = np.ascontiguousarray(self.mol_s._bas[s0:s1])
        return mol_w

    def _setup_window(self, w):
        from pyscf.sgx.sgx import _make_opt

        mol_w = self._window_mol(w.s0, w.s1)
        coords = self.coords[w.g0:w.g1]
        grids = gen_grid.Grids(mol_w)
        grids.coords = coords
        grids.weights = self.weights[w.g0:w.g1]
        grids.non0tab = grids.make_mask(mol_w, coords)
        # Every shell that is non-zero on the core grid must be in the window.
        active = np.flatnonzero(grids.non0tab.any(axis=0))
        if active.size and (active[0] == 0 and w.s0 > 0
                            or active[-1] == mol_w.nbas - 1 and w.s1 < self.mol_s.nbas):
            return False
        grids.screen_index = grids.non0tab
        grids.atm_idx = np.zeros(coords.shape[0], dtype=np.int32)
        data = SGXData(mol_w, grids, fit_ovlp=False, sym_ovlp=False,
                       max_memory=self.max_memory_mb, hermi=1,
                       bound_algo="sample_pos",
                       sgxopt=_make_opt(mol_w, False, self.direct_scf_tol),
                       etol="auto" if self.screen_etol is None else float(self.screen_etol),
                       vtol=(None if not self.potential_screen else
                             "auto" if self.screen_vtol is None else float(self.screen_vtol)),
                       direct_scf_tol=self.direct_scf_tol)
        data.build()
        # Same per-block energy budget as one SGX build over the whole grid.
        data._etol_per_sgx_block = data._etol / self.nblk_total
        data._etol_per_ni_block = data._etol / self.nblk_ni_total
        data._setup_opt()
        w.mol, w.grids, w.data = mol_w, grids, data
        w.a0, w.a1 = int(self.ao_loc_s[w.s0]), int(self.ao_loc_s[w.s1])
        w.nao = w.a1 - w.a0
        w.k_part = _gen_k_direct(mol_w, "s2", self.direct_scf_tol, data)
        loc_w = data._ao_loc
        w.ao_t = np.repeat(self.shell_t[w.s0:w.s1], np.diff(loc_w))
        return True

    def _iter_chunks(self, w):
        ng = w.g1 - w.g0
        for i0 in range(0, ng, self.chunk):
            i1 = min(ng, i0 + self.chunk)
            yield i0, i1

    def _ao(self, w, i0, i1, out=None):
        """AO values on grid rows [i0, i1) and the AO column range that is non-zero."""
        mask = w.grids.non0tab[i0 // BLKSIZE:]
        ao = w.mol.eval_gto("GTOval", w.grids.coords[i0:i1], non0tab=mask, out=out)
        nb = (i1 - i0 + BLKSIZE - 1) // BLKSIZE
        shells = np.flatnonzero(mask[:nb].any(axis=0))
        if shells.size == 0:
            return ao, 0, 0
        loc = w.data._ao_loc
        return ao, int(loc[shells[0]]), int(loc[shells[-1] + 1])

    def setup(self):
        if self.windows is not None:
            return
        t0 = time.perf_counter()
        windows = self._make_windows()
        grow = 0
        for w in windows:
            while not self._setup_window(w):
                grow += 1
                w.s0 = max(0, w.s0 - 8)
                w.s1 = min(self.mol_s.nbas, w.s1 + 8)
        self.windows = windows
        t1 = time.perf_counter()
        self.proj = self._overlap_projector() if self.fit_ovlp else None
        t2 = time.perf_counter()
        sizes = [w.nao for w in windows]
        self.stats.update({
            "windows": len(windows), "window_nao_max": int(max(sizes)),
            "window_nao_mean": float(np.mean(sizes)), "window_grow_steps": grow,
            "setup_windows_s": t1 - t0, "setup_proj_s": t2 - t1,
            "ngrids": self.ngrids,
        })
        if self.proj is not None:
            self.stats.update({"proj_blocks": self.sn.nblk,
                               "proj_dropped_sn": self.sn.dropped,
                               "proj_dropped_s": self.ovlp.dropped})

    def _block_bounds(self):
        """Shell-aligned AO block edges of about ``block_ao`` functions."""
        loc = self.ao_loc_s
        bounds = [0]
        for sh in range(1, len(loc) - 1):
            if loc[sh] - bounds[-1] >= self.block_ao:
                bounds.append(int(loc[sh]))
        if self.nao - bounds[-1] < self.block_ao // 2 and len(bounds) > 1:
            bounds.pop()
        bounds.append(self.nao)
        return bounds

    def _overlap_projector(self):
        """Block-tridiagonal sn (grid) and S (analytic), sn factorised."""
        bounds = self._block_bounds()
        sn = BlockTridiagonal(bounds)
        for w in self.windows:
            block = np.zeros((w.nao, w.nao))
            for i0, i1 in self._iter_chunks(w):
                ao, k0, k1 = self._ao(w, i0, i1)
                if k1 <= k0:
                    continue
                act = ao[:, k0:k1]
                wt = w.grids.weights[i0:i1]
                block[k0:k1, k0:k1] += lib.dot(act.T, act * wt[:, None])
            sn.add_dense(w.a0, block)
        sn.symmetrize()
        sn.factorize()
        # Analytic overlap on the same pattern; the shell edges of every block.
        ovlp = BlockTridiagonal(bounds)
        shell_of = {int(a): sh for sh, a in enumerate(self.ao_loc_s)}
        sb = [shell_of[int(a)] for a in bounds]
        for k in range(ovlp.nblk):
            ovlp.diag[k] = self.mol_s.intor(
                "int1e_ovlp", hermi=1, shls_slice=(sb[k], sb[k + 1], sb[k], sb[k + 1]))
            if k < ovlp.nblk - 1:
                ovlp.off[k] = self.mol_s.intor(
                    "int1e_ovlp", shls_slice=(sb[k + 1], sb[k + 2], sb[k], sb[k + 1]))
        if ovlp.nblk > 2:   # overlap that would fall outside the tridiagonal pattern
            far = self.mol_s.intor("int1e_ovlp", shls_slice=(sb[2], sb[3], sb[0], sb[1]))
            ovlp.dropped = float(np.abs(far).max())
        if max(sn.dropped, ovlp.dropped) > 1e-12:
            raise RuntimeError(
                f"overlap couples AOs beyond one block (dropped sn={sn.dropped:.1e}, "
                f"S={ovlp.dropped:.1e}); increase block_ao={self.block_ao}")
        self.sn, self.ovlp = sn, ovlp
        return True

    def _apply_proj(self, out, rows_of):
        """out <- P X = (sn^-1 S X + X) / 2 for X given by blocks ``rows_of(l)``."""
        b = self.sn.bounds
        for k in range(self.sn.nblk):
            out[b[k]:b[k + 1]] = self.ovlp.matmul_rows(k, rows_of)
        self.sn.solve_inplace(out)
        for k in range(self.sn.nblk):
            out[b[k]:b[k + 1]] += rows_of(k)
            out[b[k]:b[k + 1]] *= 0.5
        return out

    def _apply_proj_t_inplace(self, vk, work):
        """vk <- P^T vk = (S sn^-1 vk + vk) / 2, using ``work`` (same shape) as scratch."""
        np.copyto(work, vk)
        self.sn.solve_inplace(work)
        b = self.sn.bounds
        rows = lambda l: work[b[l]:b[l + 1]]
        for k in range(self.sn.nblk):
            vk[b[k]:b[k + 1]] += self.ovlp.matmul_rows(k, rows)
            vk[b[k]:b[k + 1]] *= 0.5
        return vk

    # ----------------------------------------------------------------- build
    def _to_sorted(self, matrix):
        p = self.ao_perm
        return np.ascontiguousarray(matrix[np.ix_(p, p)])

    def _from_sorted(self, matrix):
        out = np.empty_like(matrix)
        p = self.ao_perm
        out[np.ix_(p, p)] = matrix
        return out

    def _taper(self, w, i0, i1):
        """Smooth range limit c(|t_j - t_g|) for the chunk, or None.

        Returns (zero_rows, mid_rows, mid_weights): rows whose weight is 1 on
        the whole chunk are left out, rows whose weight is 0 are listed, and
        only the rows inside the taper band get an explicit weight matrix.
        """
        if self.taper_bohr is None:
            return None
        r2 = self.buffer_bohr
        r1 = r2 - self.taper_bohr
        tg = self.grid_t[w.g0 + i0:w.g0 + i1]
        lo, hi = float(tg[0]), float(tg[-1])          # grid_t is sorted
        t = w.ao_t
        dmin = np.maximum(0.0, np.maximum(lo - t, t - hi))
        dmax = np.maximum(np.abs(t - lo), np.abs(t - hi))
        zero = np.flatnonzero(dmin >= r2)
        mid = np.flatnonzero((dmax > r1) & (dmin < r2))
        if mid.size:
            d = np.abs(t[mid, None] - tg[None, :])
            c = np.clip((r2 - d) / (r2 - r1), 0.0, 1.0)
            weights = np.sin(0.5 * np.pi * c) ** 2
        else:
            weights = None
        return zero, mid, weights

    @staticmethod
    def _apply_taper(mat, taper):
        zero, mid, weights = taper
        if zero.size:
            mat[zero] = 0.0
        if mid.size:
            mat[mid] *= weights

    def _shell_cond(self, matrix):
        """Shell-condensed norms of an AO-ordered matrix, in the sorted shell order."""
        loc = self.mol.ao_loc_nr().astype(np.int32)
        out = np.zeros((self.mol.nbas, self.mol.nbas))
        self.windows[0].data._make_shl_mat(np.ascontiguousarray(matrix), out, loc, loc)
        p = self.shell_perm
        return np.ascontiguousarray(out[np.ix_(p, p)])

    def build(self, dm, screen_dm=None):
        """Exchange matrix K for one symmetric density (AO order of ``mol``)."""
        self.setup()
        t0 = time.perf_counter()
        dm = np.asarray(dm, dtype=np.float64)
        p = self.ao_perm
        b = self.sn.bounds if self.proj is not None else None
        # PD in the sorted order; D is read block-row by block-row, never copied whole.
        pd = np.empty((self.nao, self.nao))
        if self.proj is not None:
            if self.identity:
                rows = lambda l: dm[b[l]:b[l + 1]]
            else:
                rows = lambda l: dm[p[b[l]:b[l + 1]]][:, p]
            self._apply_proj(pd, rows)
        elif self.identity:
            pd[:] = dm
        else:
            pd[:] = dm[np.ix_(p, p)]
        full_ij = None if screen_dm is None else self._shell_cond(screen_dm)
        t1 = time.perf_counter()
        vk = np.zeros((self.nao, self.nao))
        t_ao = t_fg = t_int = t_vk = 0.0
        for w in self.windows:
            pd_w = np.ascontiguousarray(pd[w.a0:w.a1, w.a0:w.a1])
            full_w = None if full_ij is None else np.ascontiguousarray(
                full_ij[w.s0:w.s1, w.s0:w.s1])
            ao_loc_w = w.data._ao_loc
            vk_w = np.zeros((w.nao, w.nao))
            for i0, i1 in self._iter_chunks(w):
                ta = time.perf_counter()
                ao, k0, k1 = self._ao(w, i0, i1)
                if k1 <= k0:
                    continue
                act = ao[:, k0:k1]
                wt = w.grids.weights[i0:i1]
                tb = time.perf_counter()
                # fg[j, g] = sum_k (PD)[k, j] X_k(g), k over the AOs non-zero on the chunk
                fg = lib.dot(pd_w[k0:k1].T, act.T)[None]
                taper = self._taper(w, i0, i1)
                if taper is not None:
                    self._apply_taper(fg[0], taper)
                if full_w is not None:
                    fni = w.data.reduce_ao_to_shl_mat(ao, ao_loc_w, wt)
                    fni = np.ascontiguousarray(lib.dot(fni, full_w))
                    fsgx = w.data.reduce_mask_ni2sgx(fni)
                else:
                    fsgx = None
                tc = time.perf_counter()
                gv = w.k_part(w.mol, w.grids.coords[i0:i1], fg, wt,
                              i0 // SGX_BLKSIZE, fsgx)
                td = time.perf_counter()
                if taper is not None:
                    self._apply_taper(gv[0], taper)
                lib.dot((act * wt[:, None]).T, gv[0].T, c=vk_w[k0:k1], beta=1.0)
                te = time.perf_counter()
                t_ao += tb - ta; t_fg += tc - tb; t_int += td - tc; t_vk += te - td
                gv = fg = None
            vk[w.a0:w.a1, w.a0:w.a1] += vk_w
        t2 = time.perf_counter()
        work = pd          # PD is no longer needed: reuse its memory
        if self.proj is not None:
            self._apply_proj_t_inplace(vk, work)
        # symmetrise and return in the AO order of mol (into the scratch buffer)
        lib.transpose_sum(vk, inplace=True)
        vk *= 0.5
        if self.identity:
            del work, pd
            t3 = time.perf_counter()
            self.stats.update({"proj_dm_s": t1 - t0, "eval_gto_s": t_ao, "fg_s": t_fg,
                               "integrals_s": t_int, "vk_s": t_vk, "finish_s": t3 - t2,
                               "build_s": t3 - t0})
            return vk
        work[np.ix_(p, p)] = vk
        t3 = time.perf_counter()
        self.stats.update({"proj_dm_s": t1 - t0, "eval_gto_s": t_ao, "fg_s": t_fg,
                           "integrals_s": t_int, "vk_s": t_vk, "finish_s": t3 - t2,
                           "build_s": t3 - t0})
        return work
