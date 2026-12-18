"""Lean closed-shell SCF for long chains with LinK exchange.

``LargeLinKRHF`` is ``large_scf.LargeRHF`` (memory-lean driver of the
optimized hf_cfmm_torch run, imported unchanged) with the windowed SGX
exchange replaced by analytic LinK exchange (``link_k.LinKExchange``):

* J: the same CFMM-RI-J (hf_cfmm_torch.Hartree_Fock.build_ri_j);
* K: four-centre integrals, LinK screening by |D| (full builds) or |Delta D|
  (incremental builds) -- no grid, so a single SCF stage;
* the same DIIS, occupied-only eigensolver, incremental-K schedule
  (full rebuild every ``kfull_every`` iterations and before convergence).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse
from pyscf import lib

import threading

import scipy.linalg

import hf_cfmm_torch as h
import large_scf
from banded_metric import BandedMetric
from link_k import LinKExchange


class LeanBandedMetric(BandedMetric):
    """BandedMetric whose eigensolver works on the reduced Fock in place.

    ``reduced_fock`` returns a C-ordered symmetric matrix; LAPACK wants
    Fortran order, so ``scipy.linalg.eigh(fp)`` first copies it (one more
    N x N array, 18.6 GiB at C862, in the phase where the most N x N
    matrices are alive).  ``fp.T`` is the same symmetric matrix in Fortran
    order, so evr overwrites it without a copy (it reads the other triangle,
    equal up to rounding)."""

    def occupied(self, fock, nocc):
        fp = self.reduced_fock(fock)
        e, y = scipy.linalg.eigh(fp.T, subset_by_index=[0, nocc - 1], driver="evr",
                                 overwrite_a=True, check_finite=False)
        del fp
        y = np.ascontiguousarray(y)
        self._upper_solve(y)
        if self.identity:
            return e, y
        c = np.empty_like(y)
        c[self.perm] = y
        return e, c


class MemTrace:
    """Peak RSS per SCF phase, from a sampling thread (no clear_refs, so the
    process peak reported by getrusage stays intact)."""

    def __init__(self, interval=0.2):
        self.phase, self.peaks, self._stop = "other", {}, False
        self._t = threading.Thread(target=self._run, args=(interval,), daemon=True)
        self._t.start()

    def _run(self, interval):
        import time as _t
        while not self._stop:
            r = large_scf.rss_gib()
            if r > self.peaks.get(self.phase, 0.0):
                self.peaks[self.phase] = r
            _t.sleep(interval)

    def wrap(self, obj, name, tag):
        f = getattr(obj, name)
        def g(*a, **k):
            prev, self.phase = self.phase, tag
            try:
                return f(*a, **k)
            finally:
                self.phase = prev
        setattr(obj, name, g)

    def take(self):
        out = {k: round(v, 1) for k, v in self.peaks.items()}
        self.peaks = {}
        return out


class DeltaSparseDIIS(large_scf.SparseDIIS):
    """``large_scf.SparseDIIS`` with a lighter history: one float64 reference
    Fock plus float32 sparse differences F_i - F_ref (F_ref = first stored Fock), float32
    error matrices.

    With sum_i c_i = 1 the extrapolation sum_i c_i F_i equals
    F_ref sum_i c_i + sum_i c_i (F_i - F_ref).  Near convergence the
    differences to the early reference are <~0.1, so float32 storage costs
    <~1e-9 absolute in the extrapolated Fock; the error matrices enter only the DIIS Gram matrix
    (accumulated in float64).  Convergence (energy change, orbital gradient)
    is always measured on the exact float64 Fock, so the converged result
    does not depend on this storage.  8 instead of 12 bytes per stored entry
    (C862 history: ~50 GB at the end of the SCF).  The extrapolated Fock is
    assembled row block by row block, so no N x N sparse temporaries."""

    def __init__(self, space=8, tol=1e-12):
        super().__init__(space, tol)
        self.ref = None

    def _csr32(self, a, base=None, rows=1024):
        parts = []
        for r0 in range(0, a.shape[0], rows):
            b = a[r0:r0 + rows]
            if base is not None:
                b = b - base[r0:r0 + rows].toarray()
            b = np.where(np.abs(b) > self.tol, b, 0.0).astype(np.float32)
            parts.append(scipy.sparse.csr_matrix(b))
        return scipy.sparse.vstack(parts, format="csr")

    @staticmethod
    def _sumsq(x, chunk=1 << 24):
        """sum(x**2) in float64, chunk by chunk (no float64 copy of x: at
        C862 an error matrix holds ~1e9 entries, a copy would be 8 GB)."""
        return float(sum(np.dot(c, c) for c in
                         (x[i:i + chunk].astype(np.float64) for i in range(0, x.size, chunk))))

    def push(self, err, fock):
        e = self._csr32(err)
        if self.ref is None:
            self.ref = self._csr(fock)
        d = self._csr32(fock, base=self.ref)         # all-zero for the first entry
        n = len(self.errors)
        g = np.zeros((n + 1, n + 1))
        g[:n, :n] = self.gram
        g[n, :n] = g[:n, n] = [float(e.multiply(o).sum(dtype=np.float64)) for o in self.errors]
        g[n, n] = self._sumsq(e.data)
        self.errors.append(e); self.focks.append(d); self.gram = g
        e = d = None
        if n + 1 > self.space:
            # The reference stays the first stored Fock (not rebased: a
            # rebase would hold two float64 references plus a float64 copy
            # of a difference at once, ~26 GB at C862).
            self.errors.pop(0); self.focks.pop(0); self.gram = self.gram[1:, 1:].copy()

    def extrapolate(self, rows=1024):
        if len(self.errors) < 2:
            return None
        c = h._diis_coefficients(self.gram)
        if c is None:
            return None
        n = self.ref.shape[0]
        out = np.empty((n, n))
        total = float(np.sum(c))
        for r0 in range(0, n, rows):
            blk = self.ref[r0:r0 + rows].toarray()
            blk *= total
            for ci, d in zip(c, self.focks):
                if d.nnz:
                    blk += float(ci) * d[r0:r0 + rows].toarray()
            out[r0:r0 + rows] = blk
        return out

    def nbytes(self):
        mats = self.errors + self.focks + ([self.ref] if self.ref is not None else [])
        return int(sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in mats))

    def clear(self):
        self.__init__(self.space, self.tol)


class LargeLinKRHF(large_scf.LargeRHF):
    """``tau_loose``: optional energy-driven LinK threshold, tau = clip(|dE| *
    tau_factor, link_tau, tau_loose) from the previous iteration's energy
    change (loose while the SCF is far from convergence).  Every accepted
    convergence still rests on a full build at link_tau, because |dE| < tol
    gives tau = link_tau there.  None keeps tau = link_tau throughout."""

    def __init__(self, mol, link_tau=1e-10, k_threads=48, link_options=None,
                 tau_loose=None, tau_factor=1e-6, full_below=1e-5, delta_diis=True,
                 lean_eigh=True, memtrace=False, **kw):
        kw.setdefault("grids", ((0, 0),))          # one stage; LinK has no grid
        super().__init__(mol, k_threads=k_threads, **kw)
        if delta_diis:
            self.diis = DeltaSparseDIIS(self.diis.space, self.diis.tol)
        self.lean_eigh = bool(lean_eigh)
        self.memtrace = MemTrace() if memtrace else None
        if self.memtrace is not None:
            mt = self.memtrace
            mt.wrap(self.diis, "push", "diis_push"); mt.wrap(self.diis, "extrapolate", "diis_extrap")
            mt.wrap(self, "_diis_error", "diis_err"); mt.wrap(self, "_jk", "jk")
            mt.wrap(self, "_fock_energy", "fock_energy"); mt.wrap(self, "_grad", "grad")
        self.tau_loose = None if tau_loose is None else float(tau_loose)
        self.tau_factor = float(tau_factor)
        self._last_de = None
        self._tau_full = None        # tau of the last full exchange build
        # LinK drops terms below tau in absolute size, so a Delta-D build
        # carries an error as large as a full build's; summed over the
        # incremental builds it shows up as an energy drift of ~1e-7 Ha
        # (C344).  Once |dE| < full_below every build is a full one: its
        # screening is the same from one iteration to the next, so the energy
        # converges cleanly (and no extra confirm build is needed).
        self.full_below = None if full_below is None else float(full_below)
        t = time.perf_counter()
        self.link = LinKExchange(mol, tau=link_tau, nthreads=k_threads, **(link_options or {}))
        self.note("SETUP LinK", seconds=round(time.perf_counter() - t, 1), **self.link.setup_stats)

    # The base kernel reads self.kfull_every every iteration.  When the
    # schedule has tightened tau by 10x or more since the last full build,
    # the accumulated K still carries the loose-threshold error of that
    # build, which incremental builds cannot remove: force a full build.
    @property
    def kfull_every(self):
        if (self.tau_loose is not None and self._tau_full is not None
                and self._tau() < 0.1 * self._tau_full):
            return 0
        if (self.full_below is not None and self._last_de is not None
                and self._last_de < self.full_below):
            return 0
        return self._kfull_every

    @kfull_every.setter
    def kfull_every(self, value):
        self._kfull_every = int(value)

    def note(self, msg, **kv):
        if "delta_e" in kv:
            self._last_de = float(kv["delta_e"])
        if self.memtrace is not None and (msg.startswith("ITER") or msg.startswith("STAGE")):
            kv["phase_peak_gib"] = self.memtrace.take()
        super().note(msg, **kv)

    def kernel(self, dm0):
        saved = large_scf.BandedMetric
        if self.lean_eigh:
            large_scf.BandedMetric = LeanBandedMetric
        if self.memtrace is not None:
            mt = self.memtrace
            orig = LeanBandedMetric.occupied if self.lean_eigh else BandedMetric.occupied
            cls = LeanBandedMetric if self.lean_eigh else BandedMetric
            def occ(metric, fock, nocc, _f=orig):
                prev, mt.phase = mt.phase, "eigh"
                try:
                    return _f(metric, fock, nocc)
                finally:
                    mt.phase = prev
            cls.occupied = occ
        try:
            return super().kernel(dm0)
        finally:
            large_scf.BandedMetric = saved
            if self.memtrace is not None:
                cls.occupied = orig

    def _tau(self):
        tau = self.link.tau
        if self.tau_loose is None:
            return tau
        if self._last_de is None:
            return self.tau_loose
        return float(min(self.tau_loose, max(tau, self._last_de * self.tau_factor)))

    def _jk(self, dm_j, dm_k, grid, screen_dm=None):
        def coulomb():
            lib.num_threads(self.hf.j_threads)
            t = time.perf_counter()
            return self.hf.build_ri_j(dm_j, self.auxbasis), time.perf_counter() - t

        def exchange():
            t = time.perf_counter()
            tau = self._tau()
            if screen_dm is None:                   # full build (D, not Delta D)
                self._tau_full = tau
            k = self.link.build(dm_k, tau=tau)
            self.hf.last_k_stats = dict(self.link.last_stats, engine="link", tau=tau)
            return k, time.perf_counter() - t

        with ThreadPoolExecutor(max_workers=2) as pool:
            fj, fk = pool.submit(coulomb), pool.submit(exchange)
            (j, tj), (k, tk) = fj.result(), fk.result()
        return j, k, tj, tk
