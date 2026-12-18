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
import weakref

import scipy.linalg

import hf_cfmm_torch as h
import large_scf
from banded_metric import BandedMetric
from link_k import LinKExchange
from iterlog import IterRecorder, other_seconds

# Written once at the start of every log: what each per-iteration field means.
LOG_DEFINITIONS = {
    "delta_e": "|E_n - E_(n-1)| (Ha)",
    "delta_dm": "Frobenius norm of D_n - D_(n-1) (AO basis)",
    "diis_err": "Frobenius norm of the DIIS error F D S - S D F (AO basis) of the Fock pushed this iteration NaN in the first iteration: no DIIS error vector exists yet.",
    "grad": "rms orbital gradient sqrt(4 |F C - S C (C^T F C)|^2_{S^-1} / (nocc nvir)) = rms of 2 C_vir^T F C_occ",
    "phases": "per phase: own time s, calls, peak host RSS and (GPU runs) device-wide GPU memory while it ran",
    "phases.jk": "J and K together (CPU: run concurrently, so jk < j_s + k_s; GPU: sequential + transfers)",
    "phases.eigh": "occupied orbitals of F C = S C e (CPU banded-Cholesky solver or GPU eigh)",
    "phases.diis_err": "building the DIIS error matrix from the occupied orbitals (diis_factored: the blocks R = F C - S C (C^T F C) and S C, reused from the gradient of the same F and C; error norm and DIIS inner products from nocc x nocc products, see FactoredError)",
    "phases.diis_push/diis_extrap": "storing it / extrapolating the Fock matrix (sparse history)",
    "phases.fock_energy": "energy terms and F = H + J - K/2", "phases.grad": "orbital gradient",
    "other_s": "iter_s minus the phases: density 2 C C^T, Delta D, norms",
    "eig": "occupied eigensolver of this iteration (eig='chefsi' only, see chefsi.py): mode dense_init / chefsi / chefsi->dense (fallback), m = nocc + buffer, target = eta * previous grad (hard: else dense), target_soft = min(target, cap) with cap = K screening threshold of the next build (pursued while a pass reduces the residual 2x; soft_stalled = stopped at the noise floor), res0 / res / res_hist = rms residual 2||F'Y_occ - Y_occ theta||/sqrt(nocc nvir) before / after / per filter pass (same measure as grad, for the Fock passed to the solver), degrees per pass, a / b / a0 = damped interval and lowest Ritz value, products = dense F X products (Lanczos counts one per vector), *_s = time split (apply = F' X products incl. banded solves, orth = CholQR2, rr = Rayleigh-Ritz small products, dense = dense eigensolver)",
    "builds": "every J/K build of the iteration: kind (full / incremental), tau, J and K times, LinK statistics",
}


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


class FactoredError:
    """DIIS error F D S - S D F of D = 2 C C^T stored as two N x nocc blocks.

    With A = F C, B = S C and Theta = C^T F C (symmetric for any C),
        F D S - S D F = 2 (A B^T - B A^T) = 2 (R B^T - B R^T),   R = A - B Theta,
    because B Theta B^T - B Theta^T B^T = 0.  R is the residual the orbital gradient is built from
    (small near convergence), so inner products have no cancellation:
        <E_i, E_j> = 8 [ sum((R_i^T R_j) o (B_i^T B_j)) - sum((R_i^T B_j) o (B_i^T R_j)) ]
    (nocc x nocc products, accumulated in float64 from float32 storage).  Storage 2 N nocc float32,
    independent of how local D is (the sparse N x N form fills up when the orbitals come from an
    inexact subspace solver: ~75-80% of entries > 1e-12 instead of ~50-65%, C86/C129)."""

    def __init__(self, r, b):
        self.r = np.ascontiguousarray(r, dtype=np.float32)
        self.b = np.ascontiguousarray(b, dtype=np.float32)
        self._self = None

    def inner(self, o):
        if o is self and self._self is not None:
            return self._self
        r1, b1 = self.r.astype(np.float64), self.b.astype(np.float64)
        if o is self:
            r2, b2 = r1, b1
        else:
            r2, b2 = o.r.astype(np.float64), o.b.astype(np.float64)
        rr, bb = np.dot(r1.T, r2), np.dot(b1.T, b2)
        t1 = float(np.einsum("ij,ij->", rr, bb)); rr = bb = None
        rb, br = np.dot(r1.T, b2), np.dot(b1.T, r2)
        t2 = float(np.einsum("ij,ij->", rb, br))
        v = 8.0 * (t1 - t2)
        if o is self:
            self._self = v
        return v

    def norm(self):
        return float(np.sqrt(max(self.inner(self), 0.0)))

    @property
    def nbytes(self):
        return int(self.r.nbytes + self.b.nbytes)


class FactoredDIIS(DeltaSparseDIIS):
    """``DeltaSparseDIIS`` (float64 reference Fock + float32 sparse Fock differences, unchanged)
    whose error vectors are ``FactoredError``s: exact error inner products, 8 N nocc bytes each."""

    def push(self, err, fock):
        if not isinstance(err, FactoredError):
            return super().push(err, fock)
        if self.ref is None:
            self.ref = self._csr(fock)
        d = self._csr32(fock, base=self.ref)
        n = len(self.errors)
        g = np.zeros((n + 1, n + 1))
        g[:n, :n] = self.gram
        g[n, :n] = g[:n, n] = [err.inner(o) for o in self.errors]
        g[n, n] = err.inner(err)
        self.errors.append(err); self.focks.append(d); self.gram = g
        if n + 1 > self.space:
            self.errors.pop(0); self.focks.pop(0); self.gram = self.gram[1:, 1:].copy()

    def nbytes(self):
        tot = sum(e.nbytes if isinstance(e, FactoredError) else
                  e.data.nbytes + e.indices.nbytes + e.indptr.nbytes for e in self.errors)
        mats = self.focks + ([self.ref] if self.ref is not None else [])
        return int(tot + sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in mats))


class LargeLinKRHF(large_scf.LargeRHF):
    """``tau_loose``: optional energy-driven LinK threshold, tau = clip(|dE| *
    tau_factor, link_tau, tau_loose) from the previous iteration's energy
    change (loose while the SCF is far from convergence).  Every accepted
    convergence still rests on a full build at link_tau, because |dE| < tol
    gives tau = link_tau there.  None keeps tau = link_tau throughout."""

    def __init__(self, mol, link_tau=1e-10, k_threads=48, link_options=None,
                 tau_loose=None, tau_factor=1e-6, full_below=1e-5, delta_diis=True,
                 lean_eigh=True, memtrace=False, eig="dense", eig_options=None, diis_errors=None, **kw):
        kw.setdefault("grids", ((0, 0),))          # one stage; LinK has no grid
        super().__init__(mol, k_threads=k_threads, **kw)
        self.diis_factored = (eig == "chefsi") if diis_errors is None else (diis_errors == "factored")
        self._rcache = None
        if delta_diis:
            cls_ = FactoredDIIS if self.diis_factored else DeltaSparseDIIS
            self.diis = cls_(self.diis.space, self.diis.tol)
        self.lean_eigh = bool(lean_eigh)
        self.eig, self.eig_options = eig, dict(eig_options or {})
        self.memtrace = None            # superseded by the per-iteration recorder (always on)
        self._setup_iterlog(gpu=False)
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

    def _setup_iterlog(self, gpu):
        """Per-iteration log of every phase (time, calls, peak memory) and every J/K build."""
        self.iterlog = rec = IterRecorder(gpu=gpu)
        rec.wrap(self.diis, "push", "diis_push"); rec.wrap(self.diis, "extrapolate", "diis_extrap")
        rec.wrap(self, "_diis_error", "diis_err"); rec.wrap(self, "_jk", "jk")
        rec.wrap(self, "_fock_energy", "fock_energy"); rec.wrap(self, "_grad", "grad")
        self._builds = []
        self.note("LOG_DEFINITIONS", **LOG_DEFINITIONS)

    def note(self, msg, **kv):
        if msg.startswith("ITER") and "delta_e" in kv:
            self._last_de = float(kv["delta_e"])
        cheb = getattr(getattr(self, "metric", None), "cheb", None)
        if cheb is not None and msg.startswith("ITER"):
            kv["eig"] = cheb.last
            cheb.set_grad(kv.get("grad"))       # target of the next call = eta * this gradient
            cheb.set_cap(self._tau())           # soft target: screening threshold of the next build
        if hasattr(self, "iterlog") and (msg.startswith("ITER") or msg.startswith("STAGE")):
            phases = self.iterlog.take()
            kv["phases"] = phases
            if "iter_s" in kv:
                kv["other_s"] = other_seconds(kv["iter_s"], phases)
            kv["builds"], self._builds = self._builds, []
        super().note(msg, **kv)

    def _metric_class(self):
        if self.eig == "chefsi":
            from chefsi import SubspaceMetric
            return SubspaceMetric
        return LeanBandedMetric if self.lean_eigh else BandedMetric

    def _metric_factory(self, cls):
        if self.eig != "chefsi":
            return cls
        opts = self.eig_options
        return lambda mol: cls(mol, **opts)

    # ---- factored DIIS errors (diis_factored): R and S C shared by the gradient and the DIIS error
    def _resid(self, fock, c):
        """R = F C - S C (C^T F C) and B = S C, cached for the (fock, c) pair: the kernel computes the
        gradient of (F_n, C_n) at the end of iteration n and the DIIS error of the same pair at the
        start of iteration n + 1.  The cache holds only weak references to F and C."""
        k = self._rcache
        if k is not None and k[0]() is fock and k[1]() is c:
            return k[2], k[3]
        y = np.ascontiguousarray(np.dot(c.T, fock).T)          # F C (F symmetric)
        b = self.metric.sc(c)
        r = y - np.dot(b, np.dot(c.T, y))
        y = None
        self._rcache = (weakref.ref(fock), weakref.ref(c), r, b)
        return r, b

    def _grad(self, fock, c):
        if not self.diis_factored:
            return super()._grad(fock, c)
        r, _ = self._resid(fock, c)
        nocc, nao = c.shape[1], c.shape[0]
        return float(np.sqrt(max(4.0 * self.metric.s_inverse_norm2(r), 0.0) / (nocc * (nao - nocc))))

    def _diis_error(self, fock, c):
        if not self.diis_factored:
            return super()._diis_error(fock, c)
        r, b = self._resid(fock, c)
        self._rcache = None
        return FactoredError(r, b)

    def _patch_norm(self):
        """The base kernel takes the DIIS error norm with large_scf.norm_rows: dispatch it."""
        orig = large_scf.norm_rows
        def norm_rows(a, rows=2048):
            return a.norm() if isinstance(a, FactoredError) else orig(a, rows)
        large_scf.norm_rows = norm_rows
        return orig

    def kernel(self, dm0):
        saved = large_scf.BandedMetric
        cls = self._metric_class()
        large_scf.BandedMetric = self._metric_factory(cls)
        orig = self.iterlog.wrap(cls, "occupied", "eigh")
        norm0 = self._patch_norm()
        try:
            return super().kernel(dm0)
        finally:
            large_scf.norm_rows = norm0
            large_scf.BandedMetric = saved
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

        tau = self._tau()

        def exchange():
            t = time.perf_counter()
            if screen_dm is None:                   # full build (D, not Delta D)
                self._tau_full = tau
            k = self.link.build(dm_k, tau=tau)
            self.hf.last_k_stats = dict(self.link.last_stats, engine="link", tau=tau)
            return k, time.perf_counter() - t

        with ThreadPoolExecutor(max_workers=2) as pool:
            fj, fk = pool.submit(coulomb), pool.submit(exchange)
            (j, tj), (k, tk) = fj.result(), fk.result()
        self._builds.append({"kind": "full" if screen_dm is None else "incremental", "tau": tau,
                             "j_s": round(tj, 2), "k_s": round(tk, 2),
                             "link": dict(self.link.last_stats),
                             "cfmm_j": {k_: v for k_, v in getattr(self.hf, "last_j_stats", {}).items()
                                        if isinstance(v, (int, float, str))}})
        return j, k, tj, tk
