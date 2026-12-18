"""Occupied-subspace eigensolver for the SCF: Chebyshev-filtered subspace iteration (CheFSI).

Every SCF iteration only needs the occupied orbitals C_occ of F C = S C e (D = 2 C_occ C_occ^T).
With the block-tridiagonal Cholesky factor S = L L^T (banded_metric) this is the standard problem
F' y = e y, F' = L^-1 F L^-T, C = L^-T y.  F' is never formed: F' X = L^-1 (F (L^-T X)) costs one dense
N x N times N x m product (m = nocc + buffer) plus two banded solves, O(N^2 m) instead of the O(N^3)
dense eigensolver.

Per SCF iteration, starting from the previous Ritz vectors Y (N x m, orthonormal):
  1. Rayleigh-Ritz of the new F' on Y              (1 product)  -> residual of the occupied block
  2. while rms residual > target:
       Y <- p_d(F') Y   Chebyshev filter of degree d (adaptive, see _pick_degree) damping [a, b] = [theta_m, upper bound of F']
                        (Zhou-Saad scaled three-term recurrence; the first product is reused from
                        the previous Rayleigh-Ritz, so d - 1 products)
       Y <- orth(Y)     Cholesky QR, twice (CholQR2)
       Rayleigh-Ritz    (1 product)
  3. if the target is not met after ``max_passes`` passes: dense eigensolver (fallback).
The first call (no previous subspace) uses the dense eigensolver.

Residual: R = F' Y_occ - Y_occ diag(theta_occ).  Because Y holds Ritz vectors of the whole m-block,
(1 - Y_occ Y_occ^T) F' Y_occ = R, so 2 ||R||_F is the norm of the orbital gradient 2 C_vir^T F C_occ of
the Fock matrix passed in, and rms = 2 ||R||_F / sqrt(nocc nvir) is the driver's ``grad`` measure.
The hard target is ``eta`` times the driver's last orbital gradient (set through ``set_grad``), floored at
``res_floor``; the soft target additionally caps it at the J/K screening threshold of the next build
(``set_cap``), pursued while each pass still reduces the residual by ``stall_ratio``: the eigenvectors only need to be well below the SCF's own error, and convergence is
still accepted by the driver on the exact Fock matrix (|dE| < tol and grad < tol), so the converged
SCF solution does not depend on this solver.

Upper bound of F': ``lanczos_steps`` Lanczos steps on one vector, max Ritz value + |f| (Zhou-Saad
2007 bound estimator), times (1 + ``upper_margin``) of the spectral range; refreshed every
``upper_every`` calls (the top of the Fock spectrum hardly moves during an SCF).
"""

from __future__ import annotations

import time

import numpy as np
import scipy.linalg

from large_link_scf import LeanBandedMetric


def _dot(a, b):
    """numpy's BLAS dgemm.  pyscf.lib.dot is 3.5x slower for (N x N)(N x m) at N = 10004, m = 724
    (16 threads: 0.42 vs 0.12 s, measured 2026-12-04)."""
    return np.dot(a, b)


class ChebyshevSubspace:
    """The algorithm on an abstract symmetric operator (``apply(X) -> A X`` for C-ordered (N, k)).
    Holds the subspace between calls.  ``dense(m) -> (theta, Y)`` is the fallback."""

    def __init__(self, nbuf=None, buf_frac=0.05, degree=None, degree_range=(4, 24), max_passes=8,
                 eta=0.05, res_floor=1e-12, cap_factor=1.0, stall_ratio=0.5,
                 lanczos_steps=12, upper_every=4, upper_margin=0.02, seed=7):
        self.nbuf, self.buf_frac = nbuf, float(buf_frac)
        self.degree = None if degree is None else int(degree)
        self.degree_range = tuple(int(d) for d in degree_range)
        self.max_passes = int(max_passes)
        self.eta, self.res_floor = float(eta), float(res_floor)
        self.cap_factor, self.stall_ratio = float(cap_factor), float(stall_ratio)
        self.cap = None
        self.lanczos_steps, self.upper_every = int(lanczos_steps), int(upper_every)
        self.upper_margin = float(upper_margin)
        self.rng = np.random.default_rng(seed)
        self.Y = self.theta = self.upper = None
        self.grad = None
        self.calls = 0
        self.last = {}

    def block_size(self, nocc, n):
        nbuf = self.nbuf if self.nbuf is not None else max(16, int(np.ceil(self.buf_frac * nocc)))
        return int(min(n, nocc + nbuf))

    def set_grad(self, g):
        self.grad = None if g is None or not np.isfinite(g) else float(g)

    def set_cap(self, c):
        """Soft target: the screening threshold of the J/K build that uses the next density.  Density
        errors from an inexact subspace are spread over the whole molecule, so above the threshold
        they defeat the integral screening (C258: incremental K builds 1.8x, full builds 1.14x)."""
        self.cap = None if c is None or not np.isfinite(c) else float(c)

    def reset(self):
        self.Y = self.theta = None

    # ------------------------------------------------------------------ pieces
    def _timed(self, key, f, *a):
        t = time.perf_counter()
        out = f(*a)
        self._t[key] = self._t.get(key, 0.0) + time.perf_counter() - t
        return out

    def _A(self, x):
        self._napply += x.shape[1] if x.ndim == 2 else 1
        self._nprod += 1
        return self._timed("apply_s", self.apply, x)

    def _upper_bound(self, n, a0):
        """Lanczos bound estimator (single vector, k steps)."""
        k = min(self.lanczos_steps, n)
        v = self.rng.standard_normal((n, 1))
        v /= np.linalg.norm(v)
        t = np.zeros((k, k))
        f = self._A(v)
        alpha = float(v[:, 0] @ f[:, 0])
        f -= alpha * v
        t[0, 0] = alpha
        for j in range(1, k):
            beta = float(np.linalg.norm(f))
            if beta < 1e-14:
                t = t[:j, :j]
                break
            v0, v = v, f / beta
            f = self._A(v)
            f -= beta * v0
            alpha = float(v[:, 0] @ f[:, 0])
            f -= alpha * v
            t[j, j] = alpha
            t[j, j - 1] = t[j - 1, j] = beta
        top = float(np.linalg.eigvalsh(t)[-1]) + float(np.linalg.norm(f))
        return top + self.upper_margin * (top - a0)

    def _orth(self, y):
        """CholQR2 in place of y (N, m); eigen-decomposition fallback if the Gram matrix is not
        numerically positive definite."""
        for _ in range(2):
            g = _dot(y.T, y)
            g = 0.5 * (g + g.T)
            try:
                r = scipy.linalg.cholesky(g, lower=False, check_finite=False)
                rinv = scipy.linalg.solve_triangular(r, np.eye(len(g)), lower=False, check_finite=False)
            except np.linalg.LinAlgError:
                w, v = np.linalg.eigh(g)
                w = np.maximum(w, w[-1] * 1e-15)
                rinv = v / np.sqrt(w)
                self._orth_fallback += 1
            y[:] = _dot(y, rinv)
        return y

    def _rayleigh_ritz(self, y, nocc, n):
        ay = self._A(y)
        h = self._timed("rr_s", lambda: _dot(y.T, ay))
        h = 0.5 * (h + h.T)
        theta, q = np.linalg.eigh(h)
        def rot():
            return _dot(y, q), _dot(ay, q)
        y, ay = self._timed("rr_s", rot)
        r = ay[:, :nocc] - y[:, :nocc] * theta[:nocc]
        res = 2.0 * float(np.linalg.norm(r)) / np.sqrt(nocc * max(n - nocc, 1))
        return theta, y, ay, res

    def _filter(self, x, ax, degree, a, b, a0):
        """Scaled Chebyshev filter p_d(A) x, damping [a, b] and normalised to 1 at a0 (Zhou & Saad,
        Algorithm 4.1 of J. Comput. Phys. 219 (2006) 172).  ``ax`` = A x (consumed)."""
        e, c = 0.5 * (b - a), 0.5 * (b + a)
        sigma = e / (a0 - c)
        tau = 2.0 / sigma
        y = ax
        y -= c * x
        y *= sigma / e
        for _ in range(2, degree + 1):
            sigma_new = 1.0 / (tau - sigma)
            yn = self._A(y)
            yn -= c * y
            yn *= 2.0 * sigma_new / e
            yn -= (sigma * sigma_new) * x
            x, y = y, yn
            sigma = sigma_new
        return y

    def _pick_degree(self, res, target, a, b, homo):
        """Adaptive degree: smallest d with cosh(d acosh(t)) >= 2 res/target, t = position of the
        HOMO Ritz value outside the damped interval [a, b] (a = theta_m is an upper estimate of the
        unwanted edge, so the real reduction is usually smaller; the factor 2 is the margin)."""
        if self.degree is not None:
            return self.degree
        lo, hi = self.degree_range
        t = (b + a - 2.0 * homo) / (b - a)
        need = max(2.0 * res / target, 2.0)
        if t <= 1.0:
            return hi
        return int(np.clip(np.ceil(np.arccosh(need) / np.arccosh(t)), lo, hi))

    # ------------------------------------------------------------------ driver
    def solve(self, apply, dense, n, nocc):
        """Lowest nocc Ritz pairs (theta_occ, Y_occ) of A; Y_occ is a view into the kept subspace."""
        self.apply = apply
        self._t, self._napply, self._nprod, self._orth_fallback = {}, 0, 0, 0
        t0 = time.perf_counter()
        m = self.block_size(nocc, n)
        # hard target (must be met, else dense): eta * previous gradient; soft target (tried while
        # the residual keeps falling by stall_ratio per pass): also <= cap_factor * cap
        target = max(self.res_floor, self.eta * self.grad) if self.grad is not None else None
        soft = target
        if target is not None and self.cap is not None:
            soft = max(self.res_floor, min(target, self.cap_factor * self.cap))
        st = {"m": m, "nocc": nocc, "target": target, "target_soft": soft, "cap": self.cap,
              "grad_prev": self.grad}
        self.calls += 1
        if self.Y is None or self.Y.shape != (n, m) or target is None:
            st["mode"] = "dense_init" if self.Y is None else "dense_reset"
            self.theta, self.Y = self._timed("dense_s", dense, m)
            self.Y = np.ascontiguousarray(self.Y)
        else:
            st["mode"] = "chefsi"
            theta, y, ay, res = self._rayleigh_ritz(self.Y, nocc, n)
            st["res0"] = res
            hist, degrees = [], []
            if self.upper is None or (self.calls % self.upper_every == 0):
                self.upper = self._upper_bound(n, float(theta[0]))
                st["upper_refreshed"] = True
            passes = 0
            while res > soft and passes < self.max_passes:
                a, b, a0 = float(theta[-1]), self.upper, float(theta[0])
                if not (a0 < a < b):
                    st["bad_interval"] = [a0, a, b]
                    break
                d = self._pick_degree(res, soft, a, b, float(theta[nocc - 1]))
                degrees.append(d)
                y = self._filter(y, ay, d, a, b, a0)
                ay = None
                self._timed("orth_s", self._orth, y)
                res_prev = res
                theta, y, ay, res = self._rayleigh_ritz(y, nocc, n)
                passes += 1
                hist.append(res)
                if res <= target and res > self.stall_ratio * res_prev:
                    st["soft_stalled"] = True       # at the noise floor: stop, the hard target is met
                    break
            st.update(passes=passes, res=res, res_hist=hist, degrees=degrees, a=float(theta[-1]), b=self.upper,
                      a0=float(theta[0]), homo=float(theta[nocc - 1]),
                      lumo_ritz=float(theta[nocc]) if m > nocc else None)
            ay = None
            if res > target:
                st["mode"] = "chefsi->dense"
                self.theta, self.Y = self._timed("dense_s", dense, m)
                self.Y = np.ascontiguousarray(self.Y)
            else:
                self.theta, self.Y = theta, y
        st.update(products=self._nprod, vector_applies=self._napply, orth_fallback=self._orth_fallback,
                  seconds=round(time.perf_counter() - t0, 3),
                  **{k: round(v, 3) for k, v in self._t.items()})
        self.last = st
        self.apply = None
        return self.theta[:nocc], self.Y[:, :nocc]


class SubspaceMetric(LeanBandedMetric):
    """``LeanBandedMetric`` whose ``occupied`` uses ``ChebyshevSubspace`` (CPU, BLAS-3).
    ``dense_occupied`` (lowest m pairs in the sorted Y = L^T C space) is the fallback; subclasses may
    replace it (e.g. the GPU eigensolver of the hybrid driver)."""

    def __init__(self, mol, block_ao=1024, **options):
        super().__init__(mol, block_ao=block_ao)
        self.cheb = ChebyshevSubspace(**options)
        self._fock = None
        # Inverses of the diagonal Cholesky blocks: the block substitutions below are then plain
        # dgemm calls (scipy solve_triangular on C-ordered (b, m) slices copies and runs dtrsm,
        # each solve costing as much as the F X product).  All of the subspace solver's L^-1 /
        # L^-T applications use these (one consistent factor).
        lkk, _ = self.S.chol
        self._linv = [scipy.linalg.solve_triangular(l, np.eye(len(l)), lower=True, check_finite=False)
                      for l in lkk]

    def _lower_gemm(self, r):
        """r <- L^-1 r (sorted order, (N, m)), block forward substitution by dgemm."""
        _, lsub = self.S.chol
        b = self.bounds
        for k in range(self.S.nblk):
            rk = r[b[k]:b[k + 1]]
            if k > 0:
                rk -= _dot(lsub[k - 1], r[b[k - 1]:b[k]])
            rk[:] = _dot(self._linv[k], rk)
        return r

    def _upper_gemm(self, r):
        """r <- L^-T r, block backward substitution by dgemm."""
        _, lsub = self.S.chol
        b = self.bounds
        for k in range(self.S.nblk - 1, -1, -1):
            rk = r[b[k]:b[k + 1]]
            if k < self.S.nblk - 1:
                rk -= _dot(lsub[k].T, r[b[k + 1]:b[k + 2]])
            rk[:] = _dot(self._linv[k].T, rk)
        return r

    # F' X = L^-1 P F P^T L^-T X, X in the sorted order.  F is symmetric, so F Z = (Z^T F)^T
    # (the faster dgemm shape here: 1.47 vs 1.23 TFLOP/s at C172, 16 threads).
    def _apply(self, x):
        z = np.array(x, order="C", copy=True)
        self._upper_gemm(z)
        if self.identity:
            w = np.ascontiguousarray(_dot(z.T, self._fock).T)
        else:
            za = np.empty_like(z)
            za[self.perm] = z
            z = None
            w = np.ascontiguousarray(_dot(za.T, self._fock).T[self.perm])
        return self._lower_gemm(w)

    def dense_occupied(self, fock, m):
        fp = self.reduced_fock(fock)
        e, y = scipy.linalg.eigh(fp.T, subset_by_index=[0, m - 1], driver="evr",
                                 overwrite_a=True, check_finite=False)
        del fp
        return e, np.ascontiguousarray(y)

    def y_from_c(self, c):
        """Y = L^T C_s = L^-1 S C_s (sorted order), for a dense solver that returns C."""
        cs = np.ascontiguousarray(c if self.identity else c[self.perm])
        return self._lower_gemm(self.s_times(cs))

    def occupied(self, fock, nocc):
        self._fock = fock
        try:
            e, y = self.cheb.solve(self._apply, lambda m: self.dense_occupied(fock, m), self.nao, nocc)
        finally:
            self._fock = None
        c = np.array(y, order="C", copy=True)
        self._upper_gemm(c)
        if self.identity:
            return np.array(e), c
        out = np.empty_like(c)
        out[self.perm] = c
        return np.array(e), out
