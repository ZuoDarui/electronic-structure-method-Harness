"""Hybrid GPU/CPU closed-shell SCF (the "J, K, eigensolver on the GPU; DIIS and
gradient on the CPU" split recommended from the per-component benchmarks).

Driver: the CPU LinK version unchanged (large_scf.LargeRHF kernel with the
large_link_scf.LargeLinKRHF schedule: tau = clip(|dE| 1e-6, tau_final, 1e-8),
incremental K from Delta D, full K when tau tightens 10x / once |dE| < 1e-5 /
every 5 iterations / before convergence is accepted).

GPU (gpu4pyscf 1.9.2), data moved per call:
  * J  : gpu4pyscf.df.df_jk.get_j (direct RI-J, weigend)    D up, J down
  * K  : gpu4pyscf.scf.jk.get_k, persistent _VHFOpt, tau_final 1e-11
                                                             D or Delta D up, K down
  * F C = S C e : gpu4pyscf.lib.cupy_helper.eigh(F, S) while N <= its cuSOLVER
                  limit (23150); F up, occupied C down.  Above it, the CPU
                  version's occupied-only solver (LeanBandedMetric) is used -
                  gpu4pyscf itself would fall back to a full scipy eigh there.
CPU (the CPU version's own code, 8 bytes per sparse entry history):
  * DIIS (DeltaSparseDIIS), DIIS error 2 (F C)(S C)^T - h.c. and orbital
    gradient from the occupied orbitals (BandedMetric), energy, Fock assembly.
GPU-resident between calls: S (only when the GPU eigensolver is used) and the
J/K screening data; D, J, K, F live in host memory.
"""

from __future__ import annotations

import threading
import time
import types

import numpy as np

import large_scf
from large_link_scf import DeltaSparseDIIS, LargeLinKRHF, LeanBandedMetric
import hf_gpu_link as G                     # gpu4pyscf import (libxc stub if needed)

cp = G.cp
from gpu4pyscf.lib import cusolver as _g_cusolver  # noqa: E402


class GPUEighMetric(LeanBandedMetric):
    """BandedMetric for the CPU-side DIIS error and gradient (S C products,
    S^-1 norms); ``occupied`` solves F C = S C e on the GPU when ``S_gpu`` is
    set, otherwise with the CPU version's occupied-only solver."""

    S_gpu = None
    eigh_seconds = 0.0

    def occupied(self, fock, nocc):
        if type(self).S_gpu is None:
            return super().occupied(fock, nocc)
        f = cp.asarray(fock)
        e, c = G.g_eigh(f, type(self).S_gpu)
        f = None
        e_occ = cp.asnumpy(e[:nocc])
        c_occ = np.ascontiguousarray(cp.asnumpy(c[:, :nocc]))
        e = c = None
        return e_occ, c_occ


class HybridRHF(LargeLinKRHF):
    def __init__(self, mol, link_tau=1e-11, tau_loose=1e-8, tau_factor=1e-6,
                 full_below=1e-5, gpu_eigh=None, opt_tol=1e-13, **kw):
        kw.setdefault("grids", ((0, 0),))
        large_scf.LargeRHF.__init__(self, mol, **kw)
        # the LargeLinKRHF schedule, without its CPU LinK engine
        self.diis = DeltaSparseDIIS(self.diis.space, self.diis.tol)
        self.lean_eigh, self.memtrace = False, None
        self.tau_loose, self.tau_factor = float(tau_loose), float(tau_factor)
        self.full_below = None if full_below is None else float(full_below)
        self._last_de = self._tau_full = None
        self.link = types.SimpleNamespace(tau=float(link_tau))
        # GPU memory sampler (device-wide used memory, exact on a dedicated GPU)
        self.gpu_peak, self._sampling = 0, True
        dev = cp.cuda.Device().id

        def sample():
            with cp.cuda.Device(dev):
                while self._sampling:
                    f, t = cp.cuda.runtime.memGetInfo()
                    self.gpu_peak = max(self.gpu_peak, t - f)
                    time.sleep(0.1)
        threading.Thread(target=sample, daemon=True).start()
        t = time.perf_counter()
        self.gdf = G.gdf.DF(mol, auxbasis=self.auxbasis)
        self.vhfopt = G.gjk._VHFOpt(mol, direct_scf_tol=opt_tol).build()
        n = mol.nao
        self.gpu_eigh = (n <= _g_cusolver.MAX_EIGH_DIM) if gpu_eigh is None else bool(gpu_eigh)
        GPUEighMetric.S_gpu = G.g_int1e_ovlp(mol) if self.gpu_eigh else None
        cp.cuda.Device().synchronize()
        self.note("SETUP GPU", seconds=round(time.perf_counter() - t, 1), nao=n,
                  gpu_eigh=self.gpu_eigh, eigh_limit=_g_cusolver.MAX_EIGH_DIM, tau_final=link_tau)

    def note(self, msg, **kv):
        f, t = cp.cuda.runtime.memGetInfo()
        kv.update(gpu_used_gib=round((t - f) / 1024 ** 3, 2), gpu_peak_gib=round(self.gpu_peak / 1024 ** 3, 2))
        super().note(msg, **kv)

    def _jk(self, dm_j, dm_k, grid, screen_dm=None):
        tau = self._tau()
        if screen_dm is None:                       # full build (D, not Delta D)
            self._tau_full = tau
        t0 = time.perf_counter()
        d = cp.asarray(dm_j)
        vj = G.gdf_jk.get_j(self.gdf, d, hermi=1)
        j = cp.asnumpy(vj); vj = None
        tj = time.perf_counter() - t0
        t0 = time.perf_counter()
        dk = d if dm_k is dm_j else cp.asarray(dm_k)
        d = None
        self.vhfopt.direct_scf_tol = tau
        vk = G.gjk.get_k(self.mol, dk, hermi=1, vhfopt=self.vhfopt)
        dk = None
        k = cp.asnumpy(vk); vk = None
        tk = time.perf_counter() - t0
        self.hf.last_k_stats = {"engine": "gpu4pyscf.get_k", "tau": tau}
        return j, k, tj, tk

    def kernel(self, dm0):
        saved = large_scf.BandedMetric
        large_scf.BandedMetric = GPUEighMetric
        try:
            return large_scf.LargeRHF.kernel(self, dm0)
        finally:
            large_scf.BandedMetric = saved
            self._sampling = False
