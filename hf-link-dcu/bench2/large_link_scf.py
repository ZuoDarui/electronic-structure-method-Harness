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

from pyscf import lib

import large_scf
from link_k import LinKExchange


class LargeLinKRHF(large_scf.LargeRHF):
    """``tau_loose``: optional energy-driven LinK threshold, tau = clip(|dE| *
    tau_factor, link_tau, tau_loose) from the previous iteration's energy
    change (loose while the SCF is far from convergence).  Every accepted
    convergence still rests on a full build at link_tau, because |dE| < tol
    gives tau = link_tau there.  None keeps tau = link_tau throughout."""

    def __init__(self, mol, link_tau=1e-10, k_threads=48, link_options=None,
                 tau_loose=None, tau_factor=1e-6, **kw):
        kw.setdefault("grids", ((0, 0),))          # one stage; LinK has no grid
        super().__init__(mol, k_threads=k_threads, **kw)
        self.tau_loose = None if tau_loose is None else float(tau_loose)
        self.tau_factor = float(tau_factor)
        self._last_de = None
        t = time.perf_counter()
        self.link = LinKExchange(mol, tau=link_tau, nthreads=k_threads, **(link_options or {}))
        self.note("SETUP LinK", seconds=round(time.perf_counter() - t, 1), **self.link.setup_stats)

    def note(self, msg, **kv):
        if "delta_e" in kv:
            self._last_de = float(kv["delta_e"])
        super().note(msg, **kv)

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
            k = self.link.build(dm_k, tau=tau)
            self.hf.last_k_stats = dict(self.link.last_stats, engine="link", tau=tau)
            return k, time.perf_counter() - t

        with ThreadPoolExecutor(max_workers=2) as pool:
            fj, fk = pool.submit(coulomb), pool.submit(exchange)
            (j, tj), (k, tk) = fj.result(), fk.result()
        return j, k, tj, tk
