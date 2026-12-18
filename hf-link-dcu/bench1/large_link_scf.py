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
    def __init__(self, mol, link_tau=1e-10, k_threads=48, link_options=None, **kw):
        kw.setdefault("grids", ((0, 0),))          # one stage; LinK has no grid
        super().__init__(mol, k_threads=k_threads, **kw)
        t = time.perf_counter()
        self.link = LinKExchange(mol, tau=link_tau, nthreads=k_threads, **(link_options or {}))
        self.note("SETUP LinK", seconds=round(time.perf_counter() - t, 1), **self.link.setup_stats)

    def _jk(self, dm_j, dm_k, grid, screen_dm=None):
        def coulomb():
            lib.num_threads(self.hf.j_threads)
            t = time.perf_counter()
            return self.hf.build_ri_j(dm_j, self.auxbasis), time.perf_counter() - t

        def exchange():
            t = time.perf_counter()
            k = self.link.build(dm_k)
            self.hf.last_k_stats = dict(self.link.last_stats, engine="link", tau=self.link.tau)
            return k, time.perf_counter() - t

        with ThreadPoolExecutor(max_workers=2) as pool:
            fj, fk = pool.submit(coulomb), pool.submit(exchange)
            (j, tj), (k, tk) = fj.result(), fk.result()
        return j, k, tj, tk
