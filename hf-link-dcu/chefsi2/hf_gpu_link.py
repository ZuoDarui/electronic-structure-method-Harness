"""GPU-main closed-shell SCF with the algorithm of the fastest CPU version.

The CPU version (``large_link_scf.LargeLinKRHF``: CFMM-RI-J + LinK exchange,
dynamic LinK threshold, incremental exchange, full builds near convergence,
DIIS, occupied orbitals of F C = S C e) is left untouched.  Here every step is
a gpu4pyscf (1.9.2) function on one GPU; whatever gpu4pyscf does not provide
would be taken from PySCF on the CPU (nothing in this driver needs that:
gpu4pyscf's eigh itself falls back to scipy beyond cuSOLVER's size limit).

  * H, S          : gpu4pyscf.scf.hf.get_hcore, gpu4pyscf.pbc.gto.int1e.int1e_ovlp
  * initial guess : gpu4pyscf.scf.hf.init_guess_by_atom (SAD, as the CPU run)
  * J             : gpu4pyscf.df.df_jk.get_j - direct RI-J (weigend), no stored
                    three-index tensor (replaces CFMM-RI-J)
  * K             : gpu4pyscf.scf.jk.get_k with a persistent _VHFOpt; its cutoff
                    log Q_ij + log Q_kl + log|D| < log(direct_scf_tol) is the LinK
                    tau (replaces link_k.c)
  * orbitals      : gpu4pyscf.lib.cupy_helper.eigh(F, S)
  * DIIS          : gpu4pyscf.scf.diis.CDIIS (history moved to host memory by
                    gpu4pyscf itself when the GPU is short)
  * density       : gpu4pyscf.scf.hf.make_rdm1; gradient: gpu4pyscf.scf.hf.get_grad

The driver logic is the CPU driver's: tau = clip(|dE| 1e-6, 1e-10, 1e-8), K from
Delta D, a full K when tau tightens 10x, once |dE| < 1e-5, every 5 iterations
and before convergence is accepted; converged when |dE| < 1e-8 and the rms
orbital gradient (= the CPU driver's definition) < 1e-8.
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import threading
import time
import types

import numpy as np


def _import_gpu4pyscf():
    """gpu4pyscf imports libxc for DFT at package import; HF does not use it.
    When the libxc wheel is missing, register an empty module instead."""
    try:
        import gpu4pyscf.dft.libxc  # noqa: F401
    except OSError:
        for key in [k for k in sys.modules if k.startswith("gpu4pyscf")]:
            del sys.modules[key]
        sys.modules["gpu4pyscf.dft.libxc"] = types.ModuleType("gpu4pyscf.dft.libxc")
    import gpu4pyscf
    return gpu4pyscf


gpu4pyscf = _import_gpu4pyscf()
import cupy as cp  # noqa: E402
from iterlog import IterRecorder, other_seconds  # noqa: E402
from gpu4pyscf.df import df as gdf  # noqa: E402
from gpu4pyscf.df import df_jk as gdf_jk  # noqa: E402
from gpu4pyscf.lib.cupy_helper import eigh as g_eigh  # noqa: E402
from gpu4pyscf.pbc.gto.int1e import int1e_ovlp as g_int1e_ovlp  # noqa: E402
from gpu4pyscf.scf import diis as gdiis  # noqa: E402
from gpu4pyscf.scf import hf as ghf  # noqa: E402
from gpu4pyscf.scf import jk as gjk  # noqa: E402


def rss_gib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024 ** 2
    return float("nan")


def peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


class GPULinKRHF:
    def __init__(self, mol, auxbasis="weigend", link_tau=1e-10, tau_loose=1e-8,
                 tau_factor=1e-6, full_below=1e-5, kfull_every=5, tol=1e-8,
                 max_iteration=60, diis_space=6, opt_tol=1e-13, log=print):
        self.mol, self.auxbasis = mol, auxbasis
        self.tau, self.tau_loose, self.tau_factor = float(link_tau), tau_loose, float(tau_factor)
        self.full_below, self.kfull_every = full_below, int(kfull_every)
        self.tol, self.max_iteration = float(tol), int(max_iteration)
        self.diis_space, self.opt_tol = int(diis_space), float(opt_tol)
        self.log = log
        self._last_de = None
        self._tau_full = None
        self.gpu_peak = 0
        self.pool = cp.get_default_memory_pool()
        # device-wide used memory sampled every 0.1 s (phase boundaries alone miss
        # the transient peak inside the J / K kernels)
        self._sampling = True
        dev = cp.cuda.Device().id
        def sample():
            with cp.cuda.Device(dev):
                while self._sampling:
                    f, t = cp.cuda.runtime.memGetInfo()
                    if t - f > self.gpu_peak:
                        self.gpu_peak = t - f
                    time.sleep(0.1)
        threading.Thread(target=sample, daemon=True).start()

    # ------------------------------------------------------------- helpers
    def _sync(self):
        cp.cuda.Device().synchronize()
        free, total = cp.cuda.runtime.memGetInfo()
        # device-wide used memory (gpu4pyscf does not allocate through cupy's
        # default pool only); exact on a dedicated GPU
        self.gpu_peak = max(self.gpu_peak, total - free)

    def note(self, msg, **kv):
        self._sync()
        if hasattr(self, "iterlog") and (msg.startswith("ITER") or msg.startswith("STAGE")):
            phases = self.iterlog.take()
            kv["phases"] = phases
            if "iter_s" in kv:
                kv["other_s"] = other_seconds(kv["iter_s"], phases)
            kv["builds"], self._builds = self._builds, []
        if msg.startswith("ITER") and "delta_e" in kv:
            self._last_de = float(kv["delta_e"])
        kv.update(rss_gib=round(rss_gib(), 2), peak_gib=round(peak_gib(), 2),
                  gpu_used_gib=round((lambda f, t: (t - f) / 1024 ** 3)(*cp.cuda.runtime.memGetInfo()), 2),
                  gpu_peak_gib=round(self.gpu_peak / 1024 ** 3, 2))
        self.log(f"{msg} " + json.dumps(kv, default=float))

    def _tau_now(self):
        if self.tau_loose is None:
            return self.tau
        if self._last_de is None:
            return float(self.tau_loose)
        return float(min(self.tau_loose, max(self.tau, self._last_de * self.tau_factor)))

    def _need_full(self, since_full):
        if since_full >= self.kfull_every:
            return True
        if self.tau_loose is not None and self._tau_full is not None \
                and self._tau_now() < 0.1 * self._tau_full:
            return True
        if self.full_below is not None and self._last_de is not None \
                and self._last_de < self.full_below:
            return True
        return False

    # ----------------------------------------------------------- operators
    def setup(self):
        mol = self.mol
        t0 = time.perf_counter()
        self.H = ghf.get_hcore(mol)
        self.S = g_int1e_ovlp(mol)
        self.enuc = mol.energy_nuc()
        self.nocc = mol.nelectron // 2
        self.mo_occ = cp.zeros(mol.nao)
        self.mo_occ[:self.nocc] = 2.0
        self.df = gdf.DF(mol, auxbasis=self.auxbasis)
        self.vhfopt = gjk._VHFOpt(mol, direct_scf_tol=self.opt_tol).build()
        self.diis = gdiis.CDIIS()
        self.diis.space = self.diis_space
        self.iterlog = rec = IterRecorder(gpu=True)
        self._builds = []
        rec.wrap(self.diis, "update", "diis"); rec.wrap(self, "solve", "eigh")
        rec.wrap(self, "density", "density"); rec.wrap(self, "build_j", "j")
        rec.wrap(self, "build_k", "k"); rec.wrap(self, "fock_energy", "fock_energy")
        rec.wrap(self, "grad", "grad")
        self.log("LOG_DEFINITIONS " + json.dumps({
            "delta_e": "|E_n - E_(n-1)| (Ha)", "delta_dm": "Frobenius norm of D_n - D_(n-1) (AO basis)",
            "diis_err": "norm of gpu4pyscf CDIIS error vector (packed lower triangle of S D F - F D S in the "
                        "orthonormal basis of the first Fock eigenvectors), from its Gram matrix NaN in the first iteration: no DIIS error vector exists yet.",
            "grad": "rms of 2 C_vir^T F C_occ (gpu4pyscf get_grad)",
            "phases": "per phase: own time s, calls, peak host RSS, peak device-wide GPU memory",
            "phases.diis": "gpu4pyscf CDIIS.update (error vector, history, extrapolation)",
            "phases.eigh": "gpu4pyscf eigh(F, S)", "phases.density": "make_rdm1 and Delta D",
            "phases.j / phases.k": "gpu4pyscf df_jk.get_j / jk.get_k",
            "phases.fock_energy": "energy terms and F = H + J - K/2", "phases.grad": "orbital gradient",
            "other_s": "iter_s minus the phases (norms, bookkeeping)",
            "builds": "every J/K build of the iteration: kind, tau",
            "not available": "gpu4pyscf get_k exposes no quartet/screening statistics"}))
        self._sync()
        self.note("SETUP", seconds=round(time.perf_counter() - t0, 1), nao=mol.nao)

    def build_j(self, dm):
        self._sync(); t = time.perf_counter()
        vj = gdf_jk.get_j(self.df, dm, hermi=1)
        self._sync()
        return vj, time.perf_counter() - t

    def build_k(self, dm, tau, kind="full"):
        self._sync(); t = time.perf_counter()
        self.vhfopt.direct_scf_tol = float(tau)
        vk = gjk.get_k(self.mol, dm, hermi=1, vhfopt=self.vhfopt)
        self._sync()
        dt = time.perf_counter() - t
        self._builds.append({"kind": kind, "tau": float(tau), "k_s": round(dt, 3)})
        return vk, dt

    def solve(self, fock):
        self._sync(); t = time.perf_counter()
        mo_e, mo_c = g_eigh(fock, self.S)
        self._sync()
        return mo_e, mo_c, time.perf_counter() - t

    def density(self, mo_c, dm_old):
        dm_new = cp.asarray(ghf.make_rdm1(mo_c, self.mo_occ))
        ddm = dm_new - dm_old
        return dm_new, ddm, float(cp.linalg.norm(ddm))

    def diis_error(self):
        """Norm of the error vector CDIIS pushed last (diagonal of its Gram matrix)."""
        d = self.diis
        if getattr(d, "_H", None) is None or d.get_num_vec() == 0:
            return float("nan")
        return float(np.sqrt(abs(d._H[d._head, d._head])))

    def fock_energy(self, dm, j, k):
        e_h = float(cp.vdot(self.H, dm)); e_j = float(cp.vdot(j, dm)); e_k = float(cp.vdot(k, dm))
        energy = self.enuc + e_h + 0.5 * e_j - 0.25 * e_k
        fock = self.H + j - 0.5 * k
        terms = {"one_electron": e_h, "coulomb": 0.5 * e_j, "exchange": -0.25 * e_k,
                 "electrons": float(cp.vdot(self.S, dm))}
        if not (terms["coulomb"] > 0 and terms["exchange"] < 0 and energy < 0):
            raise RuntimeError(f"unphysical energy terms {terms}")
        return energy, fock, terms

    def grad(self, fock, mo_c):
        """rms of gpu4pyscf's orbital gradient 2 C_vir^T F C_occ (equal to the
        CPU driver's sqrt(4 |r|^2_{S^-1} / (nocc nvir)))."""
        g = ghf.get_grad(mo_c, self.mo_occ, fock)
        return float(cp.linalg.norm(g)) / math.sqrt(g.size)

    # -------------------------------------------------------------- kernel
    def kernel(self, dm0=None):
        t_start = time.perf_counter()
        self.setup()
        t = time.perf_counter()
        dm = ghf.init_guess_by_atom(self.mol) if dm0 is None else cp.asarray(dm0)
        self.note("GUESS", seconds=round(time.perf_counter() - t, 2))
        tau = self._tau_now()
        j, tj = self.build_j(dm)
        k, tk = self.build_k(dm, tau)
        self._tau_full = tau
        e_old, fock, terms = self.fock_energy(dm, j, k)
        self.note("STAGE initial Fock", energy=e_old, j_s=round(tj, 2), k_s=round(tk, 2), tau=tau, **terms)
        since_full, energy, first = 0, e_old, True
        for it in range(1, self.max_iteration + 1):
            ti = time.perf_counter()
            # DIIS on (S, D, F) from the first SCF cycle on, as gpu4pyscf's get_fock
            first_cycle = first
            f_diag = fock if first else self.diis.update(self.S, dm, fock)
            first = False
            mo_e, mo_c, teig = self.solve(f_diag)
            f_diag = None
            dm_new, ddm, dm_err = self.density(mo_c, dm)
            diis_err = float("nan") if first_cycle else self.diis_error()
            since_full += 1
            full = self._need_full(since_full)
            tau = self._tau_now()
            j, tj = self.build_j(dm_new)
            if full:
                ddm = None; k = None
                k, tk = self.build_k(dm_new, tau)
                self._tau_full = tau; since_full = 0
            else:
                dk, tk = self.build_k(ddm, tau, kind="incremental")
                k += dk; dk = None; ddm = None
            dm = dm_new; dm_new = None
            energy, fock, terms = self.fock_energy(dm, j, k)
            g = self.grad(fock, mo_c)
            de = abs(energy - e_old)
            converged = de < self.tol and g < self.tol
            if converged and not full:                       # confirm with a full build
                k = None
                tau = self.tau
                k, tk2 = self.build_k(dm, tau)
                self._tau_full = tau; since_full = 0; full = True; tk += tk2
                energy, fock, terms = self.fock_energy(dm, j, k)
                g = self.grad(fock, mo_c)
                de = abs(energy - e_old)
                converged = de < self.tol and g < self.tol
            self._sync()
            self.note(f"ITER {it}", energy=energy, delta_e=de, delta_dm=dm_err, diis_err=diis_err, grad=g,
                      k_build="full" if full else "incremental", tau=tau,
                      j_s=round(tj, 2), k_s=round(tk, 2), eigh_s=round(teig, 2),
                      iter_s=round(time.perf_counter() - ti, 2),
                      homo=float(mo_e[self.nocc - 1]), **terms)
            e_old = energy
            if converged:
                break
        else:
            raise RuntimeError("SCF not converged")
        self.note("FINAL", energy=energy, iterations=it,
                  seconds=round(time.perf_counter() - t_start, 2), **terms)
        self._sampling = False
        self.iterlog.stop()
        return energy, dm
