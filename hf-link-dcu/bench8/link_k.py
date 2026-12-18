"""LinK exchange: analytic four-centre K with linear-scaling screening.

``LinKExchange(mol).build(dm)`` returns K_il = sum_jk (ij|kl) D_jk (PySCF's
``get_jk(...)[1]`` convention) for a symmetric density, computed in
``link_k.c`` (libcint integrals, OpenMP).  Setup (once per molecule):

* candidate shell pairs from the most diffuse primitive exponents,
  mu R^2 < pair_cut (mu = a b / (a + b));
* Schwarz factors Q_IJ = max sqrt((ij|ij)) for the candidates (C, OpenMP);
* pairs with 2 Q_IJ Qmax < tau dropped (they cannot reach tau for |D| <= 2);
* bra lists (J <= I, pid order) and ket lists (all partners, Q descending).

Per build the C code forms the density lists and runs the LinK loops.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from pyscf.gto import moleintor
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
_LIB = None


def _libcint_dir():
    """Directory of the libcint.so that PySCF itself loads (wheel or conda)."""
    import pyscf
    root = Path(pyscf.__file__).resolve().parent
    cand = [root / "lib" / "deps" / "lib"] + [p / "lib" for p in root.parents]
    for d in cand:
        if (d / "libcint.so").exists() or (d / "libcint.so.6").exists():
            return d
    raise RuntimeError("libcint.so not found next to pyscf")


def build_library(force=False, march="x86-64-v3"):
    so = _HERE / "liblink_k.so"
    src = _HERE / "link_k.c"
    if so.exists() and not force and so.stat().st_mtime >= src.stat().st_mtime:
        return so
    d = _libcint_dir()
    lib = "-lcint" if (d / "libcint.so").exists() else f"-l:libcint.so.6"
    tmp = so.with_suffix(f".so.{os.getpid()}")
    cmd = ["gcc", "-O3", f"-march={march}", "-mtune=native", "-fopenmp", "-fPIC", "-shared",
           "-o", str(tmp), str(src), f"-L{d}", lib, f"-Wl,-rpath,{d}", "-lm"]
    subprocess.run(cmd, check=True)
    os.replace(tmp, so)
    return so


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(str(build_library()))
    return _LIB


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class LinKExchange:
    def __init__(self, mol, tau=1e-10, nthreads=None, pair_cut=40.0, log=None, qqr=True,
                 qqr_ext=2.0):
        self.mol = mol
        self.tau = float(tau)
        self.nthreads = int(nthreads or os.environ.get("OMP_NUM_THREADS", os.cpu_count()))
        self.log = log or (lambda m: None)
        t0 = time.perf_counter()
        self.atm = np.asarray(mol._atm, dtype=np.int32, order="C")
        self.bas = np.asarray(mol._bas, dtype=np.int32, order="C")
        self.env = np.asarray(mol._env, dtype=np.float64, order="C")
        self.ao_loc = np.asarray(mol.ao_loc_nr(), dtype=np.int32)
        self.nao = int(self.ao_loc[-1])
        self.nbas = mol.nbas
        self._cintopt = moleintor.make_cintopt(self.atm, self.bas, self.env, "int2e_sph")
        pi, pj = self._candidate_pairs(pair_cut)
        q = np.empty(len(pi))
        _lib().LINKschwarz(_ptr(q), _ptr(pi), _ptr(pj), ctypes.c_long(len(pi)),
                           _ptr(self.atm), ctypes.c_int(mol.natm), _ptr(self.bas),
                           ctypes.c_int(self.nbas), _ptr(self.env), self._cintopt,
                           ctypes.c_int(self.nthreads))
        t1 = time.perf_counter()
        qglob = float(q.max())
        keep = 2.0 * q * qglob >= self.tau
        pi, pj, q = pi[keep], pj[keep], q[keep]
        order = np.lexsort((pj, pi))                      # pid order (I, J)
        pi, pj, q = pi[order], pj[order], q[order]
        nbas = self.nbas
        self.bptr = np.zeros(nbas + 1, dtype=np.int32)
        np.add.at(self.bptr, pi + 1, 1)
        self.bptr = np.cumsum(self.bptr).astype(np.int32)
        self.bj = np.ascontiguousarray(pj, dtype=np.int32)
        self.bq = np.ascontiguousarray(q, dtype=np.float64)
        pid = np.arange(len(pi), dtype=np.int32)
        # ket lists: both directions, diagonal once
        off = pi != pj
        kk = np.concatenate([pi, pj[off]])
        ll = np.concatenate([pj, pi[off]])
        qq = np.concatenate([q, q[off]])
        pp = np.concatenate([pid, pid[off]])
        order = np.lexsort((-qq, kk))
        self.ql = np.ascontiguousarray(ll[order], dtype=np.int32)
        self.qq = np.ascontiguousarray(qq[order], dtype=np.float64)
        self.qpid = np.ascontiguousarray(pp[order], dtype=np.int32)
        self.qptr = np.zeros(nbas + 1, dtype=np.int64)
        np.add.at(self.qptr, kk + 1, 1)
        self.qptr = np.cumsum(self.qptr).astype(np.int32)
        self.qmax = np.zeros(nbas)
        np.maximum.at(self.qmax, kk, qq)
        shl = mol.aoslice_by_atom()[:, :2]
        starts = sorted(set(int(s) for s in shl[:, 0]) | {nbas})
        self.gptr = np.asarray(starts, dtype=np.int32)
        self.npair = len(pi)
        # pair centres / extents / charge factors for the optional QQR screen
        bas = self.bas
        amin = np.array([mol.bas_exp(s).min() for s in range(nbas)])
        lang = bas[:, 1].astype(float)
        cen = mol.atom_coords()[bas[:, 0]]
        zeta = amin[pi] + amin[pj]
        self.pcen = np.ascontiguousarray((amin[pi, None] * cen[pi] + amin[pj, None] * cen[pj]) / zeta[:, None])
        self.pext = np.ascontiguousarray(float(qqr_ext) * np.sqrt((lang[pi] + lang[pj] + 1.0) / zeta))
        self.pfac = np.ascontiguousarray((np.pi / (2.0 * zeta)) ** 0.25)
        self.qqr = bool(qqr)
        self.setup_seconds = time.perf_counter() - t0
        self.setup_stats = {"candidate_pairs": int(keep.size), "pairs": int(self.npair),
                            "schwarz_s": round(t1 - t0, 2),
                            "setup_s": round(self.setup_seconds, 2), "qmax": qglob}
        self.last_stats = {}
        self.log(f"LinK setup {self.setup_stats}")

    def _candidate_pairs(self, pair_cut):
        mol = self.mol
        bas = self.bas
        amin = np.array([mol.bas_exp(s).min() for s in range(self.nbas)])
        centre = mol.atom_coords()[bas[:, 0]]
        atom_amin = np.full(mol.natm, np.inf)
        np.minimum.at(atom_amin, bas[:, 0], amin)
        mu_min = atom_amin.min() / 2.0
        rmax = np.sqrt(pair_cut / mu_min)
        tree = cKDTree(mol.atom_coords())
        ap = tree.query_pairs(rmax, output_type="ndarray")
        ap = np.vstack([ap, np.repeat(np.arange(mol.natm), 2).reshape(-1, 2)])
        shl = mol.aoslice_by_atom()[:, :2]
        out_i, out_j = [], []
        for a, b in ap:
            sa = np.arange(shl[a, 0], shl[a, 1])
            sb = np.arange(shl[b, 0], shl[b, 1])
            I, J = np.meshgrid(sa, sb, indexing="ij")
            I, J = I.ravel(), J.ravel()
            if a == b:
                sel = I >= J
                hi, lo = I[sel], J[sel]
            else:
                hi, lo = np.maximum(I, J), np.minimum(I, J)
            mu = amin[hi] * amin[lo] / (amin[hi] + amin[lo])
            r2 = np.sum((centre[hi] - centre[lo]) ** 2, axis=1)
            k = mu * r2 < pair_cut
            out_i.append(hi[k]); out_j.append(lo[k])
        pi = np.concatenate(out_i).astype(np.int32)
        pj = np.concatenate(out_j).astype(np.int32)
        return np.ascontiguousarray(pi), np.ascontiguousarray(pj)

    def build(self, dm, out=None, tau=None, qqr=None):
        dm = np.ascontiguousarray(dm, dtype=np.float64)
        n = self.nao
        if dm.shape != (n, n):
            raise ValueError("dm shape")
        if out is None:
            out = np.zeros((n, n))
        else:
            out[:] = 0.0
        stats = np.zeros(9)
        t = time.perf_counter()
        _lib().LINKbuild_k(
            _ptr(out), _ptr(dm), ctypes.c_int(n), _ptr(self.ao_loc),
            _ptr(self.bptr), _ptr(self.bj), _ptr(self.bq),
            _ptr(self.qptr), _ptr(self.ql), _ptr(self.qq), _ptr(self.qpid),
            _ptr(self.qmax), _ptr(self.gptr), ctypes.c_int(len(self.gptr) - 1),
            ctypes.c_double(self.tau if tau is None else float(tau)),
            _ptr(self.atm), ctypes.c_int(self.mol.natm), _ptr(self.bas),
            ctypes.c_int(self.nbas), _ptr(self.env), self._cintopt,
            ctypes.c_int(self.nthreads), _ptr(stats),
            *((_ptr(self.pcen), _ptr(self.pext), _ptr(self.pfac)) if (self.qqr if qqr is None else qqr)
              else (None, None, None)))
        self.last_stats = {"seconds": round(time.perf_counter() - t, 3),
                           "quartets": int(stats[0]), "candidates": int(stats[1]),
                           "dlist": int(stats[2]), "max_window_mb": round(stats[3] * 8e-6, 1),
                           "dlist_s": round(stats[4], 3), "quartet_s": round(stats[5], 3),
                           "flush_symm_s": round(stats[6], 3),
                           "qqr_skipped": int(stats[8])}
        return out
