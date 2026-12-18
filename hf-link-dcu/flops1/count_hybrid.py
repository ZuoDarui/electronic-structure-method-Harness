"""count_hybrid.py <carbons> [tau_final] [eig]: run_hybrid_link.py's SCF, unchanged (same code, same
arguments), plus a model FLOP count of every J and K build on the density that build actually used.

K (gpu4pyscf.scf.jk.get_k -> RYS_build_k): the quartets the kernel evaluates are counted exactly with
its own screening (create_tasks.cu): q_ij + q_kl >= log tau and max(d_ik, d_jk, d_il, d_jl) > log tau -
q_ij - q_kl, unique bas_kl <= bas_ij, on the _VHFOpt's own pair list / q_cond and on dm_cond computed
from the build's D or Delta D exactly as get_k does (apply_coeff_C_mat_CT + condense absmax + log).
FLOPs per quartet: Rys-quadrature operation-count model (rys_prim below) x all primitive quartets (no
primitive screening in the kernel) + 8 FLOPs per Cartesian integral for the 4 K updates (4 if ish == jsh).

J (gpu4pyscf.df.df_jk.get_j -> j_engine_3c2e, McMurchie-Davidson): no density screening and no aux
screening in the kernels, so the count is fixed per molecule: every primitive pair of the J engine's
pair list x every (decontracted) aux shell, two passes (contract_dm, contract_auxvec), plus the Hermite
transforms of the pairs and the two triangular solves with the Cholesky factor of j2c.

Each J/K build record in the ITER lines gains "model_k" (counts, FLOPs, histogram by L) and "model_count_s".
"""
import ctypes
import json
import os
import sys
import time

import numpy as np

import run_hybrid_link as R
import hf_hybrid_link as H
from hf_hybrid_link import HybridRHF

cp = H.cp
from gpu4pyscf.lib.cupy_helper import condense  # noqa: E402

KLIB = ctypes.CDLL(os.environ["KCOUNT_SO"])
KLIB.kcount.restype = ctypes.c_int
_ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def nf(l):
    return (l + 1) * (l + 2) // 2


def nf3(n):
    return (n + 1) * (n + 2) * (n + 3) // 6


def rys_prim(li, lj, lk, ll):
    """FLOPs of one primitive Cartesian shell quartet by Rys quadrature (2D-integral algorithm):
    roots/weights, quartet + per-root prefactors, 2D VRR on (li+lj+1)(lk+ll+1) per dim, bra/ket HRR per
    dim, assembly Ix*Iy*Iz summed over roots (mul + fma = 3 FLOPs per root per Cartesian integral)."""
    L = li + lj + lk + ll
    nr = L // 2 + 1
    nij, nkl = li + lj, lk + ll
    roots = 20 + 30 * nr
    pref = 30 + 15 * nr
    vrr = 3 * nr * (nij + 1) * (nkl + 1) * 4
    hrr = 3 * nr * ((li + 1) * (lj + 1) * (nkl + 1) + (li + 1) * (lj + 1) * (lk + 1) * (ll + 1)) * 2
    asm = nf(li) * nf(lj) * nf(lk) * nf(ll) * nr * 3
    return roots + pref + vrr + hrr + asm


PRIM = np.ascontiguousarray([[[[rys_prim(a, b, c, d) for d in range(5)] for c in range(5)]
                              for b in range(5)] for a in range(5)], dtype=np.float64).ravel()


def md3c(lp, lk):
    """FLOPs of one primitive (pair | aux) triplet per pass of the MD J engine: Boys function (with
    downward recursion), Hermite Coulomb integrals R_tuv up to L = lp + lk (all intermediate orders),
    contraction of the Hermite pair density / aux vector (2 nf3(lp) nf3(lk))."""
    L = lp + lk
    return 30 + 3 * L + 20 + 3 * (L + 1) * (L + 2) * (L + 3) * (L + 4) // 24 + 2 * nf3(lp) * nf3(lk)


def j_model(gdf):
    je = gdf.j_engine
    jm, am = je.mol, je.auxmol
    nb = jm.nbas
    pairs = np.asarray(je.shl_pair_idx, dtype=np.int64)
    ish, jsh = pairs // nb, pairs % nb
    lb, pb = jm._bas[:, 1].astype(int), jm._bas[:, 2].astype(int)
    la, pa = am._bas[:, 1].astype(int), am._bas[:, 2].astype(int)
    lp = lb[ish] + lb[jsh]
    wp = pb[ish] * pb[jsh]                       # primitive pairs per shell pair (1 when decontracted)
    aux_by_l = np.bincount(la, weights=pa, minlength=8)
    pair_by_lp = np.bincount(lp, weights=wp, minlength=9)
    tri = 0.0
    for a in range(len(pair_by_lp)):
        for k in range(len(aux_by_l)):
            if pair_by_lp[a] and aux_by_l[k]:
                tri += pair_by_lp[a] * aux_by_l[k] * md3c(a, k)
    trip = float(np.dot(pair_by_lp, np.ones_like(pair_by_lp))) * float(aux_by_l.sum())
    herm = float(np.sum(wp * np.array([nf(x) for x in lb[ish]]) * np.array([nf(x) for x in lb[jsh]])
                        * np.array([nf3(x) for x in lp]))) * 2 * 2   # D -> Hermite, Hermite -> J
    naux = int(am.nao_nr(cart=True))
    solve = 2.0 * naux * naux                    # two triangular solves, naux^2 FLOPs each
    return {"flops": 2 * tri + herm + solve, "triplet_flops": 2 * tri, "hermite_flops": herm,
            "solve_flops": solve, "prim_pairs": float(wp.sum()), "aux_prim_shells": float(pa.sum()),
            "prim_triplets": trip, "naux_cart": naux, "nbas_j": int(nb), "nao_cart_j": int(jm.nao_nr(cart=True)),
            "pairs_by_lp": pair_by_lp.tolist(), "aux_by_l": aux_by_l.tolist()}


class KCounter:
    def __init__(self, vhfopt, nthreads):
        sm = vhfopt.sorted_mol
        self.vhfopt, self.nsh, self.nthreads = vhfopt, int(sm.nbas), int(nthreads)
        self.l = np.ascontiguousarray(sm._bas[:, 1], dtype=np.int32)
        self.np_ = np.ascontiguousarray(sm._bas[:, 2], dtype=np.int32)
        pi, pj, q = [], [], []
        for (pm, qc, _) in vhfopt.bas_pair_cache.values():
            pm = cp.asnumpy(pm).astype(np.int64)
            pi.append(pm // self.nsh); pj.append(pm % self.nsh); q.append(cp.asnumpy(qc).astype(np.float32))
        self.pi = np.ascontiguousarray(np.concatenate(pi), dtype=np.int32)
        self.pj = np.ascontiguousarray(np.concatenate(pj), dtype=np.int32)
        self.q = np.ascontiguousarray(np.concatenate(q), dtype=np.float32)
        assert (self.pi >= self.pj).all(), "pair list is not lower-triangular"
        self.ao_loc = sm.ao_loc
        self.info = {"nbas_k": self.nsh, "nao_cart_k": int(sm.ao_loc[-1]), "npair_k": int(len(self.q)),
                     "max_l": int(self.l.max()), "max_nprim": int(self.np_.max()),
                     "prim_shells": int(self.np_.sum())}

    def dcond(self, dm):
        n = dm.shape[-1]
        d = cp.asarray(dm, order="C").reshape(1, n, n)
        dms = self.vhfopt.apply_coeff_C_mat_CT(d)
        d = None
        dc = condense("absmax", dms, self.ao_loc)
        dms = None
        dc = cp.log(dc + 1e-300).astype(np.float32)
        out = np.ascontiguousarray(cp.asnumpy(dc).reshape(self.nsh, self.nsh))
        dc = None
        cp.get_default_memory_pool().free_all_blocks()
        return out

    def count_dc(self, dch, tau):
        out, hn, hf = np.zeros(7), np.zeros(13), np.zeros(13)
        KLIB.kcount(ctypes.c_int(self.nsh), ctypes.c_int(len(self.q)), _ptr(self.pi), _ptr(self.pj), _ptr(self.q),
                    _ptr(dch), _ptr(self.l), _ptr(self.np_), _ptr(PRIM), ctypes.c_float(np.log(tau)),
                    ctypes.c_int(self.nthreads), _ptr(out), _ptr(hn), _ptr(hf))
        keys = ["quartets", "int_flops", "digest_flops", "prim_quartets", "prim_cart_integrals",
                "cart_integrals", "visits"]
        r = dict(zip(keys, out.tolist()))
        r["flops"] = r["int_flops"] + r["digest_flops"]
        r["hist_quartets_by_L"] = hn.tolist()
        r["hist_flops_by_L"] = hf.tolist()
        return r

    def count(self, dm, tau):
        return self.count_dc(self.dcond(dm), tau)

    def brute(self, dch, tau):
        """All pairs x pairs with the kernel's test (small molecules only): validates count_dc."""
        c = np.float32(np.log(tau))
        i, j, q = self.pi.astype(np.int64), self.pj.astype(np.int64), self.q
        key = i * self.nsh + j
        Q = q[:, None] + q[None, :]
        D = np.maximum.reduce([dch[i[:, None], i[None, :]], dch[j[:, None], i[None, :]],
                               dch[i[:, None], j[None, :]], dch[j[:, None], j[None, :]]])
        keep = (Q >= c) & (D > c - Q) & (key[None, :] <= key[:, None])
        l, p = self.l.astype(np.int64), self.np_.astype(np.float64)
        nfv = np.array([nf(x) for x in range(8)], dtype=np.float64)
        a, b = np.nonzero(keep)
        I, J, K, L = i[a], j[a], i[b], j[b]
        fi = PRIM[((l[I] * 5 + l[J]) * 5 + l[K]) * 5 + l[L]] * p[I] * p[J] * p[K] * p[L]
        nfq = nfv[l[I]] * nfv[l[J]] * nfv[l[K]] * nfv[l[L]]
        fd = np.where(I == J, 4.0, 8.0) * nfq
        return {"quartets": float(len(a)), "flops": float(fi.sum() + fd.sum())}


class CountingHybrid(HybridRHF):
    validate = False

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        t = time.perf_counter()
        self.kc = KCounter(self.vhfopt, int(os.environ.get("OMP_NUM_THREADS", "48")))
        self.note("SETUP KCOUNT", seconds=round(time.perf_counter() - t, 1), **self.kc.info)
        self._jmodel = None

    def _jk(self, dm_j, dm_k, grid, screen_dm=None):
        out = super()._jk(dm_j, dm_k, grid, screen_dm)
        b = self._builds[-1]
        t = time.perf_counter()
        if self._jmodel is None:
            self._jmodel = j_model(self.gdf)
            self.note("J_MODEL", **self._jmodel)
        dch = self.kc.dcond(dm_k)
        b["model_k"] = self.kc.count_dc(dch, b["tau"])
        b["model_j_flops"] = self._jmodel["flops"]
        if type(self).validate:
            for tau in (b["tau"], 1e-8, 1e-6):
                bf = self.kc.brute(dch, tau)
                ck = self.kc.count_dc(dch, tau)
                ok = bf["quartets"] == ck["quartets"] and abs(bf["flops"] - ck["flops"]) <= 1e-9 * max(bf["flops"], 1)
                print(f"KCOUNT_VALIDATE tau {tau:.1e} brute {bf['quartets']:.0f} {bf['flops']:.6e} "
                      f"kcount {ck['quartets']:.0f} {ck['flops']:.6e} {'OK' if ok else 'MISMATCH'}", flush=True)
                if not ok:
                    raise SystemExit("KCOUNT_VALIDATE MISMATCH")
        b["model_count_s"] = round(time.perf_counter() - t, 2)
        return out


if __name__ == "__main__":
    nc = int(sys.argv[1]); tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-12
    eig = sys.argv[3] if len(sys.argv) > 3 else "chefsi"
    R.lib.num_threads(int(os.environ.get("OMP_NUM_THREADS", "48")))
    R.HybridRHF = CountingHybrid
    CountingHybrid.validate = True                # C2H6 warm-up: kcount vs brute force on every build
    t = time.perf_counter(); R.run(2, tau, log=True, eig=eig)
    print(f"WARMUP {time.perf_counter() - t:.1f} s", flush=True)
    CountingHybrid.validate = False
    R.run(nc, tau, eig=eig)
