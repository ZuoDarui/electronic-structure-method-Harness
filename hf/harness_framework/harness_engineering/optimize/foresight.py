"""Target-scale foresight for the RHF program family (W/R model, after BORN, arXiv:2611.22897).

Runtime is split into two sources that are measured separately:

* workload W  -- which primitive kernels a program calls on a given system, with which
                 shapes and how often. Counted from the system's dimensions (nao, naux,
                 nocc, atom sizes, DF panel widths) and an SCF schedule (cycles, float32
                 builds); never by running the program on that system.
* throughput R -- the time of each primitive kernel at that shape on the target hardware,
                 measured by a microbenchmark (``microbench``) under the target thread count.

T_hat = c * sum_k count_k * t_k(shape_k), with one constant c fitted on proxy systems for
overheads the microbenchmarks miss (Python dispatch, allocation, cache effects). Iteration
counts come from proxies too. The same counts give the resident memory M_hat of a strategy.

Workload models describe the Stage 2 v2 program (dense DF tensor) and its DF-panel data path
(``df_panels``: per atom, the DF rows of its AOs restricted to the AO columns whose factor is
above the screening threshold). Primitive names:

  gemm(m,k,n,dt)  A(m,k) @ B(k,n)         matmul3(b,m,k,n)  (b,m,k) @ (k,n)
  gemv(m,k)       A(m,k) @ v(k)           vecmat(m,k)       v(m) @ A(m,k)
  einsumc(p,n,c)  einsum("Ppi,pi->P")     copyt(p,n,c,dt)   (p,n,c)->(n,p*c) transpose copy
  ew(N)           a += b on N doubles     cast32(N)         float64 -> float32 copy
  gather(naux,n,a) B[:, ao, ao] atom block   take(rows, cols) X[idx] row gather
  eigh(n) / eigvalsh(n)                   scatter(N)        Y[idx] += X on N doubles
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

SCHEMA = "hf.foresight/1"
STEP = 16          # v2 fused J/K: auxiliary functions per block (Stage 2 iteration 1)
SAD_CYCLES = 12
MIXED_NAO_MIN = 200


# ----------------------------------------------------------------------------- helpers
def sad_orbitals(z: int) -> int:
    """Occupied spatial orbitals of the SAD fractional-occupation atom (partially filled shells count fully)."""
    shells, left, count = (1, 1, 3, 1, 3), int(z), 0
    for degeneracy in shells:
        if left <= 0:
            break
        count += degeneracy
        left -= 2 * degeneracy
    return count


def dims_from_problem(problem: dict) -> dict:
    meta = problem["metadata"]
    labels = meta["ao_labels"]
    owners = [int(str(label).split()[0]) for label in labels]
    natm = len(meta["geometry_bohr"])
    sizes = [owners.count(a) for a in range(natm)]
    z = {"H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10}
    if "df_factors" in problem:
        naux = int(problem["df_factors"].shape[0])
    else:
        naux = int(meta["naux"])
    return {"nao": int(problem["overlap"].shape[0]), "naux": naux, "nocc": int(problem["nelectron"]) // 2,
            "atom_nao": sizes, "atom_z": [z[row[0]] for row in meta["geometry_bohr"]]}


class Calls:
    def __init__(self):
        self.count = Counter()

    def add(self, component, prim, shape, k=1):
        if k:
            self.count[(component, prim, tuple(int(s) if not isinstance(s, str) else s for s in shape))] += k

    def merge(self, other, k=1):
        for key, value in other.count.items():
            self.count[key] += value * k

    def to_json(self):
        return [{"component": c, "prim": p, "shape": list(s), "count": n} for (c, p, s), n in sorted(self.count.items())]


# ----------------------------------------------------------------------------- workloads
def jk_occupied_calls(calls: Calls, component: str, naux: int, n: int, ncol: int, dt: str):
    full, rest = divmod(naux, STEP)
    for p, k in ((STEP, full), (rest, 1 if rest else 0)):
        if not k:
            continue
        calls.add(component, "gemm", (p * n, n, ncol, dt), k)
        calls.add(component, "einsumc", (p, n, ncol, dt), k)
        calls.add(component, "vecmat", (p, n * n, dt), k)
        calls.add(component, "copyt", (p, n, ncol, dt), k)
        calls.add(component, "gemm", (n, p * ncol, n, dt), k)
        calls.add(component, "ew", (n * n,), 2 * k)


def panel_jk_calls(calls: Calls, component: str, panels: list, naux: int, n: int, ncol: int, dt: str):
    """J/K of D = 2 C C^T on DF panels (one row panel per atom, all auxiliary functions at once).

    half[A] = R_A (naux*nA, w_A) @ C[cols_A] ; rho += R_A . D[A, cols_A] ; J[A, cols_A] = rho . R_A ;
    H[A] = half[A] transposed into (nA, naux*ncol) ; K = H H^T (one GEMM)."""
    for n_a, width in panels:
        calls.add(component, "take", (width, ncol, dt))
        calls.add(component, "gemm", (naux * n_a, width, ncol, dt))
        calls.add(component, "copyt", (naux, n_a, ncol, dt))
        calls.add(component, "take", (n_a, width, "f8"))
        calls.add(component, "gemv", (naux, n_a * width, dt))
        calls.add(component, "vecmat", (naux, n_a * width, dt))
        calls.add(component, "scatter", (n_a * width,))
    # K = H H^T with k = naux*ncol: timed on a k-slice and scaled (GEMM time is linear in k here)
    kslice = 64 * ncol
    calls.add(component, "syrkk", (n, kslice, dt), (naux * ncol) / kslice)
    calls.add(component, "ew", (n * n,), 3)


def scf_calls(d: dict, schedule: dict, storage: str = "dense", panels=None) -> Calls:
    """Primitive calls of one solve() of the v2 program (R7 algorithm: occupied K, atomic-block SAD,
    no final rebuild, mixed precision) for system dimensions d and SCF schedule.

    schedule: cycles (SCF iterations), fp32_builds (float32 Fock builds incl. SAD and the initial one),
    diis_space."""
    n, naux, nocc = d["nao"], d["naux"], d["nocc"]
    atoms, zs = d["atom_nao"], d["atom_z"]
    cycles, fp32 = int(schedule["cycles"]), int(schedule.get("fp32_builds", 0))
    diis = int(schedule.get("diis_space", 8))
    mixed = n >= MIXED_NAO_MIN and fp32 > 0
    c = Calls()
    jk = (lambda comp, ncol, dt: jk_occupied_calls(c, comp, naux, n, ncol, dt)) if storage == "dense" else \
         (lambda comp, ncol, dt: panel_jk_calls(c, comp, panels, naux, n, ncol, dt))
    # orthogonalizer
    c.add("orthogonalizer", "eigh", (n,))
    c.add("orthogonalizer", "ew", (n * n,))
    # SAD on atomic DF blocks
    width = sum(sad_orbitals(z) for z in zs)
    for a in atoms:
        c.add("sad", "gather", (naux, n, a))
        c.add("sad", "eigh", (a,))
    for a in atoms:
        c.add("sad", "gemv", (naux, a * a, "f8"), SAD_CYCLES)
        c.add("sad", "vecmat", (naux, a * a, "f8"), SAD_CYCLES)
        c.add("sad", "matmul3", (naux, a, a, a), SAD_CYCLES)
        c.add("sad", "copyt", (naux, a, a, "f8"), 2 * SAD_CYCLES)
        c.add("sad", "gemm", (a, naux * a, a, "f8"), SAD_CYCLES)
        c.add("sad", "eigh", (a,), SAD_CYCLES)
        c.add("sad", "gemm", (a, a, a, "f8"), 4 * SAD_CYCLES)
    c.add("sad", "gemm", (n, width, n, "f8"))
    # Fock builds: SAD Fock, initial evaluate, one per cycle
    builds = cycles + 2
    if mixed:
        c.add("fock_fp32", "cast32", (naux * n * n,) if storage == "dense" else
              (sum(naux * na * w for na, w in panels),))
    for index in range(builds):
        dt = "f4" if index < fp32 else "f8"
        ncol = width if index == 0 else nocc
        comp = "fock_fp32" if dt == "f4" else "fock_fp64"
        if dt == "f4":
            c.add(comp, "cast32", (n * ncol,))
        jk(comp, ncol, dt)
        c.add(comp, "ew", (n * n,), 4)
    # SAD Fock diagonalization
    c.add("diagonalize", "gemm", (n, n, n, "f8"), 2)
    c.add("diagonalize", "eigh", (n,))
    c.add("diagonalize", "gemm", (n, n, n, "f8"))
    # evaluate(): density, energy, commutator, orthogonal Fock (initial + every cycle)
    evaluations = cycles + 1
    c.add("evaluate", "gemm", (n, n, n, "f8"), 7 * evaluations)
    c.add("evaluate", "ew", (n * n,), 6 * evaluations)
    # DIIS + diagonalization per cycle
    for cycle in range(1, cycles + 1):
        m = min(cycle, diis)
        c.add("diis", "gemm", (n, n, n, "f8"), 2)
        c.add("diis", "ew", (m * n * n,), 2)
        c.add("diis", "gemm", (m, n * n, m, "f8"))
        c.add("diagonalize", "eigh", (n,))
        c.add("diagonalize", "gemm", (n, n, n, "f8"))
    # convergence: canonicalize + density + mo_energy
    nv = n - nocc
    for sub in (nocc, nv):
        if sub:
            c.add("finish", "gemm", (sub, n, n, "f8"))
            c.add("finish", "gemm", (sub, n, sub, "f8"))
            c.add("finish", "eigh", (sub,))
            c.add("finish", "gemm", (n, sub, sub, "f8"))
    c.add("finish", "gemm", (n, n, n, "f8"))
    c.add("finish", "eigvalsh", (n,))
    return c


def resident_bytes(d: dict, storage: str, panels=None, mixed=False, diis=8) -> dict:
    """Peak resident memory of solve() by tensor (bytes)."""
    n, naux, nocc = d["nao"], d["naux"], d["nocc"]
    if storage == "dense":
        factors = 8 * naux * n * n
    else:
        factors = 8 * sum(naux * na * w for na, w in panels)
    out = {"df_factors": factors,
           "df_factors_fp32": factors // 2 if mixed else 0,
           "half_transform": (8 * naux * n * nocc) if storage != "dense" else 8 * STEP * n * nocc * 2,
           "n2_matrices": 8 * n * n * (24 + 2 * diis)}
    if storage != "dense":
        widest = max(na * w for na, w in panels)
        out["panel_work"] = 8 * naux * widest * 2
    out["total"] = sum(out.values())
    return out


# ----------------------------------------------------------------------------- microbench
def _rand(shape, dt, rng):
    dtype = np.float32 if dt == "f4" else np.float64
    if math.prod(shape) > 4_000_000:          # large operands: values do not change BLAS timing
        return np.full(shape, 1e-3, dtype=dtype)
    return rng.standard_normal(shape).astype(dtype)


def _kernel(prim, shape, rng):
    """Return a zero-argument callable executing one primitive at this shape."""
    if prim == "gemm":
        m, k, n, dt = shape
        a, b = _rand((m, k), dt, rng), _rand((k, n), dt, rng)
        return lambda: a @ b
    if prim == "gemmk":                        # (m, k_measured, n, dt): a k-slice of a huge-k GEMM
        m, k, n, dt = shape
        a, b = _rand((m, k), dt, rng), _rand((k, n), dt, rng)
        return lambda: a @ b
    if prim == "syrkk":                        # (n, k_measured, dt): A @ A.T on a k-slice
        n, k, dt = shape
        a = _rand((n, k), dt, rng)
        return lambda: a @ a.T
    if prim == "matmul3":
        b_, m, k, n = shape
        a, b = _rand((b_, m, k), "f8", rng), _rand((k, n), "f8", rng)
        return lambda: a @ b
    if prim == "gemv":
        m, k, dt = shape
        a, v = _rand((m, k), dt, rng), _rand((k,), dt, rng)
        return lambda: a @ v
    if prim == "vecmat":
        m, k, dt = shape
        a, v = _rand((m, k), dt, rng), _rand((m,), dt, rng)
        return lambda: np.tensordot(v, a, axes=(0, 0))
    if prim == "einsumc":
        p, n, c, dt = shape
        h, x = _rand((p, n, c), dt, rng), _rand((n, c), dt, rng)
        return lambda: np.einsum("Ppi,pi->P", h, x)
    if prim == "copyt":
        p, n, c, dt = shape
        h = _rand((p, n, c), dt, rng)
        return lambda: h.transpose(1, 0, 2).reshape(n, p * c)
    if prim == "ew":
        (count,) = shape
        count = min(count, SLICE)
        a, b = _rand((count,), "f8", rng), _rand((count,), "f8", rng)

        def run():
            a.__iadd__(b)
        return run
    if prim == "cast32":
        (count,) = shape
        a = _rand((min(count, SLICE),), "f8", rng)
        return lambda: a.astype(np.float32)
    if prim == "gather":                      # same access pattern (naux*a rows of a elements) on a slab
        naux, n, a = shape
        b = _rand((naux, a, min(n, 4 * a)), "f8", rng)
        ao = np.arange(a)
        return lambda: b[:, ao[:, None], ao[None, :]]
    if prim == "take":
        rows, cols, dt = shape
        x = _rand((rows * 2, cols), dt, rng)
        idx = np.sort(rng.choice(rows * 2, rows, replace=False))
        return lambda: x[idx]
    if prim == "scatter":
        (count,) = shape
        y, x = np.zeros(count * 2), _rand((count,), "f8", rng)
        idx = np.sort(rng.choice(count * 2, count, replace=False))

        def run():
            y[idx] += x
        return run
    if prim in ("eigh", "eigvalsh"):
        (n,) = shape
        a = _rand((n, n), "f8", rng)
        a = a + a.T
        return (lambda: np.linalg.eigh(a)) if prim == "eigh" else (lambda: np.linalg.eigvalsh(a))
    raise ValueError(f"unknown primitive {prim}")


SLICE = 100_000_000   # elementwise primitives longer than this are timed on a slice and scaled linearly


def _scale(prim, shape):
    if prim in ("ew", "cast32") and shape[0] > SLICE:
        return shape[0] / SLICE
    return 1.0


def microbench(entries, repeat=3, budget_s=30.0) -> list:
    """Time each (prim, shape) once per repeat; report the best. Runs in the calling process,
    so thread counts are whatever the environment pins."""
    rng = np.random.default_rng(7)
    results = []
    for prim, shape in entries:
        kernel = _kernel(prim, tuple(shape), rng)
        kernel()                                   # warm-up (page faults, BLAS init)
        best, spent, runs = math.inf, 0.0, 0
        while runs < repeat or (spent < 0.05 and runs < 200):
            t0 = time.perf_counter()
            kernel()
            dt = time.perf_counter() - t0
            best, spent, runs = min(best, dt), spent + dt, runs + 1
            if spent > budget_s:
                break
        scale = _scale(prim, tuple(shape))
        results.append({"prim": prim, "shape": list(shape), "seconds": best * scale, "runs": runs,
                        "scaled_by": scale})
        del kernel
    return results


def run_microbench(entries, python: str, threads: int, output: Path, repeat=3) -> dict:
    """Microbenchmark in a fresh process pinned to ``threads`` BLAS/OpenMP threads."""
    output.mkdir(parents=True, exist_ok=True)
    request = output / "microbench_request.json"
    request.write_text(json.dumps({"entries": [[p, list(s)] for p, s in entries], "repeat": repeat}) + "\n")
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "PYTHONPATH")}
    env.update({key: str(threads) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    command = [python, "-m", "harness_engineering.optimize.foresight", "_microbench", "--request", str(request),
               "--output", str(output / "microbench.json")]
    started = time.perf_counter()
    process = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], env=env,
                             capture_output=True, text=True)
    if process.returncode != 0:
        raise RuntimeError(process.stderr[-3000:])
    data = json.loads((output / "microbench.json").read_text())
    data["wall_seconds"] = time.perf_counter() - started
    data["threads"] = threads
    (output / "microbench.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


def table(bench: dict) -> dict:
    return {(row["prim"], tuple(row["shape"])): row["seconds"] for row in bench["results"]}


def predict(calls: Calls, times: dict, c: float = 1.0) -> dict:
    per_component = defaultdict(float)
    missing = []
    for (component, prim, shape), count in calls.count.items():
        key = (prim, tuple(shape))
        if key not in times:
            missing.append(key)
            continue
        per_component[component] += count * times[key]
    if missing:
        raise KeyError(f"no microbenchmark for {missing[:5]}")
    raw = sum(per_component.values())
    return {"raw_seconds": raw, "c": c, "seconds": c * raw,
            "components": {k: c * v for k, v in sorted(per_component.items(), key=lambda kv: -kv[1])}}


def unique_entries(*call_sets):
    seen = []
    for calls in call_sets:
        for (_, prim, shape) in calls.count:
            if (prim, shape) not in seen:
                seen.append((prim, shape))
    return seen


def schedule_from_profile(report: dict) -> dict:
    stats = {row["name"]: row for row in report["blocks"]}
    total = stats.get("jk_occupied", {}).get("calls", 0)
    fp32 = stats.get("jk_occupied32", {}).get("calls", 0)
    return {"cycles": int(report["scf_cycles"]), "fp32_builds": int(fp32), "fp64_builds": int(total - fp32),
            "diis_space": int(report["options"].get("diis_space", 8))}


def fit_power_law(xs, ys):
    """Proxy-fitted model t = a n^b (least squares in log space), the baseline BORN compares against."""
    b, log_a = np.polyfit(np.log(xs), np.log(ys), 1)
    return float(math.exp(log_a)), float(b)


# ----------------------------------------------------------------------------- large-target foresight
LATTICE_CLASS_REPRESENTATIVE = {3: 0, 2: 1, 1: 5, 0: 21}   # ends-on-boundary count -> sampled molecule index


def water_lattice_panels(count: dict, tau: str, shape=(4, 4, 4)) -> list:
    """(nA, width) for every atom of an x-major water lattice, each molecule taking the sampled widths
    of the representative molecule of its class (corner/edge/face/interior)."""
    sampled = {a["atom"]: a for a in count["atoms"]}
    panels = []
    for ix in range(shape[0]):
        for iy in range(shape[1]):
            for iz in range(shape[2]):
                ends = sum(int(i in (0, s - 1)) for i, s in zip((ix, iy, iz), shape))
                rep = LATTICE_CLASS_REPRESENTATIVE[ends]
                for k in range(3):
                    atom = sampled[3 * rep + k]
                    panels.append((atom["nA"], atom["widths"][tau]))
    return panels


def panel_trial_jk_calls(calls: Calls, panels, naux: int, n: int, block=128):
    """The worker's three build_jk calls on arbitrary densities (panel_jk_density)."""
    comp = "trial_jk"
    calls.add(comp, "eigh", (n,), 3)
    full, rest = divmod(naux, block)
    for p, k in ((block, full), (rest, 1 if rest else 0)):
        if not k:
            continue
        for n_a, width in panels:
            calls.add(comp, "take", (width, n, "f8"), 3 * k)
            calls.add(comp, "gemm", (p * n_a, width, n, "f8"), 3 * k)
            calls.add(comp, "copyt", (p, n_a, n, "f8"), 3 * k)
        calls.add(comp, "ew", (n * p * n,), 3 * k)
        kslice = 8 * n
        calls.add(comp, "gemmk", (n, kslice, n, "f8"), 3 * k * (p * n) / kslice)
    for n_a, width in panels:
        calls.add(comp, "take", (n_a, width, "f8"), 3)
        calls.add(comp, "gemv", (naux, n_a * width, "f8"), 3)
        calls.add(comp, "vecmat", (naux, n_a * width, "f8"), 3)
        calls.add(comp, "scatter", (n_a * width,), 3)


def panel_memory(d: dict, panels, mixed: bool, sad_width: int) -> dict:
    n, naux, nocc = d["nao"], d["naux"], d["nocc"]
    factors = 8 * sum(naux * na * w for na, w in panels)
    if mixed:   # SAD + early builds in float32 (H32 with the SAD width), later float64 (H64 with nocc)
        half = max(4 * n * naux * sad_width, 8 * n * naux * nocc)
    else:
        half = 8 * n * naux * max(sad_width, nocc)
    out = {"df_panels": factors, "df_panels_fp32": factors // 2 if mixed else 0, "half_transform": half,
           "panel_gemm_out": 8 * naux * max(na for na, _ in panels) * max(sad_width, nocc),
           "n2_matrices": 8 * n * n * (24 + 2 * 8), "interpreter_blas": 1 << 30}
    out["total"] = sum(out.values())
    return out


def dense_memory(d: dict, mixed: bool) -> dict:
    n, naux, nocc = d["nao"], d["naux"], d["nocc"]
    out = {"df_factors": 8 * naux * n * n, "df_factors_fp32": 4 * naux * n * n if mixed else 0,
           "n2_matrices": 8 * n * n * (24 + 2 * 8), "interpreter_blas": 1 << 30}
    out["total"] = sum(out.values())
    return out


def error_model(errors: list, fit_systems, holdout, target_nao: int, margin: float) -> dict:
    """Per tau: least-squares line in nao through the fit proxies for the trial J/K error and the
    reference-density Fock error; held-out proxy check; target prediction times a margin."""
    rows = {s["system"]: s for s in errors}
    taus = errors[0]["taus"]
    out = {}
    for t_index, tau in enumerate(taus):
        entry = {}
        for metric, key in (("trial_jk", ("trial_j_max_abs", "trial_k_max_abs")), ("ref_fock", ("ref_fock_max_abs",)),
                            ("ref_energy", ("ref_energy_abs",))):
            xs = [rows[s]["nao"] for s in fit_systems]
            ys = [max(rows[s]["results"][t_index][k] for k in key) for s in fit_systems]
            slope, intercept = np.polyfit(xs, ys, 1)
            fit = lambda x: max(float(intercept + slope * x), max(ys))
            item = {"fit_nao": xs, "fit_values": ys, "slope": float(slope), "intercept": float(intercept),
                    "target_fit": fit(target_nao), "target_prediction": margin * fit(target_nao)}
            if holdout in rows:
                actual = max(rows[holdout]["results"][t_index][k] for k in key)
                item["holdout"] = {"system": holdout, "nao": rows[holdout]["nao"], "predicted": fit(rows[holdout]["nao"]),
                                   "measured": actual}
            entry[metric] = item
        entry["stored_fraction_proxies"] = {s: rows[s]["results"][t_index]["stored_fraction"] for s in rows}
        out[f"{tau:g}"] = entry
    return out


# ----------------------------------------------------------------------------- systems
def water_subset_case(xyz: Path, molecules: int, basis="cc-pvtz") -> dict:
    """First ``molecules`` waters of a cluster xyz (proxies share the target's lattice)."""
    lines = Path(xyz).read_text().splitlines()
    atoms = [line.split() for line in lines[2:2 + int(lines[0])]]
    if len(atoms) < 3 * molecules:
        raise ValueError(f"{xyz} has fewer than {molecules} molecules")
    chosen = atoms[:3 * molecules]
    if [row[0] for row in chosen] != ["O", "H", "H"] * molecules:
        raise ValueError("expected O H H ordering")
    return {"id": f"water{molecules}-{basis.replace('-', '')}-df", "basis": basis,
            "atom": "; ".join(f"{row[0]} {row[1]} {row[2]} {row[3]}" for row in chosen)}


def prepare(cases, root: Path, threads: int, memory_mb: float = 64000, timeout_s: float = 7200) -> list:
    from ..generation import science
    prepared = []
    for case in cases:
        manifest = root / "references" / f"{case['id']}.manifest.json"
        if manifest.is_file():
            prepared.append(json.loads(manifest.read_text()))
            continue
        prepared.append(science.prepare_case(case, "df", root / "inputs", root / "references",
                                             memory_limit_mb=memory_mb, timeout_s=timeout_s, threads=threads))
    return prepared


def profile_best(candidate: Path, problem: Path, output: Path, python: str, options: dict, repeat: int) -> dict:
    from .pipeline import run_profiler
    best = None
    for index in range(repeat):
        report = run_profiler(candidate, problem, output / f"run{index}", python=python, options=options)
        if best is None or report["solve_seconds"] < best["solve_seconds"]:
            best = report
    return best


COMPONENT_OF = {"jk_occupied": "fock", "jk_occupied32": "fock", "fock_matrix": "fock",
                "single_precision_tensor": "fock", "release_single_precision": "fock",
                "sad_guess": "sad", "_sad_atomic_blocks": "sad", "_atom_slices": "sad",
                "_fractional_occupations": "sad"}
PREDICTED_GROUP = {"fock_fp32": "fock", "fock_fp64": "fock", "sad": "sad"}


def measured_groups(report: dict) -> dict:
    groups = defaultdict(float)
    for row in report["blocks"]:
        if row["kind"] != "candidate":
            continue
        groups[COMPONENT_OF.get(row["name"], "other")] += row["exclusive_s"]
    return dict(groups)


def predicted_groups(prediction: dict) -> dict:
    groups = defaultdict(float)
    for component, seconds in prediction["components"].items():
        groups[PREDICTED_GROUP.get(component, "other")] += seconds
    return dict(groups)


def pilot(target_xyz: Path, proxies, target_molecules: int, candidate: Path, output: Path, *,
          python: str, threads: int, repeat: int, prepare_threads: int, options: dict) -> dict:
    """Predict the target's solve() time from proxies only, then measure the target (held out)."""
    output.mkdir(parents=True, exist_ok=True)
    cases = [water_subset_case(target_xyz, k) for k in list(proxies) + [target_molecules]]
    prepared = prepare(cases, output / "problems", prepare_threads)
    from .profiler import _load_worker
    worker = _load_worker()
    systems = []
    for case, record in zip(cases, prepared):
        problem = worker.load_problem(record["problem_path"])
        systems.append({"id": case["id"], "problem": record["problem_path"], "dims": dims_from_problem(problem)})
        del problem
    proxy_systems, target = systems[:-1], systems[-1]
    # 1) proxies: measured solve() and SCF schedule
    for system in proxy_systems:
        report = profile_best(candidate, Path(system["problem"]), output / "profiles" / system["id"],
                              python, options, repeat)
        system.update(measured_s=report["solve_seconds"], schedule=schedule_from_profile(report),
                      measured_groups=measured_groups(report), energy=report["energy"])
    # 2) target schedule from the largest proxy that runs the same precision path
    same_path = [s for s in proxy_systems if (s["dims"]["nao"] >= MIXED_NAO_MIN) == (target["dims"]["nao"] >= MIXED_NAO_MIN)]
    source = (same_path or proxy_systems)[-1]
    target["schedule"] = dict(source["schedule"])
    target["schedule_source"] = source["id"]
    # 3) workloads, microbenchmarks
    for system in systems:
        system["calls"] = scf_calls(system["dims"], system["schedule"])
    entries = unique_entries(*(s["calls"] for s in systems))
    bench = run_microbench(entries, python, threads, output / "microbench")
    times = table(bench)
    for system in proxy_systems:
        system["raw"] = predict(system["calls"], times)["raw_seconds"]
    c = sum(s["measured_s"] for s in proxy_systems) / sum(s["raw"] for s in proxy_systems)
    for system in systems:
        system["prediction"] = predict(system["calls"], times, c)
    # 4) proxy-fitted power law (baseline)
    a, b = fit_power_law([s["dims"]["nao"] for s in proxy_systems], [s["measured_s"] for s in proxy_systems])
    power = a * target["dims"]["nao"] ** b
    # 5) held-out target measurement
    report = profile_best(candidate, Path(target["problem"]), output / "profiles" / target["id"], python, options, repeat)
    target.update(measured_s=report["solve_seconds"], measured_schedule=schedule_from_profile(report),
                  measured_groups=measured_groups(report), energy=report["energy"])
    measured_raw = predict(scf_calls(target["dims"], target["measured_schedule"]), times, c)  # if the schedule were known
    result = {
        "schema": SCHEMA + ":pilot", "candidate": str(candidate), "threads": threads,
        "c": c, "power_law": {"a": a, "b": b, "prediction_s": power,
                              "error": power / target["measured_s"] - 1.0},
        "target": {"id": target["id"], "dims": {k: v for k, v in target["dims"].items() if k != "atom_nao" and k != "atom_z"},
                   "predicted_s": target["prediction"]["seconds"],
                   "measured_s": target["measured_s"],
                   "error": target["prediction"]["seconds"] / target["measured_s"] - 1.0,
                   "schedule_used": target["schedule"], "schedule_source": target["schedule_source"],
                   "schedule_measured": target["measured_schedule"],
                   "predicted_with_measured_schedule_s": measured_raw["seconds"],
                   "predicted_groups": predicted_groups(target["prediction"]),
                   "measured_groups": target["measured_groups"],
                   "predicted_components": target["prediction"]["components"]},
        "proxies": [{"id": s["id"], "nao": s["dims"]["nao"], "naux": s["dims"]["naux"], "measured_s": s["measured_s"],
                     "predicted_s": s["prediction"]["seconds"], "schedule": s["schedule"],
                     "measured_groups": s["measured_groups"], "predicted_groups": predicted_groups(s["prediction"])}
                    for s in proxy_systems],
        "microbench": {"entries": len(entries), "wall_seconds": bench["wall_seconds"]},
    }
    for system in systems:
        (output / f"calls_{system['id']}.json").write_text(json.dumps(system["calls"].to_json()) + "\n")
    (output / "pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def foresee_water64(count_path: Path, error_paths, proxy_runs, output: Path, *, python: str, threads: int,
                    proxy_threads: int, memory_budget_bytes: int, epsilon: float, tolerances: dict,
                    margin: float = 10.0) -> dict:
    """Strategy space x (Delta_hat, M_hat, T_hat) for water64/cc-pVTZ DF on the target hardware;
    Pareto frontier and the selected strategy. No water64 SCF is run."""
    output.mkdir(parents=True, exist_ok=True)
    count = json.loads(Path(count_path).read_text())
    errors = []
    for path in error_paths:
        errors += json.loads(Path(path).read_text())
    n, naux, natm = count["nao"], count["naux"], count["natm"]
    zs = [8, 1, 1] * (natm // 3)
    sizes = [30, 14, 14] * (natm // 3)
    d = {"nao": n, "naux": naux, "nocc": 320, "atom_nao": sizes, "atom_z": zs}
    sad_width = sum(sad_orbitals(z) for z in zs)
    taus = [f"{t:g}" for t in errors[0]["taus"]]
    model = error_model(errors, ["../water8.xyz:4", "../water8.xyz:8", "../water16.xyz:16"],
                        "../water32.xyz:32", n, margin)
    # ---- schedule and overhead constant from the proxy acceptance runs (panel program, float64)
    proxies = []
    for run in proxy_runs:
        result = json.loads(Path(run).read_text())
        prepared = result["prepared"]
        stages = {s["name"]: s["elapsed_seconds"] for s in result["execution"]["stages"]}
        with np.load(result["execution"]["output_path"], allow_pickle=False) as out:
            cycles = len(json.loads(str(out["history_json"].item())))
        widths = prepared["panel_index"]["widths"]
        nmol = len(widths) // 3
        proxies.append({"id": prepared["id"], "nao": prepared["identity"]["nao"], "naux": prepared["identity"]["naux"],
                        "panels": [(s, w) for s, w in zip([30, 14, 14] * nmol, widths)],
                        "solve_s": stages["hf.solve"], "trial_jk_s": stages["hf.jk0"] + stages["hf.jk1"] + stages["hf.jksum"],
                        "cycles": cycles, "nocc": prepared["identity"]["nelectron"] // 2,
                        "atom_nao": [30, 14, 14] * nmol, "atom_z": [8, 1, 1] * nmol})
    schedule = {"cycles": max(p["cycles"] for p in proxies), "fp32_builds": 0, "diis_space": 8}
    mixed_schedule = {"cycles": schedule["cycles"], "fp32_builds": 8, "diis_space": 8}
    # ---- workloads
    target_calls = {}
    for tau in taus:
        panels = water_lattice_panels(count, tau)
        for precision, sched in (("fp64", schedule), ("mixed", mixed_schedule)):
            calls = scf_calls(d, sched, storage="panels", panels=panels)
            target_calls[("panels", tau, precision)] = (calls, panels)
    for precision, sched in (("fp64", schedule), ("mixed", mixed_schedule)):
        target_calls[("dense", "-", precision)] = (scf_calls(d, sched, storage="dense"), None)
    trial = Calls()
    panel_trial_jk_calls(trial, water_lattice_panels(count, "1e-12"), naux, n)
    proxy_calls = []
    for p in proxies:
        dp = {"nao": p["nao"], "naux": p["naux"], "nocc": p["nocc"], "atom_nao": p["atom_nao"], "atom_z": p["atom_z"]}
        c_solve = scf_calls(dp, {"cycles": p["cycles"], "fp32_builds": 0, "diis_space": 8}, storage="panels",
                            panels=p["panels"])
        proxy_calls.append(c_solve)
    # ---- microbenchmarks (target threads for water64 shapes, proxy threads for proxy shapes)
    bench_t = run_microbench(unique_entries(*(c for c, _ in target_calls.values()), trial), python, threads,
                             output / f"microbench_t{threads}")
    bench_p = run_microbench(unique_entries(*proxy_calls), python, proxy_threads, output / f"microbench_t{proxy_threads}")
    times_t, times_p = table(bench_t), table(bench_p)
    raw_p = [predict(c, times_p)["raw_seconds"] for c in proxy_calls]
    c_fit = sum(p["solve_s"] for p in proxies) / sum(raw_p)
    for p, raw in zip(proxies, raw_p):
        p["predicted_s"] = c_fit * raw
    # ---- strategies
    budget = memory_budget_bytes
    strategies = []
    for (storage, tau, precision), (calls, panels) in target_calls.items():
        if storage == "dense":
            mem = dense_memory(d, precision == "mixed")
            err = {"trial_jk": 0.0, "ref_fock": 0.0, "ref_energy": 0.0}
        else:
            mem = panel_memory(d, panels, precision == "mixed", sad_width)
            err = {m: model[tau][m]["target_prediction"] for m in ("trial_jk", "ref_fock", "ref_energy")}
        pred = predict(calls, times_t, c_fit)
        accuracy_ok = (err["trial_jk"] <= tolerances["jk_max_abs"] and err["ref_fock"] <= tolerances["density_max_abs"]
                       and err["ref_energy"] <= min(epsilon, tolerances["energy_max_abs"]))
        strategies.append({"storage": storage, "tau": tau, "precision": precision, "k": "occupied",
                           "predicted_solve_s": pred["seconds"], "components": pred["components"],
                           "memory": mem, "memory_ok": mem["total"] <= budget,
                           "errors": err, "accuracy_ok": accuracy_ok,
                           "feasible": mem["total"] <= budget and accuracy_ok})
    feasible = [s for s in strategies if s["feasible"]]
    selected = min(feasible, key=lambda s: s["predicted_solve_s"]) if feasible else None
    # Pareto frontier over (error bound, time) among memory-feasible strategies
    mem_ok = sorted([s for s in strategies if s["memory_ok"]],
                    key=lambda s: (s["predicted_solve_s"], max(s["errors"]["trial_jk"], s["errors"]["ref_fock"])))
    frontier, best_err = [], math.inf
    for s in mem_ok:
        e = max(s["errors"]["trial_jk"], s["errors"]["ref_fock"])
        if e < best_err:
            frontier.append({k: s[k] for k in ("storage", "tau", "precision", "predicted_solve_s")} | {"error_bound": e})
            best_err = e
    trial_pred = predict(trial, times_t, c_fit)
    result = {"schema": SCHEMA + ":water64", "target": {"nao": n, "naux": naux, "nocc": 320, "natm": natm},
              "hardware": {"threads": threads, "memory_budget_bytes": budget}, "epsilon": epsilon,
              "gate_tolerances": {k: tolerances[k] for k in ("energy_max_abs", "jk_max_abs", "density_max_abs")},
              "margin": margin, "schedule": schedule, "c": c_fit, "proxies": [{k: v for k, v in p.items() if k not in
                                                                               ("panels", "atom_nao", "atom_z")} for p in proxies],
              "error_model": model, "strategies": strategies, "pareto": frontier, "selected": selected,
              "trial_jk_prediction_s": trial_pred["seconds"],
              "microbench_wall_s": {"target": bench_t["wall_seconds"], "proxy": bench_p["wall_seconds"]}}
    (output / "foresight_water64.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    return result


# ----------------------------------------------------------------------------- CLI
def _cmd_microbench(args):
    request = json.loads(Path(args.request).read_text())
    results = microbench([(p, tuple(s)) for p, s in request["entries"]], repeat=request.get("repeat", 3))
    Path(args.output).write_text(json.dumps({"schema": SCHEMA + ":microbench", "numpy": np.__version__,
                                             "threads_env": {k: os.environ.get(k) for k in
                                                             ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                                             "results": results}, indent=2) + "\n")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("_microbench", help="(internal) run a microbenchmark request in this process")
    p.add_argument("--request", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("pilot", help="Predict a water cluster's solve() time from smaller proxies, then measure it")
    p.add_argument("--target-xyz", type=Path, required=True)
    p.add_argument("--proxies", default="1,2,3,4,5,6")
    p.add_argument("--target-molecules", type=int, default=8)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--python", default=sys.executable, help="interpreter for candidate profiles and microbenchmarks")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--prepare-threads", type=int, default=8)
    p = sub.add_parser("water64", help="Strategy foresight (Delta_hat, M_hat, T_hat, Pareto) for water64/cc-pVTZ DF")
    p.add_argument("--count", type=Path, required=True)
    p.add_argument("--errors", type=Path, nargs="+", required=True)
    p.add_argument("--proxy-runs", type=Path, nargs="+", required=True, help="large_target result.json of proxies")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--proxy-threads", type=int, default=40)
    p.add_argument("--memory-gib", type=float, default=256)
    p.add_argument("--epsilon", type=float, default=1e-4)
    p.add_argument("--margin", type=float, default=10.0)
    args = parser.parse_args(argv)
    if args.command == "_microbench":
        return _cmd_microbench(args)
    if args.command == "water64":
        from ..generation import single
        tolerances = json.loads(Path(single.DEFAULT_TASK).read_text())["tolerances"]
        result = foresee_water64(args.count, args.errors, args.proxy_runs, args.output, python=args.python,
                                 threads=args.threads, proxy_threads=args.proxy_threads,
                                 memory_budget_bytes=int(args.memory_gib * 2**30), epsilon=args.epsilon,
                                 tolerances=tolerances, margin=args.margin)
        print(json.dumps({"selected": result["selected"] and {k: result["selected"][k] for k in
                                                              ("storage", "tau", "precision", "predicted_solve_s")},
                          "pareto": result["pareto"], "c": result["c"]}, indent=1, default=str))
        return 0
    if args.command == "pilot":
        from .pipeline import load_plan, solver_options
        result = pilot(args.target_xyz, [int(k) for k in args.proxies.split(",")], args.target_molecules,
                       args.candidate.resolve(), args.output, python=args.python, threads=args.threads,
                       repeat=args.repeat, prepare_threads=args.prepare_threads,
                       options=solver_options(load_plan()))
        print(json.dumps({k: result[k] for k in ("c", "power_law", "target")}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
