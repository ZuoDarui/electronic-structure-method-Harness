"""Stage 2 (operator level) tooling for the DF-panel J/K operators of the large-target program.

breakdown  time the sub-steps of the current panel_jk_occupied on real inputs (where the time goes)
snapshot   record real inputs of panel_jk_occupied / panel_jk_density: full SCF calls on proxies,
           or (large targets) the SAD factor, the converged reference orbitals and the trial densities
bench      replay snapshots through the previous and the new program's operator: outputs must agree
           to FP64 rounding (plan.json stage2.operator_level.fp64_bench_tolerance), and time both

Panels are read with large_problem.load_panels (trusted, read-only memory maps).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

FRAMEWORK = Path(__file__).resolve().parents[2]


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_problem(directory: Path) -> dict:
    """Panel problem as the candidate sees it (same dict layout as worker.load_problem)."""
    from .large_problem import load_panels
    with np.load(Path(directory) / "header.npz", allow_pickle=False) as header:
        problem = {k: header[k].copy() for k in header.files if k != "metadata_json"}
        problem["metadata"] = json.loads(str(header["metadata_json"].item()))
    problem["enuc"] = float(problem["enuc"])
    problem["nelectron"] = int(problem["nelectron"])
    panels = load_panels(Path(directory) / "panels")
    problem["df_panels"] = {k: panels[k] for k in ("naux", "atom_rows", "cols", "blocks")}
    return problem


# ----------------------------------------------------------------------------- breakdown
def breakdown(problem: dict, c_occ: np.ndarray, density: np.ndarray) -> dict:
    """The v3 panel_jk_occupied, step by step."""
    panels = problem["df_panels"]
    naux = panels["naux"]
    n, ncol = c_occ.shape
    t = {"half_gemm": 0.0, "transpose_copy": 0.0, "coulomb_rho": 0.0, "coulomb_j": 0.0, "k_gemm": 0.0}
    h = np.empty((n, naux, ncol))
    for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
        na = a1 - a0
        t0 = time.perf_counter()
        half = block.reshape(naux * na, cols.size) @ c_occ[cols]
        t1 = time.perf_counter()
        h[a0:a1] = half.reshape(naux, na, ncol).transpose(1, 0, 2)
        t2 = time.perf_counter()
        t["half_gemm"] += t1 - t0
        t["transpose_copy"] += t2 - t1
    t0 = time.perf_counter()
    rho = np.zeros(naux)
    for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
        rho += block.reshape(naux, -1) @ density[a0:a1][:, cols].reshape(-1)
    t1 = time.perf_counter()
    j = np.zeros((n, n))
    for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
        j[a0:a1, cols] += (rho @ block.reshape(naux, -1)).reshape(a1 - a0, cols.size)
    t2 = time.perf_counter()
    flat = h.reshape(n, naux * ncol)
    k = 2.0 * (flat @ flat.T)
    t3 = time.perf_counter()
    t.update(coulomb_rho=t1 - t0, coulomb_j=t2 - t1, k_gemm=t3 - t2)
    t["total"] = sum(v for key, v in t.items())
    return t


def breakdown_v4(problem: dict, c_occ: np.ndarray) -> dict:
    """The v4 panel_jk_occupied, step by step (row GEMMs into H, charges from H rows, J pass, syrk)."""
    from scipy.linalg import blas
    panels = problem["df_panels"]
    naux = panels["naux"]
    n, ncol = c_occ.shape
    t = {"row_gemm": 0.0, "rho_gemv": 0.0, "coulomb_j": 0.0, "k_syrk": 0.0, "k_symmetrize": 0.0}
    h = np.empty((n, naux, ncol))
    rho = np.zeros(naux)
    for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
        cc = c_occ[cols]
        for a in range(a1 - a0):
            row = h[a0 + a]
            t0 = time.perf_counter()
            np.matmul(block[:, a, :], cc, out=row)
            t1 = time.perf_counter()
            rho += row @ c_occ[a0 + a]
            t2 = time.perf_counter()
            t["row_gemm"] += t1 - t0
            t["rho_gemv"] += t2 - t1
    t0 = time.perf_counter()
    j = np.zeros((n, n))
    for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
        j[a0:a1, cols] += (2.0 * rho @ block.reshape(naux, -1)).reshape(a1 - a0, cols.size)
    t1 = time.perf_counter()
    upper = blas.dsyrk(1.0, h.reshape(n, naux * ncol).T, trans=1)
    t2 = time.perf_counter()
    k = 2.0 * (np.triu(upper) + np.triu(upper, 1).T)
    t3 = time.perf_counter()
    t.update(coulomb_j=t1 - t0, k_syrk=t2 - t1, k_symmetrize=t3 - t2)
    t["total"] = sum(v for key, v in t.items())
    return t


# ----------------------------------------------------------------------------- snapshots
def _scf_snapshots(program: Path, problem: dict, options: dict, out: Path, keep=(1, 2, 3)) -> list:
    module = _module(program, "hf_panel_snapshot")
    saved, counter = [], {"panel_jk_occupied": 0}
    original = module.panel_jk_occupied

    def wrapped(panels, density, c_occ):
        counter["panel_jk_occupied"] += 1
        index = counter["panel_jk_occupied"]
        result = original(panels, density, c_occ)
        record = {"function": "panel_jk_occupied", "call": index, "density": np.array(density), "c_occ": np.array(c_occ)}
        if index in keep:
            saved.append(record)
        wrapped.last = record
        return result
    wrapped.last = None
    module.panel_jk_occupied = wrapped
    result = module.solve(problem, options, "numpy")
    if wrapped.last is not None and wrapped.last["call"] not in keep:
        saved.append(wrapped.last)
    files = []
    for record in saved:
        name = f"{record['function']}.call{record['call']:04d}.npz"
        np.savez(out / name, density=record["density"], c_occ=record["c_occ"])
        files.append({"function": record["function"], "call": record["call"], "file": name})
    return files, {"scf_cycles": len(result["history"]), "energy": float(result["energy"])}


def snapshot(program: Path, problem_dir: Path, out: Path, *, mode: str, raw_reference: Path | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    problem = load_problem(problem_dir)
    task = json.loads((FRAMEWORK / "harness/generation/rhf_small_accuracy.json").read_text())
    options = {**task["solver"], "memory_limit_mb": 262144}
    files = []
    info = {}
    trial = problem["trial_densities"]
    for name, d in (("trial0", trial[0]), ("trial1", trial[1]), ("trialsum", trial[0] + trial[1])):
        np.savez(out / f"panel_jk_density.{name}.npz", density=d)
        files.append({"function": "panel_jk_density", "call": name, "file": f"panel_jk_density.{name}.npz"})
    if mode == "scf":
        scf_files, info = _scf_snapshots(program, problem, options, out)
        files += scf_files
    else:                                          # large target: SAD factor + converged reference orbitals
        module = _module(program, "hf_panel_snapshot")
        atoms = module._atom_slices(problem)
        sad_density, sad_factor = module._sad_atomic_blocks(problem["df_panels"], problem["hcore"],
                                                            problem["overlap"], atoms, module.SAD_CYCLES)
        np.savez(out / "panel_jk_occupied.sad.npz", density=sad_density, c_occ=sad_factor)
        files.append({"function": "panel_jk_occupied", "call": "sad", "file": "panel_jk_occupied.sad.npz"})
        with np.load(raw_reference, allow_pickle=False) as ref:
            nocc = int(problem["nelectron"]) // 2
            c = ref["mo_coeff"][:, :nocc].copy()
        np.savez(out / "panel_jk_occupied.converged.npz", density=2.0 * c @ c.T, c_occ=c)
        files.append({"function": "panel_jk_occupied", "call": "converged", "file": "panel_jk_occupied.converged.npz"})
    manifest = {"schema": "hf.panel-snapshot/1", "program": str(program), "problem_dir": str(problem_dir),
                "mode": mode, "snapshots": files, **info}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# ----------------------------------------------------------------------------- bench
def bench(original: Path, replacement: Path, snapshot_dirs, out: Path, *, atol: float, rtol: float,
          repeat: int = 1, functions=("panel_jk_occupied", "panel_jk_density")) -> dict:
    old, new = _module(original, "hf_panel_old"), _module(replacement, "hf_panel_new")
    rows = []
    for directory in snapshot_dirs:
        manifest = json.loads((Path(directory) / "manifest.json").read_text())
        problem = load_problem(Path(manifest["problem_dir"]))
        panels = problem["df_panels"]
        for item in manifest["snapshots"]:
            if item["function"] not in functions:
                continue
            with np.load(Path(directory) / item["file"], allow_pickle=False) as data:
                args = (data["density"].copy(),) if item["function"] == "panel_jk_density" else \
                       (data["density"].copy(), data["c_occ"].copy())
            timing = {}
            outputs = {}
            for label, module in (("original", old), ("replacement", new)):
                best = None
                for _ in range(repeat):
                    t0 = time.perf_counter()
                    result = getattr(module, item["function"])(panels, *args)
                    elapsed = time.perf_counter() - t0
                    best = elapsed if best is None else min(best, elapsed)
                timing[label] = best
                outputs[label] = result
                module._PANEL_SCRATCH.clear()
            errors, passed = {}, True
            for index, name in enumerate(("j", "k")):
                a, b = outputs["original"][index], outputs["replacement"][index]
                diff = float(np.abs(a - b).max())
                bound = atol + rtol * float(np.abs(a).max())
                errors[name] = {"max_abs_diff": diff, "bound": bound}
                passed &= diff <= bound
            rows.append({"problem": manifest["problem_dir"], "function": item["function"], "call": item["call"],
                         "original_s": timing["original"], "replacement_s": timing["replacement"],
                         "speedup": timing["original"] / timing["replacement"], "errors": errors, "passed": bool(passed)})
            print(json.dumps(rows[-1]), flush=True)
    result = {"schema": "hf.panel-bench/1", "original": str(original), "replacement": str(replacement),
              "tolerance": {"atol": atol, "rtol": rtol}, "rows": rows, "passed": all(r["passed"] for r in rows),
              "aggregate_speedup": {f: (sum(r["original_s"] for r in rows if r["function"] == f) /
                                        max(1e-12, sum(r["replacement_s"] for r in rows if r["function"] == f)))
                                    for f in functions if any(r["function"] == f for r in rows)}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("breakdown"); p.add_argument("--problem-dir", type=Path, required=True)
    p.add_argument("--raw-reference", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("snapshot"); p.add_argument("--program", type=Path, required=True)
    p.add_argument("--problem-dir", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("scf", "target"), default="scf"); p.add_argument("--raw-reference", type=Path)
    p = sub.add_parser("bench"); p.add_argument("--original", type=Path, required=True)
    p.add_argument("--replacement", type=Path, required=True); p.add_argument("--snapshots", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--functions", default="panel_jk_occupied,panel_jk_density")
    args = parser.parse_args(argv)
    if args.command == "breakdown":
        problem = load_problem(args.problem_dir)
        nocc = int(problem["nelectron"]) // 2
        with np.load(args.raw_reference, allow_pickle=False) as ref:
            c = ref["mo_coeff"][:, :nocc].copy()
        d = 2.0 * c @ c.T
        result = {"threads": os.environ.get("OMP_NUM_THREADS"),
                  "v3": [breakdown(problem, c, d) for _ in range(2)],
                  "v4": [breakdown_v4(problem, c) for _ in range(2)]}
        args.output.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
        return 0
    if args.command == "snapshot":
        manifest = snapshot(args.program.resolve(), args.problem_dir, args.output, mode=args.mode,
                            raw_reference=args.raw_reference)
        print(json.dumps({k: manifest.get(k) for k in ("mode", "scf_cycles", "energy")} | {"files": len(manifest["snapshots"])}))
        return 0
    if args.command == "bench":
        plan = json.loads((FRAMEWORK / "harness/optimize/plan.json").read_text())
        tol = plan["stage2"]["operator_level"]["fp64_bench_tolerance"]
        result = bench(args.original.resolve(), args.replacement.resolve(), args.snapshots, args.output,
                       atol=tol["atol"], rtol=tol["rtol"], repeat=args.repeat,
                       functions=tuple(f for f in args.functions.split(",") if f))
        print(json.dumps({k: result[k] for k in ("passed", "aggregate_speedup")}, indent=1))
        return 0 if result["passed"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
