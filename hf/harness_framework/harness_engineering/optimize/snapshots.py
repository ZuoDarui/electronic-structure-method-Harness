"""Replay recorded sub-block snapshots against a replacement implementation.

For every snapshot of function NAME (recorded by ``profiler.py --snapshot``),
the original program's NAME and the replacement's NAME (or ``--impl-name``)
are called on identical inputs in this single-threaded process. The
replacement must reproduce the recorded output within tolerance; both are
timed (best of ``--repeat``) and their traced peak allocation is measured.

Snapshots may come from several problems (small molecules, water clusters,
early/late SCF iterations); pass several snapshot directories to aggregate.
A sub-block replacement is only a candidate for integration: the integrated
program must still pass the full accuracy gate end to end.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

SCHEMA = "hf.subblock-bench/1"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_worker():
    return _load_module(Path(__file__).resolve().parents[1] / "generation" / "worker.py", "hf_trusted_worker")


def decode(value, arrays, problem):
    if isinstance(value, dict):
        if "$problem" in value:
            return problem if value["$problem"] is None else problem[value["$problem"]]
        if "$array" in value:
            array = arrays[value["$array"]]
            return array
        if "$tuple" in value:
            return tuple(decode(v, arrays, problem) for v in value["$tuple"])
        if "$dict" in value:
            return {k: decode(v, arrays, problem) for k, v in value["$dict"].items()}
    if isinstance(value, list):
        return [decode(v, arrays, problem) for v in value]
    return value


def max_difference(reference, actual, path="output"):
    """Largest absolute and reference-scaled difference; raises on structural mismatch."""
    if isinstance(reference, np.ndarray) or isinstance(actual, np.ndarray):
        reference, actual = np.asarray(reference), np.asarray(actual)
        if reference.shape != actual.shape:
            raise ValueError(f"{path}: shape {actual.shape} != {reference.shape}")
        if reference.size == 0:
            return 0.0, 0.0
        diff = float(np.max(np.abs(actual.astype(np.float64) - reference.astype(np.float64))))
        return diff, float(np.max(np.abs(reference)))
    if isinstance(reference, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(reference) != len(actual):
            raise ValueError(f"{path}: sequence length differs")
        pairs = [max_difference(r, a, f"{path}[{i}]") for i, (r, a) in enumerate(zip(reference, actual))]
        return (max((p[0] for p in pairs), default=0.0), max((p[1] for p in pairs), default=0.0))
    if isinstance(reference, dict):
        if not isinstance(actual, dict) or set(reference) != set(actual):
            raise ValueError(f"{path}: dict keys differ")
        pairs = [max_difference(reference[k], actual[k], f"{path}.{k}") for k in reference]
        return (max((p[0] for p in pairs), default=0.0), max((p[1] for p in pairs), default=0.0))
    if isinstance(reference, bool) or reference is None or isinstance(reference, str):
        if reference != actual:
            raise ValueError(f"{path}: {actual!r} != {reference!r}")
        return 0.0, 0.0
    if isinstance(reference, (int, float)):
        return abs(float(actual) - float(reference)), abs(float(reference))
    raise ValueError(f"{path}: cannot compare {type(reference).__name__}")


def _fresh(value, problem):
    # Fresh copies so in-place mutation by one call cannot leak into the next; the
    # read-only problem (and e.g. its DF tensor) is shared, never copied.
    memo = {id(problem): problem}
    memo.update({id(v): v for v in problem.values()})
    return copy.deepcopy(value, memo)


def _measure(function, args, kwargs, repeat, problem):
    times = []
    result = None
    for _ in range(repeat):
        a, k = _fresh(args, problem), _fresh(kwargs, problem)
        t0 = time.perf_counter()
        result = function(*a, **k)
        times.append(time.perf_counter() - t0)
    a, k = _fresh(args, problem), _fresh(kwargs, problem)
    tracemalloc.start()
    try:
        function(*a, **k)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return min(times), peak, result


def _select(value, indices):
    if indices is None:
        return value
    if not isinstance(value, (tuple, list)):
        raise ValueError("--compare-outputs needs a tuple/list output")
    return tuple(value[i] for i in indices)


def bench(snapshot_dirs, original: Path, replacement: Path, name: str, impl_name: str | None = None, *,
          atol=1e-10, rtol=1e-12, repeat=3, compare_outputs=None) -> dict:
    """compare_outputs: indices of a tuple output to compare (e.g. a density but not a
    gauge-dependent factor of it); None compares the whole output."""
    worker = _load_worker()
    original_module = _load_module(original, "hf_original_solution")
    replacement_module = _load_module(replacement, "hf_replacement_solution")
    original_fn = getattr(original_module, name)
    replacement_fn = getattr(replacement_module, impl_name or name)
    rows = []
    problems = {}
    for directory in map(Path, snapshot_dirs):
        manifest = json.loads((directory / "manifest.json").read_text())
        problem_path = manifest["problem_path"]
        if problem_path not in problems:
            problems.clear()  # keep one large problem resident at a time
            problems[problem_path] = worker.load_problem(problem_path)
        problem = problems[problem_path]
        for entry in manifest["snapshots"]:
            if entry["name"] != name:
                continue
            meta = json.loads((directory / entry["file"]).read_text())
            with np.load(directory / meta["arrays_file"], allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            args = decode(meta["inputs"]["args"], arrays, problem)
            kwargs = decode(meta["inputs"]["kwargs"], arrays, problem)
            expected = decode(meta["output"], arrays, problem)
            t_orig, peak_orig, _ = _measure(original_fn, args, kwargs, repeat, problem)
            label = directory.parent.name if directory.name == "snapshots" else directory.name
            row = {"snapshot": f"{label}/{entry['file']}", "problem": Path(problem_path).name,
                   "nao": int(problem["overlap"].shape[0]), "call": meta["call"],
                   "original_s": t_orig, "original_peak_bytes": peak_orig}
            try:
                t_new, peak_new, actual = _measure(replacement_fn, args, kwargs, repeat, problem)
                diff, scale = max_difference(_select(expected, compare_outputs), _select(actual, compare_outputs))
                ok = math.isfinite(diff) and diff <= atol + rtol * scale
                row.update(replacement_s=t_new, replacement_peak_bytes=peak_new, max_abs_diff=diff,
                           reference_scale=scale, passed=ok, speedup=t_orig / t_new if t_new > 0 else None,
                           reasons=[] if ok else [f"max |diff| {diff:.3e} > {atol:g} + {rtol:g}*{scale:.3e}"])
            except Exception as exc:  # a broken replacement is a failed snapshot, not a crash
                row.update(passed=False, reasons=[f"{type(exc).__name__}: {exc}"])
            rows.append(row)
    if not rows:
        raise ValueError(f"no snapshots of {name!r} found")
    passed = all(r["passed"] for r in rows)
    total_orig = sum(r["original_s"] for r in rows)
    total_new = sum(r.get("replacement_s", math.nan) for r in rows)
    return {"schema": SCHEMA, "function": name, "replacement_function": impl_name or name,
            "original": str(original), "replacement": str(replacement), "tolerance": {"atol": atol, "rtol": rtol},
            "original_sha256": hashlib.sha256(Path(original).read_bytes()).hexdigest(),
            "replacement_sha256": hashlib.sha256(Path(replacement).read_bytes()).hexdigest(),
            "compared_outputs": "all" if compare_outputs is None else list(compare_outputs),
            "repeat": repeat, "threads": os.environ.get("OMP_NUM_THREADS"), "snapshots": len(rows),
            "passed": passed, "total_original_s": total_orig, "total_replacement_s": total_new,
            "aggregate_speedup": total_orig / total_new if passed and total_new > 0 else None,
            "max_peak_ratio": max((r.get("replacement_peak_bytes", 0) / max(r["original_peak_bytes"], 1))
                                  for r in rows) if passed else None,
            "rows": rows}


def render(result: dict) -> str:
    lines = [f"# Sub-block bench: `{result['function']}`", "",
             f"Passed: **{result['passed']}** on {result['snapshots']} snapshots; aggregate speedup "
             f"{result['aggregate_speedup'] and format(result['aggregate_speedup'], '.2f')}x", "",
             "| snapshot | nao | call | original s | new s | speedup | peak orig MB | peak new MB | max diff | ok |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in result["rows"]:
        lines.append(f"| {r['snapshot']} | {r['nao']} | {r['call']} | {r['original_s']:.4f} | "
                     f"{r.get('replacement_s', float('nan')):.4f} | {r.get('speedup') or float('nan'):.2f} | "
                     f"{r['original_peak_bytes'] / 1e6:.1f} | {r.get('replacement_peak_bytes', 0) / 1e6:.1f} | "
                     f"{r.get('max_abs_diff', float('nan')):.2e} | {r['passed']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshots", type=Path, nargs="+", required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, required=True)
    parser.add_argument("--function", required=True)
    parser.add_argument("--impl-name", default=None)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--compare-outputs", default=None, help="Comma list of tuple-output indices to compare")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    indices = None if args.compare_outputs is None else [int(i) for i in args.compare_outputs.split(",")]
    result = bench(args.snapshots, args.original, args.replacement, args.function, args.impl_name,
                   atol=args.atol, rtol=args.rtol, repeat=args.repeat, compare_outputs=indices)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "bench.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")
    (args.output / "bench.md").write_text(render(result))
    print(json.dumps({k: result[k] for k in ("function", "passed", "snapshots", "aggregate_speedup")}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
