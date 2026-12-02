"""End-to-end sub-block profiler and snapshot recorder for a candidate RHF program.

Runs as a standalone trusted process (``python -I profiler.py ...``) with all
BLAS/OpenMP pools pinned to one thread. It loads the public problem exactly as
the acceptance worker does, then wraps every top-level function of the
candidate module (internal calls resolve module globals at call time, so they
go through the wrappers) and, optionally, selected NumPy routines.

For each sub-block it records call count, inclusive and exclusive wall time,
and (in ``--memory`` mode, a separate run so tracing does not distort timing)
the peak traced allocation above the level at entry. Shares are reported
relative to the whole ``solve`` call.

``--snapshot NAME`` stores the inputs and outputs of calls to NAME so a
replacement implementation can later be replayed and timed in isolation
(see ``snapshots.py``). Arrays that alias the public problem (e.g. the DF
tensor) are stored as references to the problem file, not copied.
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
import tracemalloc

import numpy as np

SCHEMA = "hf.subblock-profile/1"
SNAPSHOT_SCHEMA = "hf.subblock-snapshot/1"
NUMPY_TARGETS = {
    "numpy.linalg.eigh": (np.linalg, "eigh"),
    "numpy.linalg.eigvalsh": (np.linalg, "eigvalsh"),
    "numpy.linalg.solve": (np.linalg, "solve"),
    "numpy.linalg.lstsq": (np.linalg, "lstsq"),
    "numpy.linalg.norm": (np.linalg, "norm"),
    "numpy.einsum": (np, "einsum"),
    "numpy.tensordot": (np, "tensordot"),
}


def _digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_worker():
    path = Path(__file__).resolve().parents[1] / "generation" / "worker.py"
    spec = importlib.util.spec_from_file_location("hf_trusted_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rss_mb() -> float:
    """Peak resident set of this process image.

    ru_maxrss survives execve on Linux (it would report the controller's peak),
    so prefer VmHWM, which belongs to the current address space.
    """
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / 1024.0 if sys.platform.startswith("linux") else usage / (1024.0 * 1024.0)


class Recorder:
    """Call-stack accounting for wrapped sub-blocks."""

    def __init__(self, memory: bool):
        self.memory = memory
        self.stats: dict[str, dict] = {}
        self.stack: list[dict] = []

    def enter(self, name):
        frame = {"name": name, "start": time.perf_counter(), "child_time": 0.0, "child_peak": 0}
        if self.memory:
            current, peak = tracemalloc.get_traced_memory()
            frame["mem_entry"] = current
            frame["outer_peak"] = peak
            tracemalloc.reset_peak()
        self.stack.append(frame)

    def leave(self):
        frame = self.stack.pop()
        elapsed = time.perf_counter() - frame["start"]
        stat = self.stats.setdefault(frame["name"], {"calls": 0, "inclusive_s": 0.0, "exclusive_s": 0.0,
                                                     "max_call_s": 0.0, "peak_extra_bytes": 0})
        stat["calls"] += 1
        stat["inclusive_s"] += elapsed
        stat["exclusive_s"] += elapsed - frame["child_time"]
        stat["max_call_s"] = max(stat["max_call_s"], elapsed)
        peak_abs = 0
        if self.memory:
            _, measured = tracemalloc.get_traced_memory()
            peak_abs = max(measured, frame["child_peak"])
            stat["peak_extra_bytes"] = max(stat["peak_extra_bytes"], peak_abs - frame["mem_entry"])
        if self.stack:
            parent = self.stack[-1]
            parent["child_time"] += elapsed
            if self.memory:
                # reset_peak() at our entry hid the parent's earlier peak; carry both up.
                parent["child_peak"] = max(parent["child_peak"], peak_abs, frame["outer_peak"])
        return elapsed


class SnapshotWriter:
    def __init__(self, directory: Path, names, problem: dict, problem_path: Path, max_calls: int, budget_mb: float):
        self.directory = directory
        self.names = set(names)
        self.problem = problem
        self.problem_path = problem_path
        self.max_calls = max_calls
        self.budget = budget_mb * 1e6
        self.used = 0
        self.counts: dict[str, int] = {}
        self.saved: list[dict] = []
        self.pending_last: dict[str, dict] = {}
        self.skipped: dict[str, str] = {}
        if self.names:
            directory.mkdir(parents=True, exist_ok=True)
        self._problem_arrays = {key: value for key, value in problem.items() if isinstance(value, np.ndarray)}

    # -- encoding ----------------------------------------------------------
    def _encode(self, value, arrays, path):
        if value is self.problem:
            return {"$problem": None}
        if isinstance(value, np.ndarray):
            for key, array in self._problem_arrays.items():
                if value is array or (value.size and np.may_share_memory(value, array)):
                    if value.shape == array.shape and value.strides == array.strides:
                        return {"$problem": key}
                    raise TypeError(f"{path}: view of problem[{key!r}] with a different layout")
            name = f"a{len(arrays)}"
            arrays[name] = np.array(value, copy=True)
            return {"$array": name}
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, (list, tuple)):
            items = [self._encode(item, arrays, f"{path}[{i}]") for i, item in enumerate(value)]
            return {"$tuple": items} if isinstance(value, tuple) else items
        if isinstance(value, dict) and all(isinstance(k, str) for k in value):
            return {"$dict": {k: self._encode(v, arrays, f"{path}.{k}") for k, v in value.items()}}
        raise TypeError(f"{path}: unsupported type {type(value).__name__}")

    def wants(self, name) -> bool:
        return name in self.names and name not in self.skipped

    def capture_inputs(self, name, args, kwargs):
        index = self.counts.get(name, 0) + 1
        self.counts[name] = index
        arrays = {}
        try:
            encoded = {"args": self._encode(list(args), arrays, "args"),
                       "kwargs": self._encode(dict(kwargs), arrays, "kwargs")}
        except TypeError as exc:
            self.skipped[name] = str(exc)
            return None
        return {"name": name, "call": index, "inputs": encoded, "arrays": arrays}

    def finish_call(self, record, result, elapsed):
        if record is None:
            return
        try:
            record["output"] = self._encode(result, record["arrays"], "output")
        except TypeError as exc:
            self.skipped[record["name"]] = str(exc)
            return
        record["original_seconds"] = elapsed
        index = record["call"]
        # Keep the first calls (start of SCF) densely, then a geometric sample; the last call is kept separately.
        keep = index <= 3 or (index & (index - 1)) == 0
        if keep and sum(1 for s in self.saved if s["name"] == record["name"]) < self.max_calls:
            self._write(record)
        else:
            self.pending_last[record["name"]] = record

    def _write(self, record):
        nbytes = sum(a.nbytes for a in record["arrays"].values())
        if self.used + nbytes > self.budget:
            self.skipped.setdefault(record["name"], "snapshot byte budget exhausted")
            return
        self.used += nbytes
        stem = f"{record['name']}.call{record['call']:04d}"
        np.savez(self.directory / f"{stem}.npz", **record["arrays"])
        meta = {k: v for k, v in record.items() if k != "arrays"}
        meta["arrays_file"] = f"{stem}.npz"
        (self.directory / f"{stem}.json").write_text(json.dumps(meta, allow_nan=False) + "\n")
        self.saved.append({"name": record["name"], "call": record["call"], "file": f"{stem}.json", "bytes": nbytes})

    def close(self):
        for record in self.pending_last.values():
            self._write(record)
        if self.names:
            manifest = {"schema": SNAPSHOT_SCHEMA, "problem_path": str(self.problem_path),
                        "problem_sha256": _digest(self.problem_path), "snapshots": self.saved,
                        "calls_seen": self.counts, "skipped": self.skipped}
            (self.directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _wrap(name, function, recorder: Recorder, snapshots: SnapshotWriter | None):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        record = snapshots.capture_inputs(name, args, kwargs) if snapshots and snapshots.wants(name) else None
        recorder.enter(name)
        try:
            result = function(*args, **kwargs)
        finally:
            elapsed = recorder.leave()
        if record is not None:
            snapshots.finish_call(record, result, elapsed)
        return result
    wrapper.__hf_wrapped__ = True
    return wrapper


def profile(candidate: Path, problem_path: Path, options: dict, output: Path, *, memory=False,
            numpy_targets=(), snapshot_names=(), snapshot_max_calls=8, snapshot_budget_mb=4096) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    worker = _load_worker()
    started = time.perf_counter()
    problem = worker.load_problem(problem_path)
    load_seconds = time.perf_counter() - started
    rss_after_load = _rss_mb()

    spec = importlib.util.spec_from_file_location("hf_profiled_solution", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorder = Recorder(memory)
    snapshots = SnapshotWriter(output / "snapshots", snapshot_names, problem, problem_path,
                               snapshot_max_calls, snapshot_budget_mb) if snapshot_names else None
    wrapped = []
    for name, value in list(vars(module).items()):
        if inspect.isfunction(value) and value.__module__ == module.__name__:
            setattr(module, name, _wrap(name, value, recorder, snapshots))
            wrapped.append(name)
    originals = []
    for label in numpy_targets:
        owner, attr = NUMPY_TARGETS[label]
        originals.append((owner, attr, getattr(owner, attr)))
        setattr(owner, attr, _wrap(label, getattr(owner, attr), recorder, None))
    if "solve" not in wrapped:
        raise TypeError("candidate must define solve")
    if memory:
        tracemalloc.start()
    try:
        t0 = time.perf_counter()
        result = module.solve(problem, options, "numpy")
        solve_seconds = time.perf_counter() - t0
        # Per-block accounting calls reset_peak(), so the global peak is not meaningful here;
        # solve's own peak (propagated from every nested block) is the working-set peak.
        traced_peak = recorder.stats["solve"]["peak_extra_bytes"] if memory else None
    finally:
        if memory:
            tracemalloc.stop()
        for owner, attr, original in originals:
            setattr(owner, attr, original)
        if snapshots:
            snapshots.close()

    total = recorder.stats["solve"]["inclusive_s"]
    blocks = []
    for name, stat in recorder.stats.items():
        row = dict(stat, name=name, kind="numpy" if name.startswith("numpy.") else "candidate")
        row["exclusive_share"] = stat["exclusive_s"] / total if total > 0 else 0.0
        row["inclusive_share"] = stat["inclusive_s"] / total if total > 0 else 0.0
        if not memory:
            row.pop("peak_extra_bytes")
        blocks.append(row)
    blocks.sort(key=lambda row: row["exclusive_s"], reverse=True)
    history = result.get("history", []) if isinstance(result, dict) else []
    report = {
        # Snapshot I/O runs inside enclosing frames, so only a plain timing run gives clean shares.
        "schema": SCHEMA, "mode": "memory" if memory else ("snapshot" if snapshot_names else "timing"),
        "candidate": str(candidate), "candidate_sha256": _digest(candidate),
        "problem": str(problem_path), "problem_sha256": _digest(problem_path),
        "nao": int(problem["overlap"].shape[0]),
        "naux": int(problem["df_factors"].shape[0]) if "df_factors" in problem else None,
        "integral_mode": problem["metadata"].get("integral_mode"),
        "options": options, "threads": {k: os.environ.get(k) for k in
                                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "numpy_version": np.__version__, "python": sys.version.split()[0],
        "load_seconds": load_seconds, "solve_seconds": solve_seconds,
        "energy": float(result["energy"]), "converged": bool(result["converged"]),
        "scf_cycles": len(history),
        "rss_after_load_mb": rss_after_load, "peak_rss_mb": _rss_mb(),
        "traced_peak_bytes": traced_peak, "wrapped_functions": wrapped,
        "blocks": blocks,
        "note": ("exclusive_s excludes time in nested wrapped calls; shares are relative to solve. "
                 "Nested closures are attributed to their enclosing top-level function."),
    }
    if snapshots:
        report["snapshots"] = {"directory": str(output / "snapshots"), "saved": len(snapshots.saved),
                               "skipped": snapshots.skipped}
    (output / f"profile_{report['mode']}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--options", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--numpy", default="", help="Comma list of NumPy routines to attribute separately")
    parser.add_argument("--snapshot", default="", help="Comma list of candidate functions to snapshot")
    parser.add_argument("--snapshot-max-calls", type=int, default=8)
    parser.add_argument("--snapshot-budget-mb", type=float, default=4096)
    args = parser.parse_args(argv)
    options = json.loads(args.options.read_text())
    targets = [t for t in args.numpy.split(",") if t]
    unknown = set(targets) - set(NUMPY_TARGETS)
    if unknown:
        parser.error(f"unknown NumPy targets: {sorted(unknown)}")
    report = profile(args.candidate, args.problem, options, args.output, memory=args.memory,
                     numpy_targets=targets, snapshot_names=[s for s in args.snapshot.split(",") if s],
                     snapshot_max_calls=args.snapshot_max_calls, snapshot_budget_mb=args.snapshot_budget_mb)
    print(json.dumps({k: report[k] for k in ("mode", "solve_seconds", "scf_cycles", "energy", "peak_rss_mb")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
