"""Acceptance of a program on a large DF-panel problem with the unchanged single-shot gate.

Steps (all trusted except the candidate process):
  1. public problem  (large_problem.prepare_public: header.npz + panels/)
  2. private reference (large_problem.reference: PySCF DF-RHF on the unscreened factor)
  3. candidate run    (worker.py in a fresh process: target thread count, address-space limit
                       = memory budget + the same 1 GiB headroom as the small-molecule executor)
  4. verification     (science.verify_case with the rhf_small_accuracy tolerances; the J/K of the
                       candidate density are rebuilt from the panels the candidate received)

Nothing in the tolerances or metric definitions is changed for the large system.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

FRAMEWORK = Path(__file__).resolve().parents[2]
WORKER = FRAMEWORK / "harness_engineering" / "generation" / "worker.py"
TASK = FRAMEWORK / "harness" / "generation" / "rhf_small_accuracy.json"


def _sha(path) -> str:
    from .large_problem import sha256_file
    return sha256_file(path)


def gate_reference(raw_reference: Path, prepared: dict, out_path: Path) -> dict:
    """Convert the PySCF reference into the gate's reference format, bound to the prepared identity."""
    with np.load(prepared["problem_path"], allow_pickle=False) as header:
        overlap, hcore = header["overlap"].copy(), header["hcore"].copy()
        meta = json.loads(str(header["metadata_json"].item()))
    with np.load(raw_reference, allow_pickle=False) as raw:
        data = {k: raw[k].copy() for k in raw.files if k != "metadata_json"}
        raw_meta = json.loads(str(raw["metadata_json"].item()))
    if int(raw_meta["nao"]) != overlap.shape[0] or int(raw_meta["seed"]) != int(meta["random_seed"]):
        raise ValueError("reference and public problem disagree on nao or trial-density seed")
    data.update(overlap=overlap, hcore=hcore)
    data["metadata_json"] = np.asarray(json.dumps({
        "identity": prepared["identity"], "reference": raw_meta["reference"], "auxbasis": raw_meta["auxbasis"],
        "provenance": {k: raw_meta[k] for k in ("pyscf_version", "numpy_version", "conv_tol", "conv_tol_grad",
                                                "max_cycle", "timings", "python")},
        "anchor_energy": None}, sort_keys=True))
    np.savez(out_path, **data)
    return {"reference_path": str(out_path.resolve()), "reference_sha256": _sha(out_path)}


def run_candidate(candidate: Path, prepared: dict, output_dir: Path, *, python: str, threads: int,
                  memory_mb: float, timeout_s: float, options: dict, cpus: str | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="hf-large-", dir=output_dir))
    shutil.copy2(candidate, stage / "solution.py")
    shutil.copy2(WORKER, stage / "worker.py")
    (stage / "options.json").write_text(json.dumps(options) + "\n")
    out = stage / "candidate_output.npz"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(stage), "TMPDIR": str(stage), "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": ""}
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        env[key] = str(threads)

    def limits():
        cpu = int(math.ceil(timeout_s * threads)) + 5
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 30, 16 << 30))
        limit = int(memory_mb * 1024 * 1024) + (1 << 30)   # same 1 GiB headroom as LocalProcessExecutor
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    command = [python, "-I", str(stage / "worker.py"), "--candidate", str(stage / "solution.py"),
               "--problem", prepared["problem_path"], "--output", str(out), "--backend", "numpy",
               "--options", str(stage / "options.json")]
    if cpus:
        command = ["taskset", "-c", cpus] + command
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=stage, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True, preexec_fn=limits)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
    elapsed = time.monotonic() - started
    worker_record = json.loads((stage / "worker.json").read_text()) if (stage / "worker.json").is_file() else {}
    record = {"returncode": process.returncode, "timed_out": timed_out, "elapsed_seconds": elapsed,
              "status": worker_record.get("status", "failed"), "input_sha256": worker_record.get("input_sha256"),
              "candidate_sha256": worker_record.get("candidate_sha256"), "threads": threads,
              "memory_limit_mb": memory_mb, "address_space_limit_bytes": int(memory_mb * 1024 * 1024) + (1 << 30),
              "stages": (worker_record.get("gpu_trace") or {}).get("stages"),
              "stdout": stdout[-20000:].decode("utf-8", "replace"), "stderr": stderr[-20000:].decode("utf-8", "replace"),
              "error": worker_record.get("error"), "output_path": str(out) if out.is_file() else None,
              "stage_dir": str(stage)}
    (output_dir / "execution.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def verify(prepared: dict, record: dict, threads: int) -> dict:
    from ..generation import science
    from ..generation.spec import DEFAULT_TOLERANCES
    from .large_problem import load_panels, panel_jk
    task = json.loads(TASK.read_text())
    tolerances = task["tolerances"]
    if set(tolerances) != set(DEFAULT_TOLERANCES):
        raise ValueError("task tolerances differ from the protocol")
    panels = load_panels(Path(prepared["panels"]))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    timing = {}

    def jk_function(problem, density):
        t0 = time.perf_counter()
        out = panel_jk(panels, density)
        timing["verifier_jk_seconds"] = time.perf_counter() - t0
        return out

    if record.get("output_path") is None:
        return {"case_id": prepared["id"], "status": "invalid_runtime",
                "reasons": [f"candidate produced no output: {record.get('error')}"], "metrics": {}}
    result = science.verify_case(prepared, Path(record["output_path"]), tolerances, record, jk_function=jk_function)
    result["details"].pop("history", None)
    result["timing"] = timing
    result["tolerances"] = tolerances
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepared", type=Path, required=True, help="prepared.json from large_problem prepare")
    parser.add_argument("--raw-reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--memory-mb", type=float, default=256 * 1024)
    parser.add_argument("--timeout-s", type=float, default=6 * 3600)
    parser.add_argument("--cpus", default=None)
    parser.add_argument("--stage", choices=("all", "run", "verify"), default="all",
                        help="run: candidate only (no reference needed); verify: reuse run/execution.json")
    args = parser.parse_args(argv)
    prepared = json.loads(args.prepared.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "run"):
        task = json.loads(TASK.read_text())
        options = {**task["solver"], "memory_limit_mb": args.memory_mb}
        record = run_candidate(args.candidate.resolve(), prepared, args.output / "run", python=args.python,
                               threads=args.threads, memory_mb=args.memory_mb, timeout_s=args.timeout_s,
                               options=options, cpus=args.cpus)
        print(json.dumps({k: record[k] for k in ("returncode", "status", "elapsed_seconds", "error", "stages")}),
              flush=True)
        if args.stage == "run":
            return 0 if record["status"] == "passed" else 1
    else:
        record = json.loads((args.output / "run" / "execution.json").read_text())
    reference = gate_reference(args.raw_reference, prepared, args.output / f"{prepared['id']}.reference.npz")
    prepared.update(reference)
    t0 = time.perf_counter()
    result = verify(prepared, record, args.threads)
    result["verify_seconds"] = time.perf_counter() - t0
    result["execution"] = {k: v for k, v in record.items() if k not in ("stdout", "stderr")}
    result["candidate"] = str(args.candidate)
    result["prepared"] = prepared
    (args.output / "result.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps({"status": result["status"], "metrics": result.get("metrics"), "reasons": result.get("reasons")},
                     indent=1))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
