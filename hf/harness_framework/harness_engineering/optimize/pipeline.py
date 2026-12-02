"""Milestone-driven optimization of generated RHF programs.

    M1  a harness-generated program passes every small-molecule accuracy case
    M2  that program also passes the medium system (water8/cc-pVTZ, DF)
    S1  Stage 1: compare pure algorithms (single thread, no GPU/parallelism);
        every variant must pass the M1+M2 accuracy gate; the most efficient
        accepted variant becomes the Stage 2 starting point
    S2  Stage 2: optimize that algorithm iteratively —
        end-to-end run -> sub-block shares (time, memory) -> snapshots of the
        dominant sub-blocks -> replacement benchmarked on many snapshots ->
        integrate -> end-to-end again (accuracy gate + new shares) -> repeat

Every efficiency number is measured in a fresh process with OMP/BLAS pinned
to one thread. Accuracy always goes through the unchanged single-shot gate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ..generation.storage import atomic_json, digest, load_json, utcnow

FRAMEWORK = Path(__file__).resolve().parents[2]
PLAN = FRAMEWORK / "harness/optimize/plan.json"
PROFILER = Path(__file__).with_name("profiler.py")
SNAPSHOTS = Path(__file__).with_name("snapshots.py")
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                 "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}


def single_thread_env(home=None) -> dict:
    env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", **SINGLE_THREAD}
    for key in ("LD_LIBRARY_PATH", "HOME", "TMPDIR"):
        if key in os.environ:
            env[key] = os.environ[key]
    if home:
        env["HOME"] = str(home)
    return env


def load_plan(path=PLAN) -> dict:
    return load_json(path)


# -- accuracy gate --------------------------------------------------------------
def accuracy(candidate: Path, output: Path, *, plan: dict, python: str, reference_run=None,
             large=("water8",), small=True) -> dict:
    """Run the unchanged single-shot accuracy gate on a supplied candidate."""
    from ..generation import single
    task = load_json(single.DEFAULT_TASK)
    if not small:
        raise ValueError("the accuracy gate always includes every small molecule")
    task = single.with_large_systems(task, list(large))
    limits = plan["accuracy_limits"]
    single.apply_overrides(task, memory_limit_mb=limits["memory_limit_mb"], timeout_s=limits["timeout_s"],
                           reference_timeout_s=limits["reference_timeout_s"],
                           reference_threads=limits["reference_threads"])
    execution = {"cpu_executor": "subprocess", "allow_unisolated_host_execution": True, "python": python,
                 "timeout_s": limits["timeout_s"], "memory_mb": limits["memory_limit_mb"]}
    return single.SingleShotRun(output).run(task, execution_config=execution, candidate_source=candidate,
                                            reference_run=reference_run)


def problem_for(reference_run: Path, case_id: str) -> Path:
    for record in load_json(Path(reference_run) / "prepared.json"):
        if record["id"] == case_id:
            return Path(record["problem_path"])
    raise KeyError(f"{case_id} not prepared in {reference_run}")


def solver_options(plan: dict) -> dict:
    from ..generation import single
    task = load_json(single.DEFAULT_TASK)
    return {**task["solver"], "memory_limit_mb": plan["accuracy_limits"]["memory_limit_mb"]}


# -- profiling --------------------------------------------------------------------
def run_profiler(candidate: Path, problem: Path, output: Path, *, python: str, options: dict, memory=False,
                 numpy_targets=(), snapshot=(), snapshot_max_calls=8, timeout=None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    options_path = output / "options.json"
    atomic_json(options_path, options)
    command = [python, "-I", str(PROFILER), "--candidate", str(candidate), "--problem", str(problem),
               "--options", str(options_path), "--output", str(output)]
    if memory:
        command.append("--memory")
    if numpy_targets:
        command += ["--numpy", ",".join(numpy_targets)]
    if snapshot:
        command += ["--snapshot", ",".join(snapshot), "--snapshot-max-calls", str(snapshot_max_calls)]
    started = time.perf_counter()
    process = subprocess.run(command, env=single_thread_env(), capture_output=True, text=True, timeout=timeout)
    (output / "profiler.log").write_text(f"$ {' '.join(command)}\n\nSTDOUT\n{process.stdout}\nSTDERR\n{process.stderr}")
    if process.returncode != 0:
        raise RuntimeError(f"profiler failed ({process.returncode}): {process.stderr[-2000:]}")
    mode = "memory" if memory else ("snapshot" if snapshot else "timing")
    report = load_json(output / f"profile_{mode}.json")
    report["process_wall_s"] = time.perf_counter() - started
    return report


def shares_table(timing: dict, memory: dict | None = None, top=15) -> list[dict]:
    peaks = {row["name"]: row.get("peak_extra_bytes") for row in (memory or {}).get("blocks", [])}
    rows = []
    for row in timing["blocks"][:top]:
        rows.append({"name": row["name"], "kind": row["kind"], "calls": row["calls"],
                     "exclusive_s": row["exclusive_s"], "exclusive_share": row["exclusive_share"],
                     "inclusive_s": row["inclusive_s"], "inclusive_share": row["inclusive_share"],
                     "peak_extra_mb": None if peaks.get(row["name"]) is None else peaks[row["name"]] / 1e6})
    return rows


def render_shares(title: str, timing: dict, memory: dict | None, rows: list[dict]) -> list[str]:
    lines = [f"### {title}", "",
             f"solve {timing['solve_seconds']:.2f} s, {timing['scf_cycles']} SCF cycles, nao={timing['nao']}, "
             f"naux={timing['naux']}, peak RSS {timing['peak_rss_mb']:.0f} MB (after load "
             f"{timing['rss_after_load_mb']:.0f} MB)"
             + (f", traced working-set peak {memory['traced_peak_bytes'] / 1e6:.0f} MB" if memory else ""), "",
             "| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        peak = "-" if r["peak_extra_mb"] is None else f"{r['peak_extra_mb']:.1f}"
        lines.append(f"| `{r['name']}` | {r['calls']} | {r['exclusive_s']:.3f} | {100 * r['exclusive_share']:.1f}% | "
                     f"{r['inclusive_s']:.3f} | {100 * r['inclusive_share']:.1f}% | {peak} |")
    return lines + [""]


# -- milestones -------------------------------------------------------------------
def _runs(roots):
    for root in roots:
        for result in sorted(Path(root).glob("**/result.json")):
            try:
                data = load_json(result)
            except (ValueError, OSError):
                continue
            if data.get("schema", "").startswith("rhf-single-shot"):
                yield result.parent, data


def milestone_status(plan: dict, roots) -> dict:
    """Evaluate M1/M2/S1/S2 from archived evidence only."""
    from ..generation import single
    task = load_json(single.DEFAULT_TASK)
    tolerances = task["tolerances"]
    small_ids = {f"{c['id']}-{m}" for c in task["cases"] for m in ("exact", "df")}

    def meets_current_gate(case):
        # Re-check archived metrics against the *current* tolerances, so tightening a
        # tolerance (e.g. density 1e-6 -> 1e-8) re-judges old evidence automatically.
        metrics = case.get("metrics", {})
        return (case.get("status") == "passed" and set(tolerances) <= set(metrics)
                and all(metrics[k] <= tol for k, tol in tolerances.items()))

    generated = {}   # candidate sha -> run dir of an accepted *generated* small-molecule run
    passed_cases = {}  # candidate sha -> set of passed case ids across runs
    for run, data in _runs(roots):
        sha = data.get("candidate_sha256")
        if not sha:
            continue
        ok = {c["case_id"] for c in data.get("cases", []) if meets_current_gate(c)}
        passed_cases.setdefault(sha, set()).update(ok)
        if data.get("mode") == "generated" and data.get("status") == "accepted" and small_ids <= ok:
            generated.setdefault(sha, str(run))
    m1 = sorted(generated.items(), key=lambda kv: kv[1])
    medium = set(plan["milestones"]["M2"]["cases"])
    m2 = [(sha, run) for sha, run in m1 if medium <= passed_cases.get(sha, set())]
    out_root = Path(plan["output_root"])
    if not out_root.is_absolute():
        out_root = FRAMEWORK / out_root
    s1_path = out_root / "stage1/result.json"
    s1 = load_json(s1_path) if s1_path.is_file() else None
    ledger_path = out_root / "stage2/ledger.json"
    ledger = load_json(ledger_path) if ledger_path.is_file() else None
    s1_ok = bool(s1 and s1.get("winner") and s1.get("boundary", {}).get("passed"))
    iterations = (ledger or {}).get("iterations", [])
    s2_iters = [i for i in iterations if i.get("accuracy_status") == "accepted"]
    s2_reasons = []
    if iterations and not iterations[0].get("matches_stage1_winner"):
        s2_reasons.append("iteration 0 is not byte-identical to the Stage 1 winner")
    for it in iterations[1:]:
        if not (it.get("operator_level") or {}).get("passed"):
            s2_reasons.append(f"iteration {it['index']} is not operator-level: {(it.get('operator_level') or {}).get('reasons')}")
    status = {
        "M1": {"met": bool(m1), "evidence": [run for _, run in m1],
               "definition": plan["milestones"]["M1"]["definition"]},
        "M2": {"met": bool(m2), "evidence": [run for _, run in m2],
               "definition": plan["milestones"]["M2"]["definition"]},
        "S1": {"met": s1_ok, "evidence": str(s1_path) if s1 else None,
               "winner": (s1 or {}).get("winner"), "boundary": (s1 or {}).get("boundary"),
               "definition": plan["milestones"]["S1"]["definition"]},
        "S2": {"met": s1_ok and not s2_reasons and len(s2_iters) == len(iterations)
               and len(s2_iters) >= plan["milestones"]["S2"]["min_accepted_iterations"]
               and any(i.get("integrated_subblocks") for i in s2_iters),
               "evidence": str(ledger_path) if ledger else None, "accepted_iterations": len(s2_iters),
               "reasons": s2_reasons, "definition": plan["milestones"]["S2"]["definition"]},
    }
    status["tolerances"] = tolerances
    status["checked_at"] = utcnow()
    return status


# -- stage 1 ----------------------------------------------------------------------
def load_template(plan: dict):
    path = FRAMEWORK / plan["stage1"]["template"]
    spec = importlib.util.spec_from_file_location("hf_stage1_template", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def verify_algorithm_boundary(plan: dict, variants: list[dict]) -> dict:
    """Stage 1 boundary: every algorithm variant is the shared template rendered with its
    switches, byte for byte, so operator implementations are identical across variants."""
    template, path = load_template(plan)
    checked, reasons = [], []
    for variant in variants:
        if variant.get("role", "algorithm") != "algorithm":
            continue
        name = variant["name"]
        if name not in template.VARIANTS:
            reasons.append(f"{name}: not defined in the template")
            continue
        source = Path(variant["path"]).resolve().read_text(encoding="utf-8")
        if source != template.render(name):
            reasons.append(f"{name}: source differs from the template rendering")
        switches = {k: template.VARIANTS[name][k] for k in template.SWITCHES}
        if variant.get("switches") not in (None, switches):
            reasons.append(f"{name}: declared switches differ from the template")
        checked.append({"name": name, "switches": switches})
    return {"passed": not reasons and bool(checked), "template": str(path), "template_sha256": template.template_sha256(),
            "switch_names": list(template.SWITCHES), "variants": checked, "reasons": reasons}


CONTROLLER_BLAS_THREADS = "4"


def _gate(path, root, *, plan, python, reference_run, sha, separate_process=False):
    gate_dir = root / "accuracy"
    gate = load_json(gate_dir / "result.json") if (gate_dir / "result.json").is_file() else None
    if gate is None or gate.get("candidate_sha256") != sha:
        # Only reuse an accuracy verdict for byte-identical source.
        if gate_dir.exists():
            gate_dir.rename(root / f"accuracy.stale-{utcnow().replace(':', '')}")
        root.mkdir(parents=True, exist_ok=True)
        if not separate_process:
            gate = accuracy(path, gate_dir, plan=plan, python=python, reference_run=reference_run)
        else:
            # Concurrent gates run as separate controller processes: several threads driving one
            # OpenBLAS pool in the verifier can deadlock (observed on the cluster, 2026-11-25).
            env = dict(os.environ, OMP_NUM_THREADS=CONTROLLER_BLAS_THREADS,
                       OPENBLAS_NUM_THREADS=CONTROLLER_BLAS_THREADS, MKL_NUM_THREADS=CONTROLLER_BLAS_THREADS)
            command = [sys.executable, str(FRAMEWORK / "run.py"), "pipeline", "--python", python, "accuracy",
                       "--candidate", str(path), "--output", str(gate_dir)]
            if reference_run:
                command += ["--reuse-references", str(Path(reference_run).resolve())]
            with open(root / "accuracy.log", "w") as log:
                subprocess.run(command, cwd=FRAMEWORK, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
            if not (gate_dir / "result.json").is_file():
                raise RuntimeError(f"accuracy gate for {path} produced no result; see {root / 'accuracy.log'}")
            gate = load_json(gate_dir / "result.json")
    return gate


def stage1(plan: dict, variants: list[dict], *, python: str, reference_run: Path, output: Path, jobs=1) -> dict:
    """Accuracy gate + single-thread efficiency for each pure-algorithm variant."""
    output.mkdir(parents=True, exist_ok=True)
    boundary = verify_algorithm_boundary(plan, variants)
    atomic_json(output / "boundary.json", boundary)
    if not boundary["passed"]:
        raise ValueError("Stage 1 boundary violated: " + "; ".join(boundary["reasons"]))
    options = solver_options(plan)
    # Accuracy gates are independent single-threaded jobs; timing below stays strictly serial.
    paths = {v["name"]: Path(v["path"]).resolve() for v in variants}
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {v["name"]: pool.submit(_gate, paths[v["name"]], output / v["name"], plan=plan, python=python,
                                          reference_run=reference_run, sha=digest(paths[v["name"]]),
                                          separate_process=jobs > 1)
                   for v in variants}
        gates = {name: future.result() for name, future in futures.items()}
    rows = []
    for variant in variants:
        name, path = variant["name"], paths[variant["name"]]
        root = output / name
        record = {"name": name, "path": str(path), "sha256": digest(path), "algorithm": variant.get("algorithm"),
                  "provenance": variant.get("provenance"), "role": variant.get("role", "algorithm"),
                  "switches": next((c["switches"] for c in boundary["variants"] if c["name"] == name), None)}
        gate = gates[name]
        record.update(accuracy_status=gate["status"], passed=f"{gate.get('passed_count')}/{gate.get('case_count')}",
                      max_energy_error=(gate.get("max_metrics") or {}).get("energy_max_abs"))
        record["benchmarks"] = {}
        for case_id in plan["stage1"]["benchmark_cases"]:
            if gate["status"] != "accepted":
                break
            problem = problem_for(reference_run, case_id)
            timings = [run_profiler(path, problem, root / "profile" / case_id / f"rep{i}", python=python,
                                    options=options) for i in range(plan["stage1"]["repeats"])]
            best = min(timings, key=lambda t: t["solve_seconds"])
            memory = run_profiler(path, problem, root / "profile" / case_id / "memory", python=python,
                                  options=options, memory=True)
            jk = [b for b in best["blocks"] if b["name"] in variant.get("jk_functions", [])]
            record["benchmarks"][case_id] = {
                "solve_seconds_best": best["solve_seconds"], "solve_seconds_all": [t["solve_seconds"] for t in timings],
                "scf_cycles": best["scf_cycles"], "energy": best["energy"],
                "jk_calls": sum(b["calls"] for b in jk) or None,
                "jk_seconds": sum(b["inclusive_s"] for b in jk) or None,
                "peak_rss_mb": best["peak_rss_mb"], "rss_after_load_mb": best["rss_after_load_mb"],
                "traced_peak_mb": memory["traced_peak_bytes"] / 1e6,
                "top_blocks": shares_table(best, memory, top=6)}
        rows.append(record)
        atomic_json(output / "variants.json", rows)
    primary = plan["stage1"]["benchmark_cases"][0]
    accepted = [r for r in rows if r["accuracy_status"] == "accepted" and primary in r["benchmarks"]
                and r["role"] == "algorithm"]  # implementation references never win
    baseline = next((r for r in rows if r["name"] == plan["stage1"]["baseline"]), None)
    for r in rows:
        if r["accuracy_status"] == "accepted" and primary in r["benchmarks"] and baseline and primary in baseline.get("benchmarks", {}):
            r["speedup_vs_baseline"] = (baseline["benchmarks"][primary]["solve_seconds_best"]
                                        / r["benchmarks"][primary]["solve_seconds_best"])
            r["speedup_by_case"] = {c: baseline["benchmarks"][c]["solve_seconds_best"] / b["solve_seconds_best"]
                                    for c, b in r["benchmarks"].items() if c in baseline["benchmarks"]}
    winner = min(accepted, key=lambda r: r["benchmarks"][primary]["solve_seconds_best"], default=None)
    result = {"schema": "hf.optimize-stage1/1", "finished_at": utcnow(), "primary_case": primary,
              "rules": plan["stage1"]["rules"], "variants": rows, "boundary": boundary,
              "winner": winner and {"name": winner["name"], "path": winner["path"], "sha256": winner["sha256"]}}
    atomic_json(output / "result.json", result)
    (output / "report.md").write_text(render_stage1(result), encoding="utf-8")
    return result


def render_stage1(result: dict) -> str:
    cases = []
    for v in result["variants"]:
        for c in v["benchmarks"]:
            if c not in cases:
                cases.append(c)
    boundary = result.get("boundary") or {}
    lines = ["# Stage 1: pure-algorithm comparison", "",
             "Rules: " + "; ".join(result["rules"]), "",
             f"Boundary check: **{'passed' if boundary.get('passed') else 'FAILED'}** — every algorithm variant is "
             f"`{Path(boundary.get('template', '?')).name}` (sha256 {str(boundary.get('template_sha256'))[:12]}) "
             f"rendered with its switches ({', '.join(boundary.get('switch_names', []))}); operator code is identical.",
             "",
             f"Winner (fastest accepted on `{result['primary_case']}`): "
             f"**{(result['winner'] or {}).get('name', 'none')}**", ""]
    for case in cases:
        lines += [f"## {case}", "",
                  "| variant | role | algorithm | accuracy | solve s (best) | speedup | SCF cycles | Fock builds | "
                  "J/K s | peak RSS MB | working set MB |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for v in result["variants"]:
            b = v["benchmarks"].get(case)
            if not b:
                lines.append(f"| {v['name']} | {v.get('role')} | {v.get('algorithm') or ''} | {v['accuracy_status']} {v['passed']} | - | - | - | - | - | - | - |")
                continue
            speed = (v.get("speedup_by_case") or {}).get(case)
            lines.append(f"| {v['name']} | {v.get('role')} | {v.get('algorithm') or ''} | {v['accuracy_status']} {v['passed']} | "
                         f"{b['solve_seconds_best']:.3f} | {'-' if speed is None else f'{speed:.2f}x'} | "
                         f"{b['scf_cycles']} | {b['jk_calls'] or '-'} | "
                         f"{'-' if b['jk_seconds'] is None else format(b['jk_seconds'], '.2f')} | "
                         f"{b['peak_rss_mb']:.0f} | {b['traced_peak_mb']:.0f} |")
        lines.append("")
    lines += ["Roles: `algorithm` variants compete (only switches differ); `implementation_reference` rows "
              "(e.g. the harness-generated A0) are measured for provenance only and never win: their difference "
              "to the template variant with the same switches is implementation, not algorithm.",
              "Accuracy: unchanged single-shot gate (30 small-molecule cases + water8/cc-pVTZ DF) against PySCF.",
              "Timing: solve() only, fresh process, one BLAS/OpenMP thread, best of repeats; problem loading excluded.",
              ""]
    return "\n".join(lines)


# -- stage 2 ----------------------------------------------------------------------
def _fock_builds(record: dict) -> dict:
    out = {}
    for case_id, case in record.get("cases", {}).items():
        out[case_id] = next((r["calls"] for r in case.get("shares", []) if r["name"] == "fock_matrix"), None)
    return out


def operator_level_check(plan: dict, previous: dict, gate: dict, previous_gate: dict, benches: list[dict],
                         integrated) -> dict:
    """Stage 2 boundary: an iteration may only change HOW operators execute.

    * every integrated operator has a passing snapshot bench against the previous program,
      at the precision-appropriate tolerance (float64 operators: FP64 rounding);
    * the SCF trajectory is unchanged on all accuracy cases: identical cycle counts and
      final energies within the trajectory tolerance;
    * the number of Fock builds on the profiled cases is unchanged.
    """
    rules = plan["stage2"]["operator_level"]
    reasons = []
    benched = set()
    for bench in benches:
        fn = bench["function"]
        benched.add(fn)
        limit = rules["fp32_bench_tolerance"] if fn in rules["fp32_operators"] else rules["fp64_bench_tolerance"]
        tol = bench.get("tolerance", {})
        if not bench.get("passed"):
            reasons.append(f"bench of {fn} did not pass")
        if tol.get("atol", 1) > limit["atol"] or tol.get("rtol", 1) > limit["rtol"]:
            reasons.append(f"bench of {fn} used tolerance {tol} looser than {limit}")
        if bench.get("original_sha256") != previous.get("candidate_sha256"):
            reasons.append(f"bench of {fn} compared against a program other than the previous iteration")
        if bench.get("compared_outputs") not in (None, "all") and fn not in rules.get("gauge_operators", []):
            reasons.append(f"bench of {fn} compared only part of the output")
    missing = set(integrated) - benched
    if missing:
        reasons.append(f"integrated operators without a snapshot bench: {sorted(missing)}")
    before = {c["case_id"]: c for c in previous_gate.get("cases", [])}
    now = {c["case_id"]: c for c in gate.get("cases", [])}
    if set(before) != set(now):
        reasons.append("accuracy case sets differ from the previous iteration")
    tol = rules["trajectory_energy_tol"]
    changed = []
    for case_id in sorted(set(before) & set(now)):
        a, b = before[case_id], now[case_id]
        if a.get("scf_cycles") != b.get("scf_cycles"):
            changed.append(f"{case_id}: cycles {a.get('scf_cycles')} -> {b.get('scf_cycles')}")
        elif abs((a.get("candidate_energy") or 0.0) - (b.get("candidate_energy") or 0.0)) > tol:
            changed.append(f"{case_id}: energy moved {abs(a['candidate_energy'] - b['candidate_energy']):.2e} > {tol:g}")
    if changed:
        reasons.append("SCF trajectory changed (algorithm-level): " + "; ".join(changed[:6]))
    return {"passed": not reasons, "reasons": reasons, "benches": [
        {k: b.get(k) for k in ("function", "passed", "aggregate_speedup", "snapshots", "tolerance", "compared_outputs")}
        for b in benches]}


def e2e(plan: dict, candidate: Path, *, python: str, reference_run: Path, ledger_dir: Path, label: str,
        integrated=(), notes="", bench_paths=()) -> dict:
    """One Stage 2 iteration: accuracy gate, operator-level boundary check, timing + memory shares."""
    ledger_path = ledger_dir / "ledger.json"
    ledger = load_json(ledger_path) if ledger_path.is_file() else {"schema": "hf.optimize-stage2/1", "iterations": []}
    index = len(ledger["iterations"])
    root = ledger_dir / f"iter{index:02d}_{label}"
    candidate = Path(candidate).resolve()
    gate = accuracy(candidate, root / "accuracy", plan=plan, python=python, reference_run=reference_run)
    record = {"index": index, "label": label, "candidate": str(candidate), "candidate_sha256": digest(candidate),
              "accuracy_status": gate["status"], "passed": f"{gate.get('passed_count')}/{gate.get('case_count')}",
              "max_energy_error": (gate.get("max_metrics") or {}).get("energy_max_abs"),
              "integrated_subblocks": list(integrated), "notes": notes, "cases": {}, "started_at": utcnow()}
    if index == 0:
        s1_path = ledger_dir.parent / "stage1/result.json"
        winner = (load_json(s1_path).get("winner") or {}) if s1_path.is_file() else {}
        record["matches_stage1_winner"] = winner.get("sha256") == record["candidate_sha256"]
        record["stage1_winner"] = winner.get("name")
        if integrated:
            raise ValueError("iteration 0 must be the unchanged Stage 1 winner")
    else:
        previous = ledger["iterations"][-1]
        previous_root = ledger_dir / f"iter{previous['index']:02d}_{previous['label']}"
        benches = [load_json(Path(b)) for b in bench_paths]
        record["operator_level"] = operator_level_check(plan, previous, gate,
                                                        load_json(previous_root / "accuracy/result.json"),
                                                        benches, integrated)
    options = solver_options(plan)
    lines = [f"# Stage 2 iteration {index}: {label}", "",
             f"Candidate `{candidate.name}` (sha256 {record['candidate_sha256'][:12]}), accuracy "
             f"**{gate['status']}** {record['passed']}, max |dE| {record['max_energy_error']}", ""]
    if notes:
        lines += [notes, ""]
    if integrated:
        lines += ["Integrated sub-blocks: " + ", ".join(f"`{s}`" for s in integrated), ""]
    if index == 0:
        lines += [f"Stage 1 winner `{record.get('stage1_winner')}`, byte-identical: "
                  f"**{record['matches_stage1_winner']}**", ""]
    else:
        check = record["operator_level"]
        lines += [f"Operator-level boundary: **{'passed' if check['passed'] else 'FAILED'}** "
                  "(snapshot benches at precision-appropriate tolerance; identical SCF cycles on all cases; "
                  f"final energies within {plan['stage2']['operator_level']['trajectory_energy_tol']:g} Eh)", ""]
        lines += [f"- bench `{b['function']}`: passed={b['passed']}, {b['snapshots']} snapshots, "
                  f"{b['aggregate_speedup'] and format(b['aggregate_speedup'], '.2f')}x, tol {b['tolerance']}"
                  for b in check["benches"]]
        lines += [f"- {r}" for r in check["reasons"]] + [""]
    if gate["status"] == "accepted":
        for case_id in plan["stage2"]["e2e_cases"]:
            problem = problem_for(reference_run, case_id)
            timings = [run_profiler(candidate, problem, root / "profile" / case_id / f"rep{i}", python=python,
                                    options=options, numpy_targets=plan["stage2"]["numpy_targets"])
                       for i in range(plan["stage2"]["repeats"])]
            timing = min(timings, key=lambda t: t["solve_seconds"])
            memory = run_profiler(candidate, problem, root / "profile" / case_id / "memory", python=python,
                                  options=options, memory=True, numpy_targets=plan["stage2"]["numpy_targets"])
            rows = shares_table(timing, memory)
            record["cases"][case_id] = {"solve_seconds": timing["solve_seconds"],
                                        "solve_seconds_all": [t["solve_seconds"] for t in timings],
                                        "scf_cycles": timing["scf_cycles"], "peak_rss_mb": timing["peak_rss_mb"],
                                        "traced_peak_mb": memory["traced_peak_bytes"] / 1e6, "shares": rows}
            lines += render_shares(case_id, timing, memory, rows)
        if index:
            previous = ledger["iterations"][-1]
            builds_now, builds_before = _fock_builds(record), _fock_builds(previous)
            for case_id, count in builds_now.items():
                if builds_before.get(case_id) not in (None, count):
                    record["operator_level"]["passed"] = False
                    record["operator_level"]["reasons"].append(
                        f"{case_id}: Fock builds {builds_before[case_id]} -> {count} (algorithm-level)")
            lines += ["### Change vs previous iteration", "", "| case | previous s | now s | speedup |", "|---|---:|---:|---:|"]
            for case_id, now in record["cases"].items():
                before = previous.get("cases", {}).get(case_id)
                if before:
                    lines.append(f"| {case_id} | {before['solve_seconds']:.2f} | {now['solve_seconds']:.2f} | "
                                 f"{before['solve_seconds'] / now['solve_seconds']:.2f}x |")
            lines.append("")
    record["finished_at"] = utcnow()
    ledger["iterations"].append(record)
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(ledger_path, ledger)
    (ledger_dir / "report.md").write_text(render_ledger(ledger), encoding="utf-8")
    return record


def render_ledger(ledger: dict) -> str:
    cases = []
    for it in ledger["iterations"]:
        for c in it.get("cases", {}):
            if c not in cases:
                cases.append(c)
    lines = ["# Stage 2 ledger", "", "| iter | label | accuracy | operator-level | integrated | " +
             " | ".join(f"{c} s" for c in cases) + " | top sub-block (self share, slowest case) |",
             "|---|---|---|---|---|" + "---:|" * len(cases) + "---|"]
    for it in ledger["iterations"]:
        cells = [f"{it['cases'][c]['solve_seconds']:.2f}" if c in it.get("cases", {}) else "-" for c in cases]
        top = "-"
        if it.get("cases"):
            # The most expensive case (the medium system) is the one whose shares matter.
            main = max(it["cases"], key=lambda c: it["cases"][c]["solve_seconds"])
            first = it["cases"][main]["shares"][0]
            top = f"{main}: `{first['name']}` {100 * first['exclusive_share']:.0f}%"
        boundary = ("= S1 winner" if it.get("matches_stage1_winner") else "NOT S1 winner") if it["index"] == 0 else \
            ("passed" if (it.get("operator_level") or {}).get("passed") else "FAILED")
        lines.append(f"| {it['index']} | {it['label']} | {it['accuracy_status']} {it['passed']} | {boundary} | "
                     f"{', '.join(it['integrated_subblocks']) or '-'} | " + " | ".join(cells) + f" | {top} |")
    return "\n".join(lines) + "\n"


def snapshot(plan: dict, candidate: Path, functions, *, python: str, reference_run: Path, output: Path,
             cases=None, max_calls=8) -> list[str]:
    options = solver_options(plan)
    dirs = []
    for case_id in cases or plan["stage2"]["snapshot_cases"]:
        problem = problem_for(reference_run, case_id)
        target = output / case_id
        run_profiler(Path(candidate).resolve(), problem, target, python=python, options=options,
                     snapshot=functions, snapshot_max_calls=max_calls)
        dirs.append(str(target / "snapshots"))
    atomic_json(output / "snapshot_dirs.json", dirs)
    return dirs


def bench(snapshot_dirs, original: Path, replacement: Path, function: str, *, python: str, output: Path,
          impl_name=None, atol=1e-10, rtol=1e-12, repeat=3, compare_outputs=None) -> dict:
    command = [python, "-I", str(SNAPSHOTS), "--snapshots", *map(str, snapshot_dirs), "--original", str(original),
               "--replacement", str(replacement), "--function", function, "--output", str(output),
               "--atol", str(atol), "--rtol", str(rtol), "--repeat", str(repeat)]
    if impl_name:
        command += ["--impl-name", impl_name]
    if compare_outputs:
        command += ["--compare-outputs", compare_outputs]
    output.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(command, env=single_thread_env(), capture_output=True, text=True)
    (output / "bench.log").write_text(f"$ {' '.join(command)}\n\nSTDOUT\n{process.stdout}\nSTDERR\n{process.stderr}")
    if not (output / "bench.json").is_file():
        raise RuntimeError(f"bench failed: {process.stderr[-2000:]}")
    return load_json(output / "bench.json")


# -- CLI ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(prog="optimize", description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--python", default=sys.executable)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("milestones", help="Evaluate M1/M2/S1/S2 from archived runs")
    p.add_argument("--roots", type=Path, nargs="*", default=None)
    p = sub.add_parser("accuracy", help="Accuracy gate (all small molecules + water8) for one program")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reuse-references", type=Path, default=None)
    p = sub.add_parser("profile", help="Single-thread sub-block profile of one program on one case")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--reference-run", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--memory", action="store_true")
    p = sub.add_parser("stage1", help="Pure-algorithm comparison of program variants")
    p.add_argument("--variants", type=Path, required=True, help="JSON list of {name, path, role, algorithm, jk_functions}")
    p.add_argument("--reference-run", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--jobs", type=int, default=1, help="Concurrent accuracy gates (timing is always serial)")
    p = sub.add_parser("e2e", help="Stage 2 end-to-end iteration (accuracy + sub-block shares)")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--reference-run", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--integrated", default="", help="Comma list of sub-blocks replaced in this iteration")
    p.add_argument("--notes", default="")
    p.add_argument("--ledger", type=Path, default=None)
    p.add_argument("--bench", type=Path, nargs="*", default=[], help="bench.json of every integrated operator")
    p = sub.add_parser("snapshot", help="Record sub-block snapshots on the Stage 2 snapshot cases")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--reference-run", type=Path, required=True)
    p.add_argument("--functions", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", default="")
    p.add_argument("--max-calls", type=int, default=8)
    p = sub.add_parser("bench", help="Replay snapshots against a replacement sub-block")
    p.add_argument("--snapshots", type=Path, nargs="+", required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--replacement", type=Path, required=True)
    p.add_argument("--function", required=True)
    p.add_argument("--impl-name", default=None)
    p.add_argument("--atol", type=float, default=1e-10)
    p.add_argument("--rtol", type=float, default=1e-12)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--compare-outputs", default=None,
                   help="Comma list of tuple-output indices to compare (skip gauge-dependent parts)")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = load_plan(args.plan)
    root = Path(plan["output_root"])
    root = root if root.is_absolute() else FRAMEWORK / root
    if args.command == "milestones":
        roots = args.roots or [FRAMEWORK / r for r in plan["evidence_roots"]]
        status = milestone_status(plan, roots)
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(root / "milestones.json", status)
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0
    if args.command == "accuracy":
        result = accuracy(args.candidate, args.output, plan=plan, python=args.python, reference_run=args.reuse_references)
        print(json.dumps({k: result.get(k) for k in ("status", "passed_count", "case_count", "reasons")}, indent=2))
        return 0 if result["status"] == "accepted" else 1
    if args.command == "profile":
        report = run_profiler(args.candidate.resolve(), problem_for(args.reference_run, args.case), args.output,
                              python=args.python, options=solver_options(plan), memory=args.memory,
                              numpy_targets=plan["stage2"]["numpy_targets"])
        print("\n".join(render_shares(args.case, report, report if args.memory else None, shares_table(report))))
        return 0
    if args.command == "stage1":
        result = stage1(plan, load_json(args.variants), python=args.python, reference_run=args.reference_run,
                        output=args.output or root / "stage1", jobs=args.jobs)
        print(render_stage1(result))
        return 0 if result["winner"] else 1
    if args.command == "e2e":
        record = e2e(plan, args.candidate, python=args.python, reference_run=args.reference_run,
                     ledger_dir=args.ledger or root / "stage2", label=args.label,
                     integrated=[s for s in args.integrated.split(",") if s], notes=args.notes,
                     bench_paths=args.bench)
        print(json.dumps({k: record[k] for k in ("index", "label", "accuracy_status", "passed")}
                         | {c: v["solve_seconds"] for c, v in record["cases"].items()}, indent=2))
        ok = record["accuracy_status"] == "accepted" and (record.get("operator_level") or {"passed": True})["passed"]
        return 0 if ok else 1
    if args.command == "snapshot":
        dirs = snapshot(plan, args.candidate, [f for f in args.functions.split(",") if f], python=args.python,
                        reference_run=args.reference_run, output=args.output,
                        cases=[c for c in args.cases.split(",") if c] or None, max_calls=args.max_calls)
        print(json.dumps(dirs, indent=2))
        return 0
    if args.command == "bench":
        result = bench(args.snapshots, args.original.resolve(), args.replacement.resolve(), args.function,
                       python=args.python, output=args.output, impl_name=args.impl_name, atol=args.atol,
                       rtol=args.rtol, repeat=args.repeat, compare_outputs=args.compare_outputs)
        print(json.dumps({k: result[k] for k in ("function", "passed", "snapshots", "aggregate_speedup")}, indent=2))
        return 0 if result["passed"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
