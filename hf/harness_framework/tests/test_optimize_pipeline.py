"""Optimization pipeline: sub-block profiler, snapshots, replay bench and milestone evidence."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from harness_engineering.generation import science, single
from harness_engineering.generation.storage import load_json
from harness_engineering.optimize import pipeline

ROOT = Path(__file__).resolve().parents[1]
VARIANT = ROOT / "harness/optimize/variants/R2-occK-SADfull/solution.py"
TASK = load_json(ROOT / "harness/generation/rhf_small_accuracy.json")


def _prepare(directory: Path, case_id="water-631gs", mode="df") -> Path:
    case = copy.deepcopy(next(c for c in TASK["cases"] if c["id"] == case_id))
    case["id"] = f"{case_id}-{mode}"
    case["auxbasis"] = TASK["auxbasis"]
    record = science.prepare_case(case, mode, directory / "inputs", directory / "private", seed=7)
    return Path(record["problem_path"])


class OptimizePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.problem = _prepare(cls.dir)
        cls.options = {**TASK["solver"], "memory_limit_mb": 2048}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_timing_profile_attributes_whole_solve(self):
        report = pipeline.run_profiler(VARIANT, self.problem, self.dir / "timing", python=sys.executable,
                                       options=self.options, numpy_targets=["numpy.linalg.eigh"])
        self.assertEqual(report["mode"], "timing")
        self.assertEqual(report["threads"]["OMP_NUM_THREADS"], "1")
        names = {b["name"]: b for b in report["blocks"]}
        for name in ("solve", "fock_matrix", "coulomb", "exchange_occupied", "numpy.linalg.eigh"):
            self.assertIn(name, names)
        self.assertAlmostEqual(names["solve"]["inclusive_share"], 1.0)
        # Exclusive times partition the solve call.
        self.assertAlmostEqual(sum(b["exclusive_share"] for b in report["blocks"]), 1.0, places=6)
        self.assertEqual(names["fock_matrix"]["calls"], names["coulomb"]["calls"] - 12)  # 12 SAD J builds
        self.assertTrue(report["converged"])

    def test_memory_profile_reports_working_set(self):
        report = pipeline.run_profiler(VARIANT, self.problem, self.dir / "memory", python=sys.executable,
                                       options=self.options, memory=True)
        self.assertEqual(report["mode"], "memory")
        self.assertGreater(report["traced_peak_bytes"], 0)
        solve = next(b for b in report["blocks"] if b["name"] == "solve")
        self.assertGreater(solve["peak_extra_bytes"], 0)
        child = max(b["peak_extra_bytes"] for b in report["blocks"] if b["name"] != "solve")
        self.assertGreaterEqual(solve["peak_extra_bytes"], child)
        self.assertEqual(report["traced_peak_bytes"], solve["peak_extra_bytes"])

    def test_snapshot_replay_accepts_identical_and_rejects_wrong_replacement(self):
        out = self.dir / "snap"
        pipeline.run_profiler(VARIANT, self.problem, out, python=sys.executable, options=self.options,
                              snapshot=["exchange_occupied", "coulomb"], snapshot_max_calls=4)
        manifest = json.loads((out / "snapshots/manifest.json").read_text())
        self.assertTrue(manifest["snapshots"])
        self.assertEqual(manifest["skipped"], {})
        first = json.loads((out / "snapshots" / manifest["snapshots"][0]["file"]).read_text())
        # The DF tensor is referenced, never copied into snapshots.
        self.assertIn({"$problem": "df_factors"}, first["inputs"]["args"])
        same = pipeline.bench([out / "snapshots"], VARIANT, VARIANT, "exchange_occupied", python=sys.executable,
                              output=self.dir / "bench_same", repeat=1)
        self.assertTrue(same["passed"])
        self.assertGreater(same["snapshots"], 1)
        wrong = self.dir / "wrong.py"
        wrong.write_text(VARIANT.read_text().replace("return 2.0 * k", "return 2.0001 * k"))
        bad = pipeline.bench([out / "snapshots"], VARIANT, wrong, "exchange_occupied", python=sys.executable,
                             output=self.dir / "bench_wrong", repeat=1)
        self.assertFalse(bad["passed"])

    def test_compare_outputs_ignores_gauge_dependent_parts(self):
        import numpy as np
        from harness_engineering.optimize import snapshots
        density, factor = np.eye(3), np.ones((3, 2))
        rotated = factor @ np.array([[0.0, 1.0], [-1.0, 0.0]])
        with self.assertRaises(ValueError):
            snapshots._select(density, [0])
        self.assertEqual(snapshots.max_difference(snapshots._select((density, factor), [0]),
                                                  snapshots._select((density, rotated), [0]))[0], 0.0)
        self.assertGreater(snapshots.max_difference((density, factor), (density, rotated))[0], 1.0)

    def test_stage1_boundary_rejects_operator_change(self):
        plan = pipeline.load_plan()
        variants = load_json(ROOT / "harness/optimize/variants/stage1_variants.json")
        self.assertTrue(pipeline.verify_algorithm_boundary(plan, variants)["passed"])
        tampered = self.dir / "tampered.py"
        target = next(v for v in variants if v["name"] == "R3-occK-SADblock")
        tampered.write_text((ROOT / target["path"]).read_text().replace("BLOCK_AUX = 64", "BLOCK_AUX = 32"))
        bad = [dict(v, path=str(tampered)) if v is target else v for v in variants]
        result = pipeline.verify_algorithm_boundary(plan, bad)
        self.assertFalse(result["passed"])
        self.assertIn("R3-occK-SADblock: source differs from the template rendering", result["reasons"])

    def test_stage2_operator_check_rejects_trajectory_or_loose_bench(self):
        plan = pipeline.load_plan()
        previous = {"candidate_sha256": "prev"}
        cases = [{"case_id": "a", "scf_cycles": 10, "candidate_energy": -1.0},
                 {"case_id": "b", "scf_cycles": 12, "candidate_energy": -2.0}]
        gate_prev = {"cases": cases}
        bench = {"function": "jk_occupied", "passed": True, "tolerance": {"atol": 1e-10, "rtol": 1e-12},
                 "original_sha256": "prev", "compared_outputs": "all", "snapshots": 4, "aggregate_speedup": 1.2}
        same = pipeline.operator_level_check(plan, previous, {"cases": copy.deepcopy(cases)}, gate_prev,
                                             [bench], ["jk_occupied"])
        self.assertTrue(same["passed"], same["reasons"])
        moved = copy.deepcopy(cases)
        moved[1]["scf_cycles"] = 11
        self.assertFalse(pipeline.operator_level_check(plan, previous, {"cases": moved}, gate_prev,
                                                       [bench], ["jk_occupied"])["passed"])
        loose = dict(bench, tolerance={"atol": 1e-3, "rtol": 1e-12})
        self.assertFalse(pipeline.operator_level_check(plan, previous, {"cases": cases}, gate_prev,
                                                       [loose], ["jk_occupied"])["passed"])
        # A float32 operator may use the FP32 rounding tolerance, nothing looser.
        fp32 = dict(bench, function="jk_occupied32", tolerance={"atol": 1e-6, "rtol": 1e-5})
        self.assertTrue(pipeline.operator_level_check(plan, previous, {"cases": cases}, gate_prev,
                                                      [fp32], ["jk_occupied32"])["passed"])
        unbenched = pipeline.operator_level_check(plan, previous, {"cases": cases}, gate_prev, [], ["jk_occupied"])
        self.assertFalse(unbenched["passed"])
        stale = dict(bench, original_sha256="older")
        self.assertFalse(pipeline.operator_level_check(plan, previous, {"cases": cases}, gate_prev,
                                                       [stale], ["jk_occupied"])["passed"])

    def test_milestones_need_generated_program_and_medium_case(self):
        plan = pipeline.load_plan()
        plan = copy.deepcopy(plan)
        plan["output_root"] = str(self.dir / "opt")
        small = [f"{c['id']}-{m}" for c in TASK["cases"] for m in ("exact", "df")]
        runs = self.dir / "evidence"

        def write(name, mode, sha, cases, status="accepted"):
            path = runs / name
            path.mkdir(parents=True)
            (path / "result.json").write_text(json.dumps({
                "schema": single.SINGLE_SCHEMA, "mode": mode, "status": status, "candidate_sha256": sha,
                "cases": [{"case_id": c, "status": "passed", "metrics": dict(metrics)} for c in cases]}))

        metrics = {key: 0.0 for key in TASK["tolerances"]}

        write("supplied", "supplied_candidate", "aaa", small + ["water8-ccpvtz-df"])
        status = pipeline.milestone_status(plan, [runs])
        self.assertFalse(status["M1"]["met"])  # a supplied program does not count as harness-generated
        write("generated", "generated", "bbb", small)
        status = pipeline.milestone_status(plan, [runs])
        self.assertTrue(status["M1"]["met"])
        self.assertFalse(status["M2"]["met"])
        write("medium", "supplied_candidate", "bbb", small + ["water8-ccpvtz-df"])
        status = pipeline.milestone_status(plan, [runs])
        self.assertTrue(status["M2"]["met"])
        self.assertFalse(status["S1"]["met"])
        # Evidence that only met a looser, older density tolerance no longer counts.
        metrics["density_max_abs"] = 1e-7
        write("generated_loose", "generated", "ccc", small)
        status = pipeline.milestone_status(plan, [runs / "generated_loose"])
        self.assertFalse(status["M1"]["met"])


if __name__ == "__main__":
    unittest.main()
