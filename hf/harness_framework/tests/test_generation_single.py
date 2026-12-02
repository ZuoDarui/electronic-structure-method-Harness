"""Single-shot accuracy gate: one program per run, small molecules, PySCF references.

Uses the real PySCF reference worker, the real worker process and the real
verifier on two tiny molecules. The model is replaced by an explicit double.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from harness_engineering.generation import single
from harness_engineering.generation.generator import GenerationError
from harness_engineering.generation.storage import load_json


ROOT = Path(__file__).resolve().parents[1]
GOOD = (ROOT / "tests/fixtures/rhf_numpy_solution.py").read_text()
TASK = load_json(ROOT / "harness/generation/rhf_small_accuracy.json")
EXECUTION = {"cpu_executor": "subprocess", "allow_unisolated_host_execution": True,
             "python": sys.executable, "timeout_s": 120}


def small_task(directory, ids=("h2-sto3g", "water-631gs")):
    spec = copy.deepcopy(TASK)
    spec["cases"] = [case for case in spec["cases"] if case["id"] in ids]
    path = Path(directory) / "task.json"
    path.write_text(json.dumps(spec))
    return path


class Generator:
    calls = []

    def __init__(self, source=None, error=None):
        self.source, self.error = source, error

    def factory(self, config):
        owner = self

        class Bound:
            def generate(self, context, output_dir):
                Generator.calls.append(copy.deepcopy(context))
                if owner.error:
                    raise GenerationError(*owner.error)
                return {"files": [{"path": "solution.py", "content": owner.source}],
                        "rationale": "test", "expected_effect": "test"}
        return Bound()


class SingleShotTests(unittest.TestCase):
    def setUp(self):
        Generator.calls = []
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.task = small_task(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def run_with(self, source=None, error=None, name="run", **kwargs):
        generator = Generator(source, error)
        runner = single.SingleShotRun(self.dir / name, generator_factory=generator.factory)
        return runner.run(self.task, execution_config=EXECUTION,
                          generation_config={"model": "test-model"}, **kwargs)

    def test_correct_program_accepted_with_exactly_one_generation(self):
        result = self.run_with(GOOD)
        self.assertEqual(result["status"], "accepted", result["reasons"])
        self.assertEqual(len(Generator.calls), 1)
        self.assertEqual(result["case_count"], 4)  # 2 molecules x exact/df
        self.assertTrue((self.dir / "run/accepted/solution.py").is_file())
        self.assertLess(result["max_metrics"]["energy_max_abs"], 1e-8)
        report = (self.dir / "run/report.md").read_text()
        self.assertIn("h2-sto3g-exact", report)

    def test_model_context_has_no_references_gpu_or_speed_gate(self):
        self.run_with(GOOD)
        context = json.dumps(Generator.calls[0])
        self.assertNotIn("reference.npz", context)
        self.assertNotIn("private", context)
        self.assertIn("backend is always the string 'numpy'", Generator.calls[0]["contract"])
        self.assertNotIn("dev_feedback", Generator.calls[0])

    def test_wrong_exchange_is_rejected_not_repaired(self):
        wrong = GOOD.replace("return problem[\"hcore\"] + j - 0.5 * k", "return problem[\"hcore\"] + j - 0.45 * k")
        self.assertNotEqual(wrong, GOOD)
        result = self.run_with(wrong)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(len(Generator.calls), 1)
        self.assertTrue(any("energy_max_abs" in reason for reason in result["reasons"]))
        self.assertFalse((self.dir / "run/accepted").exists())

    def test_wrong_jk_definition_is_rejected(self):
        wrong = GOOD.replace('"prqs,rs->pq"', '"pqrs,rs->pq"')
        result = self.run_with(wrong)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(any("jk_max_abs" in reason for reason in result["reasons"]))

    def test_crashing_program_is_a_scientific_rejection(self):
        crash = GOOD.replace("def solve(problem, options, backend):",
                             "def solve(problem, options, backend):\n    raise ValueError('boom')\n\ndef _unused(problem, options, backend):")
        result = self.run_with(crash)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(all(case["status"] == "failed" for case in result["cases"]))

    def test_fake_convergence_flag_rejected(self):
        lazy = GOOD.replace('max_cycle = int(options.get("max_cycle", 100))', "max_cycle = 1")
        result = self.run_with(lazy)
        self.assertEqual(result["status"], "rejected")

    def test_forbidden_import_is_generation_failure(self):
        result = self.run_with("import os\n" + GOOD)
        self.assertEqual(result["status"], "generation_failed")
        self.assertFalse((self.dir / "run/cases").exists())

    def test_api_failure_does_not_retry_with_a_second_program(self):
        result = self.run_with(error=("network_error", "test outage"))
        self.assertEqual(result["status"], "generation_failed")
        self.assertEqual(len(Generator.calls), 1)

    def test_previous_run_feedback_is_public_only(self):
        wrong = GOOD.replace("- 0.5 * k", "- 0.45 * k")
        self.run_with(wrong, name="first")
        Generator.calls = []
        self.run_with(GOOD, name="second", previous_run=self.dir / "first")
        context = Generator.calls[0]
        self.assertEqual(context["dev_feedback"]["status"], "rejected")
        self.assertIn("0.45", context["current_source"])
        self.assertNotIn("reference", json.dumps(context["dev_feedback"]).replace("reference_", ""))

    def test_supplied_candidate_skips_model(self):
        path = self.dir / "solution.py"
        path.write_text(GOOD)
        result = single.SingleShotRun(self.dir / "supplied").run(
            self.task, execution_config=EXECUTION, candidate_source=path)
        self.assertEqual(result["status"], "accepted", result["reasons"])
        self.assertEqual(result["mode"], "supplied_candidate")

    def test_output_directory_must_be_new(self):
        (self.dir / "used").mkdir()
        (self.dir / "used/x").write_text("x")
        with self.assertRaises(ValueError):
            single.SingleShotRun(self.dir / "used").run(self.task, execution_config=EXECUTION,
                                                        candidate_source=self.dir / "x")


class SpecLimitTests(unittest.TestCase):
    def test_default_task_is_small_and_numpy_only(self):
        spec = single.validate_accuracy_spec(TASK)
        self.assertEqual(spec["accuracy_only"]["backend"], "numpy")
        self.assertGreaterEqual(len(spec["cases"]), 10)
        self.assertEqual(spec["generation"]["max_rounds"], 1)

    def test_large_molecule_rejected_before_any_computation(self):
        spec = copy.deepcopy(TASK)
        spec["cases"] = [{"id": "big", "atom": "; ".join(f"H 0 0 {i}" for i in range(20)), "basis": "sto-3g"}]
        with self.assertRaisesRegex(ValueError, "small-molecule limit"):
            single.validate_accuracy_spec(spec)

    def test_nao_limit_enforced_after_reference_preparation(self):
        spec = copy.deepcopy(TASK)
        spec["accuracy_only"]["max_nao"] = 5
        spec["cases"] = [case for case in spec["cases"] if case["id"] == "water-631gs"]
        with tempfile.TemporaryDirectory() as directory:
            task = Path(directory) / "task.json"
            task.write_text(json.dumps(spec))
            source = Path(directory) / "solution.py"
            source.write_text(GOOD)
            result = single.SingleShotRun(Path(directory) / "run").run(
                task, execution_config=EXECUTION, candidate_source=source)
        self.assertEqual(result["status"], "invalid_task")
        self.assertTrue(any("exceeds the small-molecule limit" in r for r in result["reasons"]))

    def test_gpu_backend_not_allowed(self):
        spec = copy.deepcopy(TASK)
        spec["accuracy_only"]["backend"] = "cupy"
        with self.assertRaises(ValueError):
            single.validate_accuracy_spec(spec)

    def test_subprocess_executor_requires_explicit_opt_in(self):
        with self.assertRaises(ValueError):
            single.make_executor({"cpu_executor": "subprocess"})


class LargeSystemTests(unittest.TestCase):
    """Optional catalog systems: present, pinned, DF only, and never run unless named."""

    def setUp(self):
        Generator.calls = []
        self.catalog = single.load_large_catalog()

    def test_catalog_lists_water_clusters_and_alkanes_pinned_to_repo_xyz(self):
        ids = [system["id"] for system in self.catalog["systems"]]
        self.assertEqual(ids, ["water8-ccpvtz", "water16-ccpvtz", "water32-ccpvtz", "water64-ccpvtz",
                               "water128-ccpvtz", "c21h44-ccpvtz", "c43h88-ccpvtz", "c86h174-ccpvtz",
                               "c172h346-ccpvtz"])
        cases = single.large_system_cases(self.catalog, ids)  # verifies every sha256 pin and atom count
        self.assertEqual([case["natm"] for case in cases], [24, 48, 96, 192, 384, 65, 131, 260, 518])
        self.assertTrue(all(case["integral_modes"] == ["df"] and case["basis"] == "cc-pvtz" for case in cases))

    def test_default_task_has_no_large_systems(self):
        task = single.with_large_systems(TASK, [])
        self.assertEqual(task, TASK)
        self.assertFalse(any(case.get("tier") == single.LARGE_TIER for case in task["cases"]))

    def test_selection_adds_only_named_systems_in_df_mode(self):
        from harness_engineering.generation.spec import expand_cases
        task = single.with_large_systems(TASK, ["water8", "c21h44-ccpvtz", "water8"])
        spec = single.validate_accuracy_spec(task)
        self.assertEqual(task["large_systems"]["selected"], ["water8-ccpvtz", "c21h44-ccpvtz"])
        ids = [case["id"] for case in expand_cases(spec)]
        self.assertIn("water8-ccpvtz-df", ids)
        self.assertNotIn("water8-ccpvtz-exact", ids)
        self.assertEqual(len(ids), 2 * len(TASK["cases"]) + 2)

    def test_unknown_system_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown large system"):
            single.with_large_systems(TASK, ["water256"])

    def test_large_system_cannot_request_exact_mode(self):
        task = single.with_large_systems(TASK, ["water8"])
        task["cases"][-1]["integral_modes"] = ["exact"]
        with self.assertRaisesRegex(ValueError, "DF mode only"):
            single.validate_accuracy_spec(task)

    def test_case_modes_must_be_subset_of_campaign_modes(self):
        from harness_engineering.generation.spec import validate_spec
        spec = copy.deepcopy(TASK)
        spec["integral_modes"] = ["exact"]
        spec["cases"][0]["integral_modes"] = ["df"]
        with self.assertRaisesRegex(ValueError, "subset"):
            validate_spec(spec)

    def test_infeasible_memory_is_invalid_task_before_any_work(self):
        task = single.with_large_systems(TASK, ["water8"])  # default 2048 MB < ~4 GB trusted reference
        with tempfile.TemporaryDirectory() as directory:
            run = single.SingleShotRun(Path(directory) / "run", generator_factory=Generator(GOOD).factory)
            result = run.run(task, execution_config=EXECUTION, generation_config={"model": "test"})
            self.assertFalse((Path(directory) / "run/prepared.json").exists())
        self.assertEqual(result["status"], "invalid_task")
        self.assertTrue(any("water8-ccpvtz" in reason and "GB" in reason for reason in result["reasons"]))
        self.assertEqual(Generator.calls, [])

    def test_reference_options_and_catalog_nao_are_enforced(self):
        calls = []

        class Science:
            @staticmethod
            def prepare_case(case, mode, *args, **kwargs):
                calls.append((case["id"], kwargs))
                return {"id": case["id"], "identity": {"nao": 1 if case.get("tier") else 2}}

        task = single.apply_overrides(single.with_large_systems(copy.deepcopy(TASK), ["water8"]),
                                      memory_limit_mb=8000, reference_timeout_s=3600, reference_threads=4)
        task["cases"] = [case for case in task["cases"] if case["id"] in {"h2-sto3g", "water8-ccpvtz"}]
        with tempfile.TemporaryDirectory() as directory:
            run = single.SingleShotRun(Path(directory) / "run", science_module=Science,
                                       generator_factory=Generator(GOOD).factory)
            result = run.run(task, execution_config=EXECUTION, generation_config={"model": "test"})
        self.assertEqual(result["status"], "invalid_task")
        self.assertTrue(any("differs from the catalog nao=464" in reason for reason in result["reasons"]))
        large = [kwargs for case_id, kwargs in calls if case_id == "water8-ccpvtz-df"]
        self.assertEqual(large, [{"seed": large[0]["seed"], "memory_limit_mb": 8000, "timeout_s": 3600, "threads": 4}])
        self.assertTrue(all("threads" not in kwargs for case_id, kwargs in calls if case_id.startswith("h2")))

    def test_model_sees_scale_but_not_large_coordinates(self):
        spec = single.validate_accuracy_spec(single.with_large_systems(TASK, ["c21h44"]))
        prompt = single._public_prompt(spec)
        large = [case for case in prompt["cases"] if case["id"] == "c21h44-ccpvtz"][0]
        self.assertNotIn("atom", large)
        self.assertEqual((large["nao"], large["naux"]), (1246, 1513))
        contract = single.accuracy_contract(spec)
        self.assertIn("nao=1246", contract)
        self.assertNotIn("large molecules are NOT assessed", contract)
        self.assertIn("large molecules are NOT assessed", single.accuracy_contract(single.validate_accuracy_spec(TASK)))

    def test_catalog_sizes_match_pyscf(self):
        try:
            from pyscf import df, gto
        except ImportError:
            self.skipTest("PySCF not installed")
        for case in single.large_system_cases(self.catalog, ["water8", "c21h44"]):
            mol = gto.M(atom=case["atom"], basis=case["basis"], verbose=0)
            self.assertEqual(mol.nao_nr(), case["nao"])
            self.assertEqual(df.addons.make_auxmol(mol, self.catalog["auxbasis"]).nao_nr(), case["naux"])


if __name__ == "__main__":
    unittest.main()
