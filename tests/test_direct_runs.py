"""Direct orchestration is bounded, resumes safely, and never needs real Slurm."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from gkx.artifacts import file_sha256
from gkx.direct_runs import RESOURCES, check_worker_result, execute_stage, run_lanes, srun_command, validate_plan
from gkx.slurm_submission import read_json, write_new
import train_annual


class DirectRunTests(unittest.TestCase):
    def fixture(self):
        root = ROOT/"_output/verification"/("direct_fixture_"+uuid.uuid4().hex)
        root.mkdir(parents=True)
        files = {}
        for name in ["panel_report", "protocol_file", "gpu_environment_report"]:
            path = root/f"{name}_fixture.json"
            write_new(path, {"fixture_only": True})
            files[name], files[f"{name}_sha256"] = str(path), file_sha256(path)
        marker = root/"fixture_code.txt"
        marker.write_text("fixture only", encoding="utf-8")
        plan = {**files, "source_origin": "original_wrds_rebuild", "panel_identity": "not_empirical_fixture",
                "project_root": str(root), "resources": RESOURCES, "cpu_python": "fixture-cpu-python",
                "gpu_python": "fixture-gpu-python", "frozen_code": {marker.name: file_sha256(marker)}, "model_code": {}}
        plan_path = root/"plan.json"
        write_new(plan_path, plan)
        return root, plan_path, plan

    def test_srun_allocations_keep_resource_limits_and_explicit_compute_workers(self):
        root, _, plan = self.fixture()
        cpu = srun_command(plan, "cpu", "fixture_cpu", ["--kind", "cpu"])
        gpu = srun_command(plan, "gpu", "fixture_gpu", ["--kind", "gpu"])
        self.assertEqual(cpu[0], "srun")
        self.assertIn("--cpus-per-task=8", cpu)
        self.assertIn("--mem=64G", cpu)
        self.assertIn("--ntasks=1", cpu)
        self.assertNotIn("--gres=gpu:1", cpu)
        self.assertIn("--gres=gpu:1", gpu)
        self.assertIn("fixture-gpu-python", gpu)
        self.assertIn(str(root/"scripts/direct_worker.py"), cpu)
        self.assertFalse(any("sbatch" in value for value in cpu+gpu))

    def test_lanes_enforce_concurrency_and_stop_only_the_failing_lane(self):
        active, peak, guard = {"cpu": 0, "gpu": 0}, {"cpu": 0, "gpu": 0}, threading.Lock()

        def execute(kind, case):
            with guard:
                active[kind] += 1
                peak[kind] = max(peak[kind], active[kind])
            time.sleep(.01)
            with guard:
                active[kind] -= 1
            return (kind, case)

        results, errors = run_lanes({"cpu": list(range(8)), "gpu": list(range(5))}, execute)
        self.assertEqual(len(set(results)), 13)
        self.assertEqual(errors, [])
        self.assertLessEqual(peak["cpu"], 2)
        self.assertEqual(peak["gpu"], 1)

        def fail_cpu(kind, case):
            if kind == "cpu":
                raise ValueError("fixture failure")
            return (kind, case)

        results, errors = run_lanes({"cpu": list(range(40)), "gpu": list(range(5))}, fail_cpu)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(result[0] == "gpu" for result in results))
        self.assertLessEqual(len(errors), 2)

    def input_runner(self, root, plan, calls, fail=False):
        def run(command, **kwargs):
            calls.append(command)
            if command[0] == "squeue":
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            self.assertEqual(command[0], "srun")
            if fail:
                kwargs["stdout"].write(b"fixture allocation failure\n")
                return SimpleNamespace(returncode=1)
            attempt = Path(command[command.index("--attempt")+1])
            data = attempt/"fixture_inputs.json"
            write_new(data, {"complete": True, "identity": {"panel_identity": plan["panel_identity"]}})
            receipt = attempt/"fixture_input_receipt.json"
            write_new(receipt, {"complete": True, "panel_report": plan["panel_report"], "inputs_report": str(data)})
            write_new(attempt/"worker_result.json", {"complete": True, "slurm_job_id": "42", "panel_identity": plan["panel_identity"],
                      "output_report": str(receipt), "output_report_sha256": file_sha256(receipt)})
            kwargs["stdout"].write(b"fixture completed\n")
            return SimpleNamespace(returncode=0)
        return run

    def test_completed_stage_replay_allocates_nothing_and_frozen_code_change_blocks_new_work(self):
        root, path, plan = self.fixture()
        calls = []
        runner = self.input_runner(root, plan, calls)
        value = execute_stage(path, root, "inputs", "inputs", run=runner)
        self.assertEqual(value["slurm_job_id"], "42")
        count = len(calls)
        self.assertEqual(execute_stage(path, root, "inputs", "inputs", run=runner), value)
        self.assertEqual(len(calls), count)
        with (root/"fixture_code.txt").open("a", encoding="utf-8") as stream:
            stream.write("changed fixture")
        with self.assertRaisesRegex(ValueError, "Implementation changed"):
            execute_stage(path, root, "cpu", "cpu_0000", run=runner)
        self.assertEqual(len(calls), count)

    def test_failed_attempt_stays_on_disk_and_resume_requires_explicit_flag(self):
        root, path, plan = self.fixture()
        calls = []
        failed = self.input_runner(root, plan, calls, fail=True)
        with self.assertRaisesRegex(RuntimeError, "fixture allocation failure"):
            execute_stage(path, root, "inputs", "inputs", run=failed)
        old = next((root/"stages/inputs").glob("attempt_*/worker.log"))
        original = old.read_bytes()
        good = self.input_runner(root, plan, calls)
        with self.assertRaisesRegex(RuntimeError, "--resume"):
            execute_stage(path, root, "inputs", "inputs", run=good)
        self.assertEqual(execute_stage(path, root, "inputs", "inputs", run=good, resume=True)["slurm_job_id"], "42")
        self.assertEqual(old.read_bytes(), original)
        self.assertEqual(sum(command[0] == "srun" for command in calls), 2)

    def test_model_receipt_cannot_substitute_another_panel_or_case(self):
        root, _, plan = self.fixture()
        report = root/"fixture_model_report.json"
        case = {"model": "RF", "year": 1987}
        write_new(report, {"complete": True, "formal_run": True, "source_origin": "original_wrds_rebuild",
                  "identity": {"panel_identity": "different_fixture", "protocol_sha256": plan["protocol_file_sha256"], "code": {}, **case}})
        result = root/"fixture_worker_result.json"
        write_new(result, {"complete": True, "panel_identity": plan["panel_identity"], "output_report": str(report),
                  "output_report_sha256": file_sha256(report)})
        with self.assertRaisesRegex(ValueError, "differs"):
            check_worker_result(result, plan, case)

    def test_batch_and_direct_case_wrapper_pass_the_same_estimation_inputs(self):
        root, _, plan = self.fixture()
        stage = root/"_output/training_inputs"
        stage.mkdir(parents=True)
        write_new(stage/"job-42.json", {"complete": True, "panel_report": plan["panel_report"], "inputs_report": "fixture_inputs.json"})
        spec = root/"fixture_cases.json"
        write_new(spec, {"panel_report": plan["panel_report"], "inputs_job_id": "42", "protocol_file": plan["protocol_file"],
                         "protocol_sha256": plan["protocol_file_sha256"], "cases": [{"year": 1987, "model": "OLS-3+H"}]})
        with patch.object(train_annual, "ROOT", root), patch.object(train_annual, "run_annual", return_value=root/"fixture_only_result.json") as fit, \
             patch.dict(train_annual.os.environ, {"SLURM_CPUS_PER_TASK": "8"}):
            self.assertEqual(train_annual.run_case(spec, 0), root/"fixture_only_result.json")
            self.assertEqual(fit.call_args.args[:4], (plan["panel_report"], "fixture_inputs.json", 1987, "OLS-3+H"))
            self.assertEqual(fit.call_args.kwargs["threads"], 8)
            self.assertEqual(fit.call_args.kwargs["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
