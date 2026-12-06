"""CPU recovery must not restart live work or erase failed attempts."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.artifacts import file_sha256
from gkx.cpu_recovery import check_legacy_cpu_lane, execute_cpu_case, recovery_command
from gkx.slurm_submission import read_json, write_new


class CpuRecoveryTests(unittest.TestCase):
    def fixture(self):
        root = ROOT/"_output/verification"/("cpu_recovery_fixture_"+uuid.uuid4().hex)
        root.mkdir(parents=True)
        source = {"source_origin": "original_wrds_rebuild", "frozen_code": {}}
        for name in ["panel_report", "protocol_file", "gpu_environment_report"]:
            path = root/f"fixture_{name}.json"
            write_new(path, {"fixture_only": True})
            source[name], source[f"{name}_sha256"] = str(path), file_sha256(path)
        source_path = root/"fixture_original_plan.json"
        write_new(source_path, source)
        plan = {"source_plan": str(source_path), "source_plan_sha256": file_sha256(source_path),
            "panel_identity": "fixture_panel", "protocol_sha256": "fixture_protocol", "frozen_code": {}, "solver_code": {},
            "project_root": str(root), "python": "fixture_python", "resources": {"cpus": 8, "memory": "64G", "time": "12:00:00"},
            "cases": [{"year": 1987, "model": "ENet+H"}]}
        for label in ["source_run_set", "input_receipt"]:
            path = root/f"fixture_{label}.json"
            write_new(path, {"fixture_only": True})
            plan[label], plan[f"{label}_sha256"] = str(path), file_sha256(path)
        plan_path = root/"plan.json"
        write_new(plan_path, plan)
        return root, source_path, plan_path, plan

    def test_recovery_refuses_a_live_legacy_cpu_allocation(self):
        root, source, _, plan = self.fixture()
        def run(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout="42|fixture_cpu|RUNNING|fixture_node\n", stderr="")
        with self.assertRaisesRegex(RuntimeError, "still active"):
            check_legacy_cpu_lane(source, plan, root, run=run)

    def test_empty_queue_without_a_recorded_cpu_failure_is_not_enough_to_restart(self):
        root, source, _, plan = self.fixture()
        def run(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with self.assertRaisesRegex(RuntimeError, "No recorded original CPU failure"):
            check_legacy_cpu_lane(source, plan, root, run=run)
        old = source.parent/"stages/cpu_0003/attempt_fixture"
        old.mkdir(parents=True)
        write_new(old/"client_result.json", {"returncode": 143, "fixture_only": True})
        self.assertEqual(check_legacy_cpu_lane(source, plan, root, run=run)["original_failed_attempts"], 1)

    def test_completed_forecast_is_reused_without_a_compute_allocation(self):
        root, _, path, _ = self.fixture()
        completed = root/"fixture_completed_forecast.json"
        write_new(completed, {"fixture_only": True})
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            self.assertEqual(command[0], "squeue")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch("gkx.cpu_recovery.implementation_hashes", return_value={}), \
             patch("gkx.cpu_recovery.find_completed", return_value=completed):
            value = execute_cpu_case(path, root, 0, run=run)
            self.assertTrue(value["reused_existing_forecast"])
            before = len(calls)
            self.assertEqual(execute_cpu_case(path, root, 0, run=run), value)
            self.assertEqual(len(calls), before)
        self.assertFalse(any(command[0] == "srun" for command in calls))

    def test_retry_preserves_failed_log_and_uses_same_resources_without_gpu(self):
        root, _, path, plan = self.fixture()
        calls, completed = [], [None]
        def run(command, **kwargs):
            calls.append(command)
            if command[0] == "squeue":
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            kwargs["stdout"].write(b"synthetic CPU failure; no Slurm contacted\n")
            return SimpleNamespace(returncode=1)
        with patch("gkx.cpu_recovery.implementation_hashes", return_value={}), \
             patch("gkx.cpu_recovery.find_completed", side_effect=lambda *args: completed[0]):
            with self.assertRaisesRegex(RuntimeError, "synthetic CPU failure"):
                execute_cpu_case(path, root, 0, run=run)
            log = next((root/"stages/cpu_0000").glob("attempt_*/worker.log"))
            original = log.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "--resume"):
                execute_cpu_case(path, root, 0, run=run)
            self.assertEqual(log.read_bytes(), original)
            self.assertEqual(sum(command[0] == "srun" for command in calls), 1)
            command = recovery_command(plan, path, root/"fixture_attempt", 0)
            self.assertIn("--cpus-per-task=8", command)
            self.assertIn("--mem=64G", command)
            self.assertIn("--time=12:00:00", command)
            self.assertFalse(any("--gres" in arg for arg in command))


if __name__ == "__main__":
    unittest.main()
