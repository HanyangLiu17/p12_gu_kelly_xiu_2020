"""Runtime recovery cannot count a timeout as success or duplicate live work."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from gkx.artifacts import file_sha256
from gkx.cpu_recovery import cpu_job_name
from gkx.glm_lineage import SOLVER, matching_forecasts
import start_glm_checkpoint_retry as launcher
from start_glm_checkpoint_retry import require_timeout, wait_for_slot


class GlmRetryTests(unittest.TestCase):
    def test_zero_exit_code_cannot_override_timeout_or_other_states(self):
        def run(state):
            return lambda *a, **k: SimpleNamespace(returncode=0, stdout=f"42|{state}|0:0\n", stderr="")
        self.assertEqual(require_timeout("42", run=run("TIMEOUT"))["state"], "TIMEOUT")
        for state in ["RUNNING", "COMPLETED", "FAILED"]:
            with self.assertRaisesRegex(ValueError, "exact Slurm TIMEOUT"):
                require_timeout("42", run=run(state))
        with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
            require_timeout("42", run=lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="fixture query failure"))

    def test_legacy_glm_and_two_existing_allocations_both_block_retry(self):
        plan = {"panel_identity": "fixture_panel", "protocol_sha256": "fixture_protocol"}
        own = cpu_job_name(plan, {"year": 1987, "model": "GLM+H"})
        plan["live_cpu_names"] = [own, "fixture_gbrt", "fixture_ols"]
        replies = iter([f"42|{own}|RUNNING|fixture_node\n",
                        "43|fixture_gbrt|RUNNING|fixture_node\n44|fixture_ols|PENDING|Resources\n",
                        "43|fixture_gbrt|RUNNING|fixture_node\n"])
        sleeps = []
        def run(command, **kwargs):
            self.assertEqual(command[0], "squeue")
            return SimpleNamespace(returncode=0, stdout=next(replies), stderr="")
        wait_for_slot(plan, run=run, sleep=sleeps.append)
        self.assertEqual(sleeps, [30, 30])

    def fixture(self):
        root = ROOT/"_output/verification"/("glm_lineage_fixture_"+uuid.uuid4().hex)
        (root/"config").mkdir(parents=True)
        protocol_path = root/"config/estimation_protocol.json"
        protocol_path.write_bytes((ROOT/"config/estimation_protocol.json").read_bytes())
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        grid = np.logspace(protocol["penalty_log10_start"], protocol["penalty_log10_end"], protocol["penalty_points"])[::-1]
        directory = root/"_output/annual_models/GLMpH/1987/fixture"
        directory.mkdir(parents=True)
        path = directory/"complete_fixture.json"
        value = {"complete": True, "formal_run": True, "source_origin": "original_wrds_rebuild", "fixture_only": True,
            "identity": {"solver": SOLVER, "model": "GLM+H", "year": 1987, "panel_identity": "fixture_panel",
                         "protocol_sha256": file_sha256(protocol_path), "code": {"fixture.py": "fixture"}},
            "selection": {"full_row_certificates_verified": True, "test_data_used_for_selection": False,
                "validation_refitted_into_training": False, "candidates": [
                    {"parameters": {"lambda": float(lam)}, "stationarity": 1e-8, "iterations": 100,
                     "full_row_certificate_verified": True} for lam in grid]}}
        path.write_text(json.dumps(value), encoding="utf-8")
        return root, path, value

    def test_all_grid_points_and_original_tolerance_are_required(self):
        root, path, value = self.fixture()
        sha = value["identity"]["protocol_sha256"]
        with patch("gkx.glm_lineage.base_matches", return_value=[]), \
             patch("gkx.glm_lineage.implementation_hashes", return_value={"fixture.py": "fixture"}):
            self.assertEqual(len(matching_forecasts(root, "fixture_panel", sha, 1987, "GLM+H")), 1)
            value["selection"]["candidates"][-1]["stationarity"] = 1e-5
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "full-row certificates"):
                matching_forecasts(root, "fixture_panel", sha, 1987, "GLM+H")
            value["selection"]["candidates"].pop()
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "complete-grid"):
                matching_forecasts(root, "fixture_panel", sha, 1987, "GLM+H")

    def test_competing_completed_implementations_are_never_selected_by_performance(self):
        root, path, value = self.fixture()
        with patch("gkx.glm_lineage.base_matches", return_value=[("fixture_legacy", {"fixture_only": True})]), \
             patch("gkx.glm_lineage.implementation_hashes", return_value={"fixture.py": "fixture"}):
            with self.assertRaisesRegex(ValueError, "Competing completed"):
                matching_forecasts(root, "fixture_panel", value["identity"]["protocol_sha256"], 1987, "GLM+H")

    def test_rejected_runtime_never_starts_a_background_session_or_compute_task(self):
        root, _, value = self.fixture()
        sha = value["identity"]["protocol_sha256"]
        source_path = root/"fixture_source/plan.json"
        source_path.parent.mkdir()
        source_path.write_text(json.dumps({"fixture_only": True}), encoding="utf-8")
        (source_path.parent/"cpu_cases.json").write_text(json.dumps({"cases": [launcher.CASE],
            "protocol_file": str(root/"config/estimation_protocol.json"), "protocol_sha256": sha}), encoding="utf-8")
        input_path = root/"fixture_input_receipt.json"
        input_path.write_text(json.dumps({"fixture_only": True}), encoding="utf-8")
        witness = root/"_output/cpu_recovery/fixture_failed/stages/cpu_0000/attempt_fixture/worker_started.json"
        witness.parent.mkdir(parents=True)
        witness.write_text(json.dumps({"slurm_job_id": "42", "case": launcher.CASE,
                                      "panel_identity": "fixture_panel"}), encoding="utf-8")
        frozen = [*launcher.RECOVERY_FILES, "scripts/start_ols_apg_budget.py", "src/gkx/numerical_protocols.py",
                  "scripts/start_glm_checkpoint_retry.py", *["src/gkx/"+name for name in launcher.EXTRA_FILES]]
        for name in frozen:
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic fixture only; never executed\n", encoding="utf-8")
        source = {"panel_identity": "fixture_panel", "protocol_file_sha256": sha,
                  "resources": {"cpu": {"partition": "caslake", "cpus": 8, "memory": "64G", "time": "12:00:00"}}}
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            if command[:2] == ["tmux", "has-session"]:
                return SimpleNamespace(returncode=1, stdout="", stderr="")
            if command[0] == "sbatch" and "--test-only" in command:
                return SimpleNamespace(returncode=1, stdout="", stderr="fixture runtime rejected")
            raise AssertionError("No real allocation or new tmux session may follow a rejected dry run")
        args = SimpleNamespace(panel_job="1", inputs_job="2", failed_job="42", hours=24, resume=False)
        with patch.object(launcher, "ROOT", root), patch.object(launcher, "os", SimpleNamespace(name="posix")), \
             patch.object(launcher.shutil, "which", return_value="fixture_executable"), \
             patch.object(launcher, "source_and_upstream", return_value=(input_path, {}, source_path, source, {})), \
             patch.object(launcher, "completed", return_value=None), \
             patch.object(launcher, "validate_cpu_plan", return_value={"protocol_sha256": sha}), \
             patch.object(launcher, "require_timeout", return_value={"job_id": "42", "state": "TIMEOUT"}), \
             patch.object(launcher, "legacy_hashes", return_value={"fixture.py": "fixture"}), \
             patch.object(launcher, "implementation_hashes", return_value={"fixture.py": "fixture"}), \
             patch.object(launcher.subprocess, "run", side_effect=run):
            with self.assertRaisesRegex(RuntimeError, "requested runtime failed"):
                launcher.launch(args)
        self.assertEqual(len(calls), 2)
        plan = json.loads(next((root/"_output/cpu_recovery").glob("*/plan.json")).read_text(encoding="utf-8"))
        self.assertEqual(plan["resources"]["time"], "24:00:00")
        self.assertEqual(plan["protocol_sha256"], sha)
        self.assertEqual(plan["cases"], [launcher.CASE])


if __name__ == "__main__":
    unittest.main()
