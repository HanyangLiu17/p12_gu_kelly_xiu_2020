"""Submission failures retain evidence and cannot cause a blind duplicate retry."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.slurm_submission import parsable_job_id, submission_lock, submit_stage, write_new


class SlurmSubmissionTests(unittest.TestCase):
    def fixture(self, legacy=False):
        root = ROOT/"_output/verification"/("slurm_submission_"+uuid.uuid4().hex)
        directory = root/"_output/model_scheduling/current_fixture"
        directory.mkdir(parents=True)
        command = ["sbatch", "--parsable", f"--chdir={root}", f"--output={directory}/inputs-%j.log", "fixture.sbatch"]
        if legacy:
            write_new(directory/"inputs_started.json", {"command": command, "created_utc": datetime.now(timezone.utc).isoformat()})
        return root, directory, command

    def runner(self, root, directory, calls, *, accounting="", live="", control=None, actual_code=0, actual_stdout="7777\n", actual_stderr="", accounting_error=""):
        def run(command, **kwargs):
            calls.append(command)
            if command[0] == "squeue":
                return SimpleNamespace(returncode=0, stdout=live, stderr="")
            if command[0] == "scontrol":
                value = (control or {}).get(command[-1])
                return SimpleNamespace(returncode=0 if value else 1, stdout=f"JobId={command[-1]} StdOut={value} WorkDir={root}" if value else "", stderr="Unknown job" if not value else "")
            if command[0] == "sacct":
                self.assertFalse(any("StdOut" in value for value in command))
                if "-j" in command:
                    return SimpleNamespace(returncode=0, stdout="64604480|COMPLETED\n", stderr="")
                return SimpleNamespace(returncode=1 if accounting_error else 0, stdout=accounting, stderr=accounting_error)
            if command[0] == "sbatch":
                if "--test-only" in command:
                    return SimpleNamespace(returncode=0, stdout="", stderr="Fixture preflight passed\n")
                return SimpleNamespace(returncode=actual_code, stdout=actual_stdout, stderr=actual_stderr)
            raise AssertionError(f"Unexpected fixture command: {command}")
        return run

    def submit(self, root, directory, command, runner, recover=False):
        return submit_stage(directory, "inputs", command, cwd=root, job_name="p12-model-inputs", anchor_job="64604480",
                            recover=recover, run=runner, progress=lambda message: None)

    def test_failed_response_is_saved_and_recovery_keeps_the_original_marker(self):
        root, directory, command = self.fixture()
        calls = []
        failed = self.runner(root, directory, calls, actual_code=1, actual_stdout="", actual_stderr="sbatch: error: controller rejected this request\n")
        with self.assertRaisesRegex(RuntimeError, "Full response"):
            self.submit(root, directory, command, failed)
        marker = (directory/"inputs_started.json").read_bytes()
        response_path = next(directory.glob("inputs_attempt_*.result.json"))
        response = json.loads(response_path.read_text(encoding="utf-8"))
        self.assertIn("controller rejected", response["stderr"])
        self.assertEqual(response["returncode"], 1)
        with self.assertRaisesRegex(RuntimeError, "--recover-submission"):
            self.submit(root, directory, command, failed)
        successful = self.runner(root, directory, calls)
        self.assertEqual(self.submit(root, directory, command, successful, recover=True), "7777")
        self.assertEqual((directory/"inputs_started.json").read_bytes(), marker)
        self.assertTrue(response_path.is_file())
        self.assertEqual(len(list(directory.glob("inputs_attempt_*.result.json"))), 2)
        before = len(calls)
        self.assertEqual(self.submit(root, directory, command, successful), "7777")
        self.assertEqual(len(calls), before)

    def test_live_accepted_job_is_reconciled_without_another_sbatch(self):
        root, directory, command = self.fixture(legacy=True)
        calls = []
        runner = self.runner(root, directory, calls, live="8888|PENDING|p12-model-inputs\n",
                             accounting=f"8888|p12-model-inputs|PENDING|2026-12-06T00:00:00|{root}\n",
                             control={"8888": str(directory/"inputs-8888.log")})
        self.assertEqual(self.submit(root, directory, command, runner, recover=True), "8888")
        self.assertFalse(any(call[0] == "sbatch" for call in calls))

    def test_finished_unrecorded_job_and_broken_accounting_block_retry(self):
        for accounting_error in ["", "fixture accounting unavailable"]:
            root, directory, command = self.fixture(legacy=True)
            calls = []
            runner = self.runner(root, directory, calls,
                                 accounting=f"9999|p12-model-inputs|COMPLETED|2026-12-06T00:00:00|{root}\n",
                                 accounting_error=accounting_error)
            with self.assertRaisesRegex(RuntimeError, "requires review"):
                self.submit(root, directory, command, runner, recover=True)
            self.assertFalse(any(call[0] == "sbatch" for call in calls))
            self.assertTrue((directory/"inputs_started.json").is_file())

    def test_older_logged_panel_job_does_not_block_a_distinct_run_set(self):
        root, directory, command = self.fixture(legacy=True)
        old = root/"_output/model_scheduling/older_fixture"
        old.mkdir()
        write_new(old/"inputs_submitted.json", {"job_id": "64602120", "stage": "inputs"})
        calls = []
        runner = self.runner(root, directory, calls,
                             accounting=f"64602120|p12-model-inputs|FAILED|2026-12-05T00:00:00|{root}\n")
        self.assertEqual(self.submit(root, directory, command, runner, recover=True), "7777")
        self.assertEqual(sum(call[0] == "sbatch" and "--test-only" not in call for call in calls), 1)

    def test_a_saved_success_can_recover_after_the_final_receipt_write_was_interrupted(self):
        root, directory, command = self.fixture(legacy=True)
        write_new(directory/"inputs_attempt_fixture.result.json", {"command": command, "returncode": 0, "stdout": "12345;fixture-cluster\n", "stderr": ""})
        calls = []
        runner = self.runner(root, directory, calls)
        self.assertEqual(self.submit(root, directory, command, runner), "12345")
        self.assertEqual(calls, [])
        self.assertIsNone(parsable_job_id("123\n456\n"))

    def test_concurrent_submission_lock_is_released_without_removing_its_file(self):
        root, directory, _ = self.fixture()
        path = directory/"fixture_submission.lock"
        with submission_lock(path):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                with submission_lock(path):
                    self.fail("A second submission acquired an already-held lock.")
        self.assertTrue(path.is_file())
        with submission_lock(path):
            self.assertTrue(path.is_file())
