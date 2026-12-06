"""Progress cannot confuse old/synthetic completions with the scheduled research run."""

import json
from pathlib import Path
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.model_status import MODEL_FILES, code_hashes, read_progress


class ModelStatusTests(unittest.TestCase):
    def test_progress_ignores_different_inputs_and_rejects_missing_completed_artifacts(self):
        root = ROOT/"_output/verification"/("model_status_"+uuid.uuid4().hex)

        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(value, stream)

        for name in MODEL_FILES:
            path = root/"src/gkx"/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture only", encoding="utf-8")
        panel = root/"fixture_panel.json"
        write(panel, {"identity_sha256": "panel_fixture"})
        run = root/"_output/model_scheduling/fixture"
        write(run/"inputs_submitted.json", {"job_id": "123"})
        write(run/"cpu_submitted.json", {"job_id": "456"})
        write(run/"cpu_cases.json", {"panel_report": str(panel), "protocol_sha256": "protocol_fixture",
              "gpu_probe_job_id": "789", "pilot_only": True, "cases": [{"year": 1987, "model": "RF"}]})
        identity = {"panel_identity": "another_panel", "protocol_sha256": "protocol_fixture",
                    "year": 1987, "model": "RF", "code": code_hashes(root)}
        report = {"complete": True, "formal_run": True, "source_origin": "original_wrds_rebuild",
                  "identity": identity, "checkpoint_file": "fit.pkl", "forecast_file": "forecast.parquet"}
        outputs = root/"_output/annual_models/RF/1987/fixture"
        write(outputs/"complete_old.json", report)
        self.assertEqual(read_progress(root, "123")["completed_cases"], 0)
        identity["panel_identity"] = "panel_fixture"
        write(outputs/"complete_current.json", report)
        with self.assertRaisesRegex(ValueError, "missing/invalid artifact"):
            read_progress(root, "123")
        (outputs/"fit.pkl").write_bytes(b"fixture only")
        (outputs/"forecast.parquet").write_bytes(b"fixture only")
        progress = read_progress(root, "123")
        self.assertEqual(progress["completed_cases"], 1)
        self.assertEqual(progress["cases"][0]["log"], str(run/"cpu-456_0.log"))
        self.assertFalse(progress["final_artifact_hashes_verified"])
