"""Isolate unfinished models without changing the experiment or case indexing."""

import json
from pathlib import Path
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from recover_cpu_models import select_run_set
from gkx.artifacts import file_sha256
from gkx.direct_runs import CPU_MODELS


class CpuRecoverySelectionTests(unittest.TestCase):
    def fixture(self):
        root = ROOT/"_output/verification"/("cpu_subset_fixture_"+uuid.uuid4().hex)
        root.mkdir(parents=True)
        spec = {"fixture_only": True, "inputs_job_id": "fixture_input_job", "protocol_sha256": "fixture_protocol",
                "cases": [{"model": model, "year": 1987} for model in CPU_MODELS]}
        original = root/"fixture_original_cases.json"
        original.write_text(json.dumps(spec), encoding="utf-8")
        return root, spec, original

    def test_subset_preserves_data_protocol_case_order_and_the_original_file(self):
        root, spec, original = self.fixture()
        before = original.read_bytes()
        path, subset = select_run_set(spec, ["GBRT+H", "RF", "GLM+H"], root, original)
        self.assertNotEqual(path, original)
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(subset["cases"], [{"model": name, "year": 1987} for name in ["GLM+H", "RF", "GBRT+H"]])
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["cases"][1]["model"], "RF")
        self.assertEqual(subset["inputs_job_id"], spec["inputs_job_id"])
        self.assertEqual(subset["protocol_sha256"], spec["protocol_sha256"])
        self.assertEqual(subset["parent_run_set_sha256"], file_sha256(original))
        self.assertEqual(select_run_set(spec, ["GBRT+H", "RF", "GLM+H"], root, original), (path, subset))

    def test_default_recovery_keeps_all_eight_original_models(self):
        root, spec, original = self.fixture()
        self.assertEqual(select_run_set(spec, None, root, original), (original, spec))

    def test_neural_unknown_and_duplicated_model_names_are_rejected(self):
        root, spec, original = self.fixture()
        for names in [["NN1"], ["GLM+H", "GLM+H"], [], ["not_a_model"]]:
            with self.assertRaisesRegex(ValueError, "distinct known CPU models"):
                select_run_set(spec, names, root, original)


if __name__ == "__main__":
    unittest.main()
