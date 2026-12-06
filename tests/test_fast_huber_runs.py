"""Candidate selection and formal lineage remain comparable to the frozen fit."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.annual_models import fit_annual_model
from gkx.artifacts import file_sha256
from gkx.fast_huber_runs import fit_huber_candidates
from gkx.forecast_lineage import FAST_SOLVER, matching_forecasts, verify_forecast


class FastAnnualTests(unittest.TestCase):
    def test_all_huber_models_retain_full_grid_train_only_fit_and_validation_selection(self):
        protocol = json.loads((ROOT/"config/estimation_protocol.json").read_text(encoding="utf-8"))
        rng = np.random.default_rng(129)
        xt, xv = rng.normal(size=(160, 3)).astype("float32"), rng.normal(size=(90, 3)).astype("float32")
        yt, yv = .04*xt[:, 0]+rng.normal(0, .08, 160), .04*xv[:, 0]+rng.normal(0, .08, 90)
        yt[:3] += 1
        for name in ["OLS+H", "ENet+H", "GLM+H"]:
            with threadpool_limits(limits=1):
                reference, original = fit_annual_model(name, xt, yt, xv, yv, protocol, seed=protocol["seed"]+1987)
                fitted, actual = fit_huber_candidates(name, xt, yt, xv, yv, protocol)
            self.assertEqual(actual["selected_parameters"], original["selected_parameters"])
            self.assertEqual([item["parameters"] for item in actual["candidates"]], [item["parameters"] for item in original["candidates"]])
            self.assertEqual(len(actual["candidates"]), 1 if name == "OLS+H" else 10)
            self.assertFalse(actual["test_data_used_for_selection"])
            self.assertFalse(actual["validation_refitted_into_training"])
            self.assertTrue(actual["full_row_certificates_verified"])
            self.assertTrue(all(item["stationarity"] <= protocol["huber_stationarity_tolerance"] for item in actual["candidates"]))
            np.testing.assert_allclose(fitted.predict(xv), reference.predict(xv), atol=1e-5)
            np.testing.assert_allclose([item["validation_mse"] for item in actual["candidates"]],
                                       [item["validation_mse"] for item in original["candidates"]], atol=1e-8)

    def test_lineage_never_relabels_legacy_runs_or_selects_a_second_fit_by_performance(self):
        root = ROOT/"_output/verification"/("lineage_fixture_"+uuid.uuid4().hex)
        directory = root/"_output/annual_models/OLSpH/1987/fixture"
        directory.mkdir(parents=True)
        fit, forecast = directory/"fixture_fit.txt", directory/"fixture_forecast.txt"
        fit.write_text("not an empirical checkpoint", encoding="utf-8")
        forecast.write_text("not empirical predictions", encoding="utf-8")
        value = {"complete": True, "formal_run": True, "source_origin": "original_wrds_rebuild", "fixture_only": True,
            "identity": {"model": "OLS+H", "year": 1987, "panel_identity": "fixture_panel", "protocol_sha256": "fixture_protocol",
                         "code": {"legacy_fixture.py": "legacy"}}, "checkpoint_file": fit.name, "forecast_file": forecast.name,
            "files_sha256": {path.name: file_sha256(path) for path in [fit, forecast]}}
        first = directory/"complete_fixture_legacy.json"
        first.write_text(json.dumps(value), encoding="utf-8")

        def hashes(root, solver=None):
            return {"legacy_fixture.py": "legacy", **({"new_fixture.py": "new"} if solver else {})}

        with patch("gkx.forecast_lineage.implementation_hashes", side_effect=hashes):
            matches = matching_forecasts(root, "fixture_panel", "fixture_protocol", 1987, "OLS+H")
            self.assertEqual(len(matches), 1)
            self.assertNotIn("solver", matches[0][1]["identity"])
            verify_forecast(*matches[0])
            value["identity"] = {**value["identity"], "solver": FAST_SOLVER, "code": hashes(root, FAST_SOLVER)}
            value["selection"] = {"full_row_certificates_verified": True}
            second = directory/"complete_fixture_fast.json"
            second.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Multiple matching"):
                matching_forecasts(root, "fixture_panel", "fixture_protocol", 1987, "OLS+H")
            self.assertEqual(json.loads(first.read_text(encoding="utf-8"))["identity"]["code"], hashes(root))
            with forecast.open("a", encoding="utf-8") as stream:
                stream.write("changed fixture")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                verify_forecast(first, json.loads(first.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
