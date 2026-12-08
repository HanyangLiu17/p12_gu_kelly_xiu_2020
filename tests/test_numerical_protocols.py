"""A solver budget cannot silently alter the statistical experiment or old fits."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from types import SimpleNamespace
import uuid

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from gkx.artifacts import file_sha256
from gkx.forecast_lineage import FAST_SOLVER
from gkx.fast_huber_runs import fit_huber_candidates
from gkx.numerical_protocols import create_budget_policy, matching_forecasts, validate_budget_policy
from gkx.slurm_submission import read_json, write_new
import start_ols_apg_budget
from start_ols_apg_budget import upstream_end


class NumericalPolicyTests(unittest.TestCase):
    def fixture(self):
        root = ROOT/"_output/verification"/("numerical_policy_fixture_"+uuid.uuid4().hex)
        (root/"config").mkdir(parents=True)
        base_path = root/"config/estimation_protocol.json"
        base_path.write_bytes((ROOT/"config/estimation_protocol.json").read_bytes())
        path = create_budget_policy(root, 50000, authorization="synthetic test only")
        return root, base_path, path

    def test_only_cap_changes_and_original_file_is_retained(self):
        root, base_path, path = self.fixture()
        original_bytes = base_path.read_bytes()
        sha = file_sha256(base_path)
        policy, derived = validate_budget_policy(path, root, sha)
        base = read_json(base_path)
        self.assertEqual({key for key in base if base[key] != derived[key]}, {"huber_max_iterations"})
        self.assertEqual(derived["huber_stationarity_tolerance"], 1e-7)
        self.assertEqual(policy["algorithm"], "unchanged_cached_APG")
        self.assertEqual(create_budget_policy(root, 50000), path)
        self.assertEqual(base_path.read_bytes(), original_bytes)

    def test_even_a_rehashed_policy_cannot_loosen_tolerance_or_change_tuning(self):
        for key, value in [("huber_stationarity_tolerance", 1e-5), ("penalty_points", 2), ("huber_delta_quantile", .99)]:
            root, base_path, path = self.fixture()
            policy = read_json(path)
            derived_path = Path(policy["derived_protocol_file"])
            derived = read_json(derived_path)
            derived[key] = value
            derived_path.write_text(json.dumps(derived), encoding="utf-8")
            policy["derived_protocol_sha256"] = file_sha256(derived_path)
            path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only the iteration cap"):
                validate_budget_policy(path, root, file_sha256(base_path))

    def test_other_models_never_use_ols_budget_exceptions(self):
        root, base_path, _ = self.fixture()
        with patch("gkx.numerical_protocols.base_matches", return_value=[("fixture", {"fixture_only": True})]) as baseline:
            result = matching_forecasts(root, "fixture_panel", file_sha256(base_path), 1987, "NN1")
        self.assertEqual(len(result), 1)
        self.assertEqual(baseline.call_count, 1)

    def test_larger_budget_keeps_an_already_converged_apg_fit_identical(self):
        root, base_path, path = self.fixture()
        _, derived = validate_budget_policy(path, root, file_sha256(base_path))
        rng = np.random.default_rng(328)
        xt, xv = rng.normal(size=(140, 4)).astype("float32"), rng.normal(size=(75, 4)).astype("float32")
        yt, yv = .03*xt[:, 0]+rng.normal(0, .08, 140), .03*xv[:, 0]+rng.normal(0, .08, 75)
        yt[0] += 2
        with threadpool_limits(limits=1):
            original_fit, original = fit_huber_candidates("OLS+H", xt, yt, xv, yv, read_json(base_path))
            extended_fit, extended = fit_huber_candidates("OLS+H", xt, yt, xv, yv, derived)
        np.testing.assert_array_equal(original_fit.predict(xv), extended_fit.predict(xv))
        self.assertEqual(original["selected_parameters"], extended["selected_parameters"])
        self.assertEqual(original["candidates"], extended["candidates"])

    def fake_matches(self, base_sha, derived_sha, *, stationarity=1e-8, baseline_exists=False):
        report = {"fixture_only": True, "identity": {"solver": FAST_SOLVER}, "selection": {"candidates": [
            {"stationarity": stationarity, "iterations": 17000, "full_row_certificate_verified": True}]}}
        def matches(root, panel, protocol_sha, year, model):
            if protocol_sha == derived_sha or (baseline_exists and protocol_sha == base_sha):
                return [(Path("fixture_model_report.json"), report)]
            return []
        return matches

    def test_completed_budget_fit_requires_original_full_row_tolerance(self):
        root, base_path, path = self.fixture()
        sha = file_sha256(base_path)
        derived_sha = read_json(path)["derived_protocol_sha256"]
        with patch("gkx.numerical_protocols.base_matches", side_effect=self.fake_matches(sha, derived_sha)):
            self.assertEqual(len(matching_forecasts(root, "fixture_panel", sha, 1987, "OLS+H")), 1)
        with patch("gkx.numerical_protocols.base_matches", side_effect=self.fake_matches(sha, derived_sha, stationarity=1.42e-6)):
            with self.assertRaisesRegex(ValueError, "convergence certificate"):
                matching_forecasts(root, "fixture_panel", sha, 1987, "OLS+H")

    def test_two_completed_budgets_cannot_be_selected_by_test_performance(self):
        root, base_path, path = self.fixture()
        sha = file_sha256(base_path)
        with patch("gkx.numerical_protocols.base_matches", side_effect=self.fake_matches(
                sha, read_json(path)["derived_protocol_sha256"], baseline_exists=True)):
            with self.assertRaisesRegex(ValueError, "Multiple completed OLS"):
                matching_forecasts(root, "fixture_panel", sha, 1987, "OLS+H")

    def test_dependency_does_not_release_for_an_older_ended_run_or_partial_report(self):
        root, _, _ = self.fixture()
        upstream = root/"fixture_upstream"
        upstream.mkdir()
        path = upstream/"plan.json"
        write_new(path, {"fixture_only": True})
        plan = {"upstream_plan": str(path), "upstream_plan_sha256": file_sha256(path),
                "upstream_launch_utc": "2026-12-08T07:41:33+00:00"}
        write_new(upstream/"controller_end_old.json", {"created_utc": "2026-12-07T00:00:00+00:00", "complete": False})
        (upstream/"controller_end_partial.json").write_text("{", encoding="utf-8")
        self.assertIsNone(upstream_end(plan))
        write_new(upstream/"controller_end_current.json", {"created_utc": "2026-12-08T11:00:00+00:00", "complete": True})
        self.assertTrue(upstream_end(plan)[2]["complete"])
        with path.open("a", encoding="utf-8") as stream:
            stream.write("changed fixture")
        with self.assertRaisesRegex(ValueError, "being awaited changed"):
            upstream_end(plan)

    def test_ols_waits_for_current_cpu_run_and_keeps_the_original_worker(self):
        for returncode in [0, 1]:
            self.check_controller_dependency(returncode)

    def check_controller_dependency(self, returncode):
        root, base_path, policy_path = self.fixture()
        policy = read_json(policy_path)
        plan_path = root/"fixture_budget_plan.json"
        plan = {"panel_identity": "fixture_panel", "base_protocol_sha256": file_sha256(base_path),
                "protocol_sha256": policy["derived_protocol_sha256"], "numerical_budget_policy": str(policy_path),
                "upstream_plan": "fixture_upstream_plan"}
        write_new(plan_path, plan)
        ending = root/"fixture_upstream_end.json"
        write_new(ending, {"complete": True})
        args = SimpleNamespace(plan=plan_path, resume=False)
        events = []
        @contextmanager
        def guard(path):
            events.append("locked")
            yield
        with patch.object(start_ols_apg_budget, "ROOT", root), \
             patch.object(start_ols_apg_budget, "validate_cpu_plan", return_value=plan), \
             patch.object(start_ols_apg_budget, "upstream_end", side_effect=[None, ("now", ending, {"complete": True})]), \
             patch.object(start_ols_apg_budget.time, "sleep", side_effect=lambda _: events.append("waited")), \
             patch.object(start_ols_apg_budget, "submission_lock", side_effect=guard), \
             patch.object(start_ols_apg_budget, "matching_forecasts", return_value=[]), \
             patch.object(start_ols_apg_budget.subprocess, "run", return_value=SimpleNamespace(returncode=returncode)) as run:
            with self.assertRaises(SystemExit) as exit_result:
                start_ols_apg_budget.controller(args)
        self.assertEqual(exit_result.exception.code, returncode)
        self.assertEqual(events, ["waited", "locked"])
        self.assertEqual(run.call_count, 1)
        command = run.call_args[0][0]
        self.assertEqual(command, [sys.executable, "-u", str(root/"scripts/recover_cpu_models.py"),
                                   "--controller", "--plan", str(plan_path)])
        self.assertTrue(read_json(root/"upstream_finished.json")["upstream_success"])
        if returncode:
            ending_path = next(root.glob("controller_end_*.json"))
            self.assertFalse(read_json(ending_path)["complete"])


if __name__ == "__main__":
    unittest.main()
