"""Reviewed forecast exclusions preserve past holdings and cannot bypass the audit."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"tests"))
from gkx.artifacts import file_sha256
from gkx.formation_audit import validate_formation_history
from gkx.formation_policy import POLICY, CASE_FIELDS, filter_reviewed_formations, reviewed_keep_mask, require_formation_approval
from gkx.panel_build import assemble_year
from test_panel_build import fixture


def market_fixture():
    inputs = fixture()
    december = inputs[0].copy()
    december["date"] = pd.to_datetime(["1986-12-31"]*2)
    december["nameendt"] = pd.to_datetime(["1988-12-31", "1986-12-31"])
    december["dlstdt"] = pd.to_datetime([None, "1986-12-31"])
    december["dlstcd"] = [np.nan, 233.]
    november = december.copy()
    november["asof_month"] = "1986-11"
    november["date"] = pd.to_datetime(["1986-11-28"]*2)
    november["dlstdt"], november["dlstcd"] = pd.NaT, np.nan
    inputs[0] = pd.concat([november, december], ignore_index=True)
    inputs[4] = pd.concat([inputs[4], inputs[4].iloc[[0]].assign(month="1986-11")], ignore_index=True)
    inputs[6] = pd.concat([inputs[6], pd.DataFrame({"permno": [1, 2], "target_month": ["1986-12"]*2,
                                                  "realized_return": [.05, -.4]})], ignore_index=True)
    cases = december.loc[december.permno.eq(2), CASE_FIELDS].copy()
    dates = pd.Series(pd.to_datetime(["1986-11-28", "1986-12-31"]), index=["1986-11", "1986-12"])
    return inputs, cases, dates


class FormationPolicyTests(unittest.TestCase):
    def test_rebuild_preserves_delisting_month_outcome_and_recomputes_month_end_cross_sections(self):
        inputs, cases, dates = market_fixture()
        source = inputs[0]
        original = source.copy(deep=True)
        before, _, before_coverage = assemble_year(*inputs)
        inputs[0], excluded = filter_reviewed_formations(inputs[0], cases, dates)
        after, raw, after_coverage = assemble_year(*inputs)
        self.assertEqual(len(before), 4)
        self.assertEqual(len(after), 3)
        self.assertEqual(excluded[["permno", "target_month"]].values.tolist(), [[2, "1987-01"]])
        past = after.loc[after.permno.eq(2) & after.target_month.eq("1986-12")]
        self.assertAlmostEqual(past.y_true.iloc[0], -.41)
        surviving = after.loc[after.permno.eq(1) & after.target_month.eq("1987-01")]
        self.assertEqual(surviving.beta.iloc[0], 0.)  # rerank the one remaining formation stock
        self.assertAlmostEqual(surviving.y_true.iloc[0], .08)
        self.assertEqual(raw.loc[raw.asof_month.eq("1986-12"), "indmom"].iloc[0], 1.)
        self.assertEqual(raw.loc[raw.asof_month.eq("1986-11"), "indmom"].tolist(), [1.5, 1.5])
        self.assertEqual(int(before_coverage.labels.sum()), int(after_coverage.labels.sum()))
        self.assertEqual(len(source), 4)
        pd.testing.assert_frame_equal(source, original)

    def test_policy_uses_only_reviewed_status_dates_and_requires_confirmation(self):
        inputs, cases, dates = market_fixture()
        frame = inputs[0]
        original = frame.copy(deep=True)
        keep = reviewed_keep_mask(frame, cases, dates)
        frame["future_y"] = [np.nan, -.99, .99, 3.]
        np.testing.assert_array_equal(reviewed_keep_mask(frame, cases, dates), keep)
        pd.testing.assert_frame_equal(frame.drop(columns="future_y"), original)
        altered = cases.copy()
        altered["dlstcd"] = 100.
        altered_frame = frame.copy()
        altered_frame.loc[~keep, "dlstcd"] = 100.
        with self.assertRaisesRegex(ValueError, "Only the reviewed"):
            reviewed_keep_mask(altered_frame, altered, dates)
        altered = cases.assign(nameendt=pd.Timestamp("1987-01-15"))
        with self.assertRaisesRegex(ValueError, "differ"):
            reviewed_keep_mask(frame, altered, dates)
        proposal = {"formation_eligibility": {"status": "awaiting_user_confirmation", "policy": POLICY,
                                              "parent_panel_identity": "fixture", "reviewed_audit_filename": "fixture.json"}}
        with self.assertRaisesRegex(ValueError, "awaiting user confirmation"):
            require_formation_approval(proposal, "fixture", "fixture.json")
        proposal["formation_eligibility"]["status"] = "approved"
        self.assertEqual(require_formation_approval(proposal, "fixture", "fixture.json")["policy"], POLICY)
        with self.assertRaises(ValueError):
            require_formation_approval(proposal, "another_panel", "fixture.json")

    def test_final_audit_checks_actual_policy_keys_and_rejects_an_extra_omission(self):
        inputs, cases, dates = market_fixture()
        raw = inputs[0]
        retained, _ = filter_reviewed_formations(raw, cases, dates)
        root = ROOT/"_output/verification"/("formation_gate_"+uuid.uuid4().hex)
        key = "a"*64
        directory = root/"_data/market_prepared"/key[:24]
        directory.mkdir(parents=True)
        (directory/"market_complete_fixture.json").write_text(json.dumps(
            {"market_complete": True, "identity_sha256": key, "identity": {"fixture_only": True}}), encoding="utf-8")
        cases_path = root/"reviewed_fixture.parquet"
        with cases_path.open("xb") as stream:
            cases.to_parquet(stream, index=False)
        actual_cache = SimpleNamespace(key="child_fixture", read=lambda *args, **kwargs: retained[["permno", "asof_month"]].copy())
        report = {"identity": {"market_identity": key, "formation_policy": POLICY, "reviewed_cases_file": str(cases_path),
                               "reviewed_cases_sha256": file_sha256(cases_path)},
                  "first_target_month": "1986-12", "last_target_month": "1987-01", "yearly": [{"year": 1986}]}
        panel = SimpleNamespace(report=report, cache=actual_cache)
        market = SimpleNamespace(key=key, read=lambda *args, **kwargs: raw[CASE_FIELDS].copy())
        source = SimpleNamespace(read=lambda *args, **kwargs: pd.DataFrame({"date": dates.to_numpy()}))
        with patch("gkx.formation_audit.ArtifactStore", return_value=market), patch("gkx.formation_audit.RawStore", return_value=source):
            path = validate_formation_history(panel, root)
            value = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(value["passed"])
            self.assertTrue(value["actual_formation_keys_verified"])
            self.assertEqual(value["needs_review_stock_months"], 0)
            actual_cache.read = lambda *args, **kwargs: retained[["permno", "asof_month"]].iloc[:2].copy()
            with self.assertRaisesRegex(ValueError, "exact declared policy"):
                validate_formation_history(panel, root)
