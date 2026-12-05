"""Causal fiscal-calendar resolution; no research data or filesystem cleanup."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.accounting_cleaning import normalize_statements, normalization_summary
from gkx.accounting_features import FiscalLags
from gkx.availability import attach_statements


def annual(*rows):
    return pd.DataFrame(rows, columns=["gvkey", "datadate", "fyear", "curcd", "at"])


def quarters():
    return pd.DataFrame({"gvkey": ["A"]*4,
                         "datadate": ["1963-09-30"]*2+["1963-12-31"]*2,
                         "fyearq": [1964, 1963, 1964, 1963], "fqtr": [1, 3, 2, 4],
                         "curcdq": ["USD"]*4, "atq": [21., 10., 43., 16.],
                         "rdq": ["1963-10-25", "1964-03-01", None, None]})


class AccountingCleaningTests(unittest.TestCase):
    def test_prior_public_calendar_selects_whole_row_without_using_future_annual(self):
        a, _ = normalize_statements(annual(("A", "1962-12-31", 1962, "USD", 100.),
                                         ("A", "1963-08-31", 1963, "USD", 200.)), "annual")
        q, audit = normalize_statements(quarters(), "quarterly", a)
        self.assertEqual(q.atq.tolist(), [10., 16.])
        self.assertEqual(q.fqtr.tolist(), [3, 4])
        self.assertEqual(q.rdq.iloc[0], pd.Timestamp("1964-03-01"))
        self.assertEqual(audit.decision.tolist(), ["prior_annual_calendar"]*2)
        self.assertTrue(audit.annual_end.eq(pd.Timestamp("1962-12-31")).all())
        prefix, prefix_audit = normalize_statements(quarters().iloc[:2], "quarterly", a.iloc[:1])
        pd.testing.assert_frame_equal(q.iloc[:1], prefix)
        pd.testing.assert_frame_equal(audit.iloc[:1], prefix_audit)
        reverse, reverse_audit = normalize_statements(quarters().iloc[::-1], "quarterly", a.iloc[::-1])
        pd.testing.assert_frame_equal(q, reverse)
        pd.testing.assert_frame_equal(audit, reverse_audit)

    def test_unresolved_or_tied_versions_are_masked_and_retained_as_filings(self):
        a, _ = normalize_statements(annual(("A", "1962-12-31", 1962, "USD", 100.)), "annual")
        for anchor in [None, a]:
            q = quarters().iloc[:2].copy()
            if anchor is not None:
                q = pd.concat([q, q.iloc[[1]].assign(atq=999.)], ignore_index=True)
            result, audit = normalize_statements(q, "quarterly", anchor)
            self.assertEqual(len(result), 1)
            self.assertFalse(result._statement_usable.iloc[0])
            self.assertTrue(result[["atq", "fyearq", "fqtr", "rdq"]].isna().all().all())
            self.assertEqual(result.available_month.iloc[0], "1964-01")
            self.assertIn(audit.decision.iloc[0], ["no_eligible_annual", "multiple_calendar_matches"])

    def test_exact_copies_and_missing_period_placeholders(self):
        raw = annual(("A", "1980-12-31", 1980, "USD", 10.),
                     ("A", "1980-12-31", 1980, "USD", 10.),
                     ("A", "1981-12-31", np.nan, "USD", 11.))
        original = raw.copy(deep=True)
        result, audit = normalize_statements(raw, "annual")
        pd.testing.assert_frame_equal(raw, original)
        self.assertEqual(len(result), 2)
        self.assertTrue(result._statement_usable.iloc[0])
        self.assertTrue(pd.isna(result["at"].iloc[1]))
        summary = normalization_summary(raw, result, audit, "annual")
        self.assertEqual(summary["raw_duplicate_valid_fiscal_period_rows"], 2)
        self.assertEqual(summary["masked_filings"], 1)
        self.assertFalse(summary["raw_files_changed"])

    def test_unknown_filing_and_calendar_change_prevent_history_crossing(self):
        raw = annual(("A", "1980-12-31", 1980, "USD", 10.),
                     ("A", "1981-12-31", np.nan, "USD", 12.),
                     ("A", "1982-12-31", 1982, "USD", 14.),
                     ("A", "1983-06-30", 1983, "USD", 16.),
                     ("A", "1984-06-30", 1984, "USD", 18.))
        result, audit = normalize_statements(raw, "annual")
        valid = result.loc[result._statement_usable].reset_index(drop=True)
        lag = FiscalLags(valid)
        self.assertTrue(pd.isna(lag("at", 2).iloc[1]))
        self.assertTrue(pd.isna(lag("at").iloc[2]))
        self.assertEqual(lag("at").iloc[3], 16.)
        self.assertIn("fiscal_calendar_break", audit.decision.tolist())

    def test_late_prior_filing_cannot_feed_an_earlier_available_current_filing(self):
        raw = quarters().iloc[[1, 3]].copy()
        raw["rdq"] = ["1964-08-01", None]
        normalized, _ = normalize_statements(raw, "quarterly")
        self.assertTrue(pd.isna(FiscalLags(normalized, quarterly=True)("atq").iloc[1]))
        raw.loc[raw.index[0], "rdq"] = "1964-01-01"
        normalized, _ = normalize_statements(raw, "quarterly")
        self.assertEqual(FiscalLags(normalized, quarterly=True)("atq").iloc[1], 10.)

    def test_invalid_release_date_becomes_unknown_without_discarding_accounting(self):
        raw = quarters().iloc[[1]].copy().assign(rdq="1960-01-01")
        result, audit = normalize_statements(raw, "quarterly")
        self.assertTrue(result._statement_usable.iloc[0])
        self.assertTrue(pd.isna(result.rdq.iloc[0]))
        self.assertEqual(result.available_month.iloc[0], "1964-01")
        self.assertEqual(audit.decision.tolist(), ["release_before_period_end"])

    def test_latest_masked_filing_blocks_fallback_to_an_older_good_filing(self):
        raw = annual(("A", "1980-12-31", 1980, "USD", 10.),
                     ("A", "1981-12-31", np.nan, "USD", 11.))
        normalized, _ = normalize_statements(raw, "annual")
        months = pd.DataFrame({"permno": [1, 1], "asof_month": ["1982-05", "1982-06"]})
        mapping = months.assign(gvkey="A")
        attached = attach_statements(months, mapping, normalized, ["at"], "a", 18)
        self.assertEqual(attached["at"].iloc[0], 10.)
        self.assertTrue(pd.isna(attached["at"].iloc[1]))

    def test_currency_change_restarts_organizational_capital(self):
        from test_accounting_features import annual_fixture, FISCAL_CPI
        from gkx.accounting_features import annual_features
        raw = annual_fixture()
        raw.loc[1, "curcd"] = "CAD"
        result = annual_features(raw, FISCAL_CPI)
        # Only current spending initializes capital in the new currency; no
        # USD capital stock is carried into the CAD reporting regime.
        self.assertTrue(pd.isna(result.orgcap.iloc[1]))  # prior assets also have incompatible currency
        third = raw.iloc[[1]].assign(datadate="1982-12-31", fyear=1982)
        raw = pd.concat([raw, third], ignore_index=True)
        cpi = pd.concat([FISCAL_CPI, pd.Series([120.], index=pd.PeriodIndex(["1982-12"], freq="M"))])
        continued = annual_features(raw, cpi)
        self.assertAlmostEqual(continued.orgcap.iloc[2], ((11/110/.25)*.85+11/120)/120)


if __name__ == "__main__":
    unittest.main()
