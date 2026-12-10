"""Small regression cases for overlapping Compustat fiscal calendars."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pandas as pd

from gkx.accounting import (
    ANNUAL_FIELDS,
    QUARTERLY_FIELDS,
    _quarter_calendars,
    quarterly_features,
)
from gkx.data import _accounts
from gkx.features import align_accounts


def filing(end, year, quarter, amount, rdq=None, firm="A"):
    row = dict.fromkeys(QUARTERLY_FIELDS, float(amount))
    row.update(
        gvkey=firm, datadate=pd.Timestamp(end), fyearq=year, fqtr=quarter,
        rdq=pd.Timestamp(rdq) if rdq else pd.NaT, atq=100.0,
    )
    return row


def annual(*records):
    return pd.DataFrame(records, columns=["gvkey", "datadate", "fyear"])


class FundqCalendarTest(unittest.TestCase):
    def setUp(self):
        self.q = pd.DataFrame([
            filing("1963-09-30", 1964, 1, 21, "1963-10-25"),
            filing("1963-09-30", 1963, 3, 10, "1964-03-01"),
            filing("1963-12-31", 1964, 2, 43),
            filing("1963-12-31", 1963, 4, 16),
        ])
        self.a = annual(("A", "1962-12-31", 1962), ("A", "1963-08-31", 1963))

    def test_prior_annual_selects_whole_row_and_is_prefix_and_order_invariant(self):
        rows, audit = _quarter_calendars(self.q, self.a)
        self.assertEqual(rows.fqtr.tolist(), [3, 4])
        self.assertEqual(rows.cheq.tolist(), [10.0, 16.0])
        self.assertEqual(rows.rdq.iloc[0], pd.Timestamp("1964-03-01"))
        self.assertTrue(audit.decision.eq("annual_calendar").all())
        self.assertTrue(audit.annual_end.eq(pd.Timestamp("1962-12-31")).all())
        reverse, reversed_audit = _quarter_calendars(
            self.q.iloc[::-1], self.a.iloc[::-1]
        )
        pd.testing.assert_frame_equal(rows, reverse)
        pd.testing.assert_frame_equal(audit, reversed_audit)
        early, early_audit = _quarter_calendars(self.q.iloc[:2], self.a.iloc[:1])
        pd.testing.assert_frame_equal(rows.iloc[:1], early)
        pd.testing.assert_frame_equal(audit.iloc[:1], early_audit)
        other, _ = _quarter_calendars(self.q, annual(("A", "1962-06-30", 1962)))
        self.assertEqual(other.fqtr.tolist(), [1, 2])

    def test_unmatched_or_tied_reports_keep_only_the_key(self):
        tied = self.q.iloc[[1]].copy()
        tied["ibq"] = 999.0
        cases = [
            (self.q.iloc[:2], None, "no_eligible_annual"),
            (self.q.iloc[:2], annual(("A", "1961-12-31", 1961)), "no_eligible_annual"),
            (self.q.iloc[:2], annual(("B", "1962-12-31", 1962)), "no_eligible_annual"),
            (self.q.iloc[:2], annual(("A", "1962-11-30", 1962)),
             "no_regular_projection"),
            (self.q.iloc[:2], annual(("A", "1962-09-30", 1962)), "no_match"),
            (pd.concat([self.q.iloc[:2], tied]), self.a, "multiple_matches"),
        ]
        for q, a, reason in cases:
            with self.subTest(reason=reason):
                rows, audit = _quarter_calendars(q, a)
                self.assertEqual(audit.decision.tolist(), [reason])
                self.assertEqual(len(rows), 1)
                self.assertTrue(
                    rows[["fyearq", "fqtr", "ibq", "rdq", "atq"]].isna().all().all()
                )
                values = quarterly_features(q, a)
                signals = values.drop(columns=["gvkey", "datadate"])
                self.assertTrue(signals.isna().all().all())

    def test_exact_copy_and_unrelated_firm_survive(self):
        clean = self.q.iloc[[1, 3]].assign(gvkey="B")
        identical = pd.concat([clean, clean.iloc[[0]]], ignore_index=True)
        pd.testing.assert_frame_equal(
            quarterly_features(clean), quarterly_features(identical)
        )
        both = quarterly_features(pd.concat([clean, self.q]), self.a)
        pd.testing.assert_frame_equal(
            quarterly_features(clean),
            both.loc[both.gvkey.eq("B")].reset_index(drop=True),
        )

    def test_lags_restart_at_unresolved_period(self):
        days = pd.date_range("1962-03-31", periods=24, freq="QE")
        q = pd.DataFrame([
            filing(d, d.year, d.quarter, i + 1) for i, d in enumerate(days)
        ])
        alt = q.iloc[[7]].copy()
        alt["fqtr"] = 2
        out = quarterly_features(pd.concat([q, alt], ignore_index=True))
        self.assertEqual(len(out), len(days))
        self.assertTrue(pd.isna(out.loc[7, "cash"]))
        self.assertTrue(pd.isna(out.loc[8, "roaq"]))
        self.assertTrue(pd.isna(out.loc[10, "chtx"]))
        self.assertTrue(pd.notna(out.loc[12, "chtx"]))
        self.assertTrue(pd.isna(out.loc[20, "roavol"]))

    def test_announcement_dates_gate_events_and_lags(self):
        q = self.q.copy()
        q.loc[1, "rdq"] = pd.Timestamp("1964-07-01")
        out = quarterly_features(q, self.a)
        self.assertTrue(pd.isna(out.loc[1, "roaq"]))
        panel = pd.DataFrame({
            "permno": [1, 1], "date": pd.to_datetime(["1964-06-30", "1964-07-31"]),
        })
        links = pd.DataFrame({
            "permno": [1], "gvkey": ["A"], "linkprim": ["P"],
            "linkdt": [pd.Timestamp("1960-01-01")], "linkenddt": [pd.NaT],
        })
        observed = align_accounts(panel, out.iloc[:1], links, ["cash"], 4)
        self.assertTrue(pd.isna(observed.cash.iloc[0]))
        self.assertAlmostEqual(observed.cash.iloc[1], 0.1)

    def test_saved_audit(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "fundq_calendar_audit.csv"
            quarterly_features(self.q, self.a, audit_path=target)
            audit = pd.read_csv(target, parse_dates=["selected_rdq"])
            self.assertEqual(audit.source_rows.tolist(), [2, 2])
            self.assertEqual(audit.selected_rdq.iloc[0], pd.Timestamp("1964-03-01"))
            self.assertEqual(audit.expected_fqtr.tolist(), [3, 4])
            self.assertEqual(audit.selected_fqtr.tolist(), [3, 4])

    def test_real_accounts_entry_uses_cached_annual_and_writes_decisions(self):
        annual_input = self.a.copy()
        for field in set(ANNUAL_FIELDS) - set(annual_input):
            annual_input[field] = 10.0
        cache = Mock()
        frames = {"funda": annual_input, "fundq": self.q}
        cache.read.side_effect = lambda table, *args: frames[table].copy()
        with TemporaryDirectory() as directory:
            inputs = Path(directory)
            pd.DataFrame({"date": self.a.datadate, "cpi": 100}).to_csv(
                inputs / "cpi.csv", index=False
            )
            audit_path = inputs / "fundq_calendar_audit.csv"
            _, quarter = _accounts(
                cache, inputs, pd.Period("1957-03"), pd.Period("2016-12"),
                audit_path=audit_path,
            )
            self.assertEqual(quarter.q_end.tolist(), self.q.datadate.unique().tolist())
            self.assertEqual(quarter.q_gvkey.tolist(), ["A", "A"])
            self.assertEqual(quarter.cash.tolist(), [0.10, 0.16])
            decisions = pd.read_csv(audit_path).decision.tolist()
            self.assertEqual(decisions, ["annual_calendar"] * 2)
