"""Whole-panel timing/ranking tests with explicitly labeled hand-built fixtures."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.accounting_cleaning import normalize_statements
from gkx.characteristic_schema import CHARACTERISTICS, MACROS, MONTHLY
from gkx.panel_build import assemble_year, financial_features, realized_monthly_returns
from gkx.wrds_sources import SOURCES


def fixture():
    annual_dates = pd.date_range("1980-12-31", "1986-12-31", freq="YE")
    q_dates = pd.date_range("1980-03-31", "1986-12-31", freq="QE")
    annuals, quarters = [], []
    for key, currency in [("A", "USD"), ("B", "CAD")]:
        a = pd.DataFrame(10., index=range(len(annual_dates)), columns=SOURCES["annual"].columns)
        for col, value in {"gvkey": key, "datadate": annual_dates, "fyear": annual_dates.year,
                           "curcd": currency, "at": 100., "sale": 50., "xsga": 5., "csho": 10.,
                           "prcc_f": 10., "sich": 3500., "naicsh": 333.}.items():
            a[col] = value
        q = pd.DataFrame(5., index=range(len(q_dates)), columns=SOURCES["quarterly"].columns)
        for col, value in {"gvkey": key, "datadate": q_dates, "fyearq": q_dates.year, "fqtr": q_dates.quarter,
                           "curcdq": currency, "rdq": q_dates+pd.Timedelta(days=25), "atq": 100.}.items():
            q[col] = value
        annuals.append(a)
        quarters.append(q)
    a, _ = normalize_statements(pd.concat(annuals, ignore_index=True), "annual")
    q, _ = normalize_statements(pd.concat(quarters, ignore_index=True), "quarterly", a)
    cpi = pd.Series(100., index=pd.period_range("1980-01", "1986-12", freq="M"))
    a = financial_features(a, "annual", currency_policy="usd_statements_only", fiscal_cpi=cpi)
    q = financial_features(q, "quarterly", currency_policy="usd_statements_only")
    market = pd.DataFrame({"permno": [1, 2], "asof_month": ["1986-12"]*2, "sic2": [35]*2,
                           "exchcd": [1, 3], "shrcd": [10, 12], "market_equity": [100e6, 200e6]})
    for name in MONTHLY:
        market[name] = [1., 2.]
    links = pd.DataFrame({"lpermno": [1, 2], "gvkey": ["A", "B"], "linktype": ["LC"]*2,
                          "linkprim": ["P"]*2, "linkdt": ["1980-01-01"]*2, "linkenddt": [None]*2})
    macro = pd.DataFrame({"month": ["1986-12", "1987-01"], "risk_free": [.01, .02]})
    for name in MACROS:
        macro[f"macro_{name}"] = [.1, .2]
    history = pd.DataFrame({"permno": [1, 2], "start": ["1980-01-01", "1987-01-01"], "ending": [None]*2})
    outcomes = pd.DataFrame({"permno": [1, 2], "target_month": ["1987-01"]*2,
                             "realized_return": [.1, np.nan]})
    december = pd.DataFrame({"permno": [1, 2], "december_market_equity": [100e6, 200e6]})
    events = pd.DataFrame({"permno": [1, 2], "gvkey": ["A", "B"], "datadate": pd.to_datetime(["1986-06-30"]*2),
                           "event_known": pd.to_datetime(["1986-07-28"]*2), "ear": [.01, .02], "aeavol": [.2, .4]})
    return [market, a, q, links, macro, history, outcomes, december, events]


class PanelBuildTests(unittest.TestCase):
    def test_full_schema_ranks_all_formation_stocks_and_uses_target_month_risk_free(self):
        ranked, raw, coverage = assemble_year(*fixture())
        self.assertEqual(len(ranked), 2)
        self.assertTrue(set(CHARACTERISTICS).issubset(ranked.columns))
        self.assertTrue(np.isfinite(ranked[list(CHARACTERISTICS)]).all().all())
        self.assertEqual(ranked.beta.tolist(), [-1., 1.])
        self.assertEqual(ranked.sp500.tolist(), [True, False])
        self.assertEqual(ranked.portfolio_eligible.tolist(), [True, False])
        self.assertAlmostEqual(ranked.y_true.iloc[0], .08)
        self.assertTrue(pd.isna(ranked.y_true.iloc[1]))
        self.assertEqual(coverage.stocks.iloc[0], 2)
        self.assertEqual(coverage.labels.iloc[0], 1)
        self.assertEqual(coverage.bm.iloc[0], 1)  # CAD accounting is masked, stock retained
        self.assertEqual(coverage.ear.iloc[0], 2)  # CRSP events are currency-independent
        self.assertTrue(ranked.curcd.eq("CAD").any())
        self.assertTrue((ranked.target_month == "1987-01").all())

    def test_changing_future_returns_cannot_change_the_preprocessing_or_portfolio_inputs(self):
        inputs = fixture()
        before, _, _ = assemble_year(*inputs)
        inputs[6]["realized_return"] = [-.9, .9]
        inputs[4].loc[1, "risk_free"] = .5
        after, _, _ = assemble_year(*inputs)
        columns = [*CHARACTERISTICS, *[f"macro_{name}" for name in MACROS], "sort_bm", "sort_inv", "sp500"]
        pd.testing.assert_frame_equal(before[columns], after[columns])

    def test_delisting_only_labels_are_kept_and_no_future_exchange_filter_is_applied(self):
        monthly = pd.DataFrame({"permno": [1, 2], "date": ["1987-01-30"]*2, "ret": [.1, -.1]})
        events = pd.DataFrame({"permno": [1, 3], "dlstdt": ["1987-01-20"]*2, "dlret": [-.5, -.3]})
        labels = realized_monthly_returns(monthly, events).set_index("permno")
        self.assertAlmostEqual(labels.realized_return.loc[1], -.45)
        self.assertAlmostEqual(labels.realized_return.loc[2], -.1)
        self.assertAlmostEqual(labels.realized_return.loc[3], -.3)

    def test_no_implicit_currency_policy_is_accepted(self):
        with self.assertRaisesRegex(ValueError, "currency policy"):
            financial_features(pd.DataFrame(), "annual", currency_policy=None)

    def test_early_years_without_any_quarterly_source_keep_stocks_and_missingness_audit(self):
        inputs = fixture()
        inputs[2] = inputs[2].iloc[:0]
        inputs[8] = inputs[8].iloc[:0]
        ranked, raw, coverage = assemble_year(*inputs)
        self.assertEqual(len(ranked), 2)
        self.assertTrue(raw.cash.isna().all())
        self.assertTrue(raw.ear.isna().all())
        self.assertTrue(ranked.cash.eq(0).all())
        self.assertEqual(coverage.cash.iloc[0], 0)
