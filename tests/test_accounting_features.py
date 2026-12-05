"""Hand-calculated accounting and fiscal-gap examples; no empirical inputs."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.accounting_features import annual_features, book_equity, lag_fiscal, quarterly_features
from gkx.wrds_sources import SOURCES

FISCAL_CPI = pd.Series([100., 110.], index=pd.PeriodIndex(["1980-12", "1981-12"], freq="M"))

def annual_fixture():
    f = pd.DataFrame(np.nan, index=range(2), columns=SOURCES["annual"].columns)
    f["gvkey"], f["curcd"] = "000001", "USD"
    f["datadate"], f["fyear"] = ["1980-12-31", "1981-12-31"], [1980, 1981]
    values = {"at": [100., 120.], "act": [50., 70.], "che": [10., 15.],
              "lct": [25., 30.], "dlc": [5., 6.], "txp": [2., 3.], "dp": [3., 4.],
              "ib": [8., 10.], "ni": [8., 10.], "ceq": [60., 70.], "seq": [70., 80.],
              "pstk": [10., 10.], "pstkrv": [12., 12.], "pstkl": [11., 11.], "txditc": [5., 5.],
              "csho": [20., 20.], "prcc_f": [5., 5.], "sale": [50., 60.], "revt": [50., 60.],
              "cogs": [30., 35.], "lt": [45., 50.], "xsga": [10., 11.], "sich": [3500., 3500.],
              "naicsh": [333., 333.], "dltt": [20., 22.], "oancf": [np.nan, np.nan]}
    for column, values in values.items():
        f[column] = values
    return f


class AccountingTests(unittest.TestCase):
    def test_sloan_accrual_subtracts_depreciation_and_cashflow_fallback(self):
        f = annual_fixture()
        result = annual_features(f, FISCAL_CPI)
        # Delta WC = 20 - 5 - 5 + 1 + 1 = 12; subtract depreciation 4.
        self.assertAlmostEqual(result.acc.iloc[1], 8/110)
        self.assertAlmostEqual(result.cfp.iloc[1], (10-8)/100)
        self.assertAlmostEqual(result.bm.iloc[1], (80+5-12)/100)
        self.assertEqual(result.available_month.iloc[1], "1982-06")

    def test_observed_cashflow_overrides_balance_sheet_fallback(self):
        f = annual_fixture()
        f.loc[1, "oancf"] = 7.
        result = annual_features(f, FISCAL_CPI)
        self.assertAlmostEqual(result.acc.iloc[1], 3/110)
        self.assertAlmostEqual(result.cfp.iloc[1], 7/100)

    def test_exact_fiscal_lag_does_not_cross_a_gap_or_currency_change(self):
        f = pd.DataFrame({"gvkey": ["a", "a", "b", "b"], "fyear": [1980, 1982, 1980, 1981],
                          "curcd": ["USD", "USD", "USD", "CAD"], "at": [10., 30., 5., 7.]})
        self.assertTrue(lag_fiscal(f, "at").isna().all())
        f.loc[3, "curcd"] = "USD"
        self.assertEqual(lag_fiscal(f, "at").iloc[3], 5.)
        # A two-year lag still finds 1980 at 1982 when 1981 is missing.
        self.assertEqual(lag_fiscal(f, "at", 2).iloc[1], 10.)

    def test_quarterly_lag_and_late_announcement(self):
        f = pd.DataFrame(np.nan, index=range(2), columns=SOURCES["quarterly"].columns)
        f["gvkey"], f["curcdq"] = "a", "USD"
        f["datadate"] = ["1986-09-30", "1986-12-31"]
        f["fyearq"], f["fqtr"] = [1986, 1986], [3, 4]
        f["atq"], f["ibq"], f["ceqq"] = [100., 120.], [5., 7.], [50., 60.]
        f["rdq"] = ["1986-10-20", "1987-05-05"]
        result = quarterly_features(f)
        self.assertAlmostEqual(result.roaq.iloc[1], 7/100)
        self.assertAlmostEqual(result.roeq.iloc[1], 7/50)
        self.assertEqual(result.nincr.iloc[1], 1)
        self.assertEqual(result.available_month.iloc[1], "1987-05")

    def test_book_equity_fallback_tiers_and_preferred_stock_priority(self):
        f = annual_fixture()
        self.assertEqual(book_equity(f).iloc[1], 73.)
        f.loc[1, ["seq", "pstkrv"]] = np.nan
        self.assertEqual(book_equity(f).iloc[1], 70+10+5-11)


if __name__ == "__main__":
    unittest.main()
