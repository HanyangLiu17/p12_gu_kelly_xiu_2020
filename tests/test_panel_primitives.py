"""A construction checks against small financial/timing examples."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.panel_primitives import (calendar_lag, momentum, monthly_base,
                                  rank_characteristics, statement_available_month)


class PanelTests(unittest.TestCase):
    def test_universe_uses_historical_exchange_and_retains_nonstandard_share_code(self):
        monthly = pd.DataFrame({"permno": [1, 2, 3], "date": ["1987-01-30"] * 3,
                                "prc": [-10., 20., 5.], "shrout": [100., 200., 50.],
                                "ret": [0.1, np.nan, 0.2]})
        names = pd.DataFrame({"permno": [1, 1, 2, 3],
                              "namedt": ["1980-01-01", "1990-01-01", "1980-01-01", "1980-01-01"],
                              "nameendt": ["1989-12-31", "2000-12-31", "2000-12-31", "2000-12-31"],
                              "exchcd": [1, 4, 3, 4], "shrcd": [12, 12, 11, 11],
                              "siccd": [1200, 1200, 3500, 4000]})
        delist = pd.DataFrame({"permno": [1, 2], "dlstdt": ["1987-01-30"] * 2,
                               "dlret": [-0.5, -0.2], "dlstcd": [500, 500]})
        result = monthly_base(monthly, names, delist).set_index("permno")
        self.assertEqual(set(result.index), {1, 2})
        self.assertEqual(result.loc[1, "shrcd"], 12)
        self.assertAlmostEqual(result.loc[1, "ret_total"], -0.45)
        self.assertAlmostEqual(result.loc[2, "ret_total"], -0.2)
        self.assertEqual(result.loc[1, "market_equity"], 1_000_000)

    def test_missing_month_does_not_create_an_artificial_one_month_lag(self):
        rows = pd.DataFrame({"permno": [1, 1, 2],
                             "asof_month": ["1987-01", "1987-03", "1987-02"],
                             "ret_total": [0.1, 0.2, 0.9]})
        self.assertTrue(calendar_lag(rows, "ret_total", 1).isna().all())
        self.assertAlmostEqual(calendar_lag(rows, "ret_total", 2).iloc[1], 0.1)
        self.assertTrue(pd.isna(momentum(rows, 0, 1).iloc[1]))

    def test_accounting_lags_are_calendar_months_and_late_release_takes_precedence(self):
        self.assertEqual(str(statement_available_month(["1986-12-31"], "annual")[0]), "1987-06")
        self.assertEqual(str(statement_available_month(["1986-12-31"], "quarterly")[0]), "1987-04")
        self.assertEqual(str(statement_available_month(
            ["1986-12-31"], "quarterly", ["1987-05-15"])[0]), "1987-05")

    def test_ranks_do_not_use_other_months_and_preserve_tie_median(self):
        rows = pd.DataFrame({"permno": [1, 2, 3, 4, 5, 1, 2],
                             "asof_month": ["1987-01"] * 5 + ["1987-02"] * 2,
                             "value": [0., 0., 0., 10., np.nan, 100., 200.],
                             "absent": [np.nan] * 7})
        result = rank_characteristics(rows, ["value", "absent"])
        np.testing.assert_allclose(result.value, [-1/3, -1/3, -1/3, 1., -1/3, -1., 1.])
        self.assertTrue(result.absent.eq(0).all())


if __name__ == "__main__":
    unittest.main()
