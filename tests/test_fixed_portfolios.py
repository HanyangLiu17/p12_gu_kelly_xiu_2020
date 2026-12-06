"""Independent holdings arithmetic and no future reclassification/renormalization."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.fixed_portfolios import FixedPortfolioWeights, PORTFOLIOS, aggregate_month


def month(period):
    f = pd.DataFrame({"permno": range(1, 13), "asof_month": period,
                      "market_equity_lag": np.arange(1, 13)*10., "exchcd": 1,
                      "portfolio_eligible": True, "sp500": [True, True]+[False]*10})
    for field in ["bm", "inv", "op", "mom"]:
        f[f"sort_{field}"] = [1., 3., 5., 2., 4., 6.]*2
    return f


class FixedPortfolioTests(unittest.TestCase):
    def test_known_cap_weights_and_signed_factor_aggregation(self):
        constructor = FixedPortfolioWeights(month("1986-06"))
        current = month("1986-12")
        w = constructor.month(current)
        self.assertEqual(tuple(w.columns), PORTFOLIOS)
        np.testing.assert_allclose(w["S&P 500"].to_numpy()[:2], [1/3, 2/3])
        self.assertAlmostEqual(w["HML"].sum(), 0.)
        self.assertAlmostEqual(w["HML"].abs().sum(), 2.)
        self.assertAlmostEqual(w.loc[3, "bm/Small value"], 1/3)
        self.assertAlmostEqual(w.loc[6, "bm/Small value"], 2/3)
        actual = .01+.02*current.sort_bm.gt(4).to_numpy()
        result = aggregate_month(w, np.column_stack([actual/2, actual]), actual, ["half", "exact"], "1987-01")
        factor = result.loc[result.portfolio.eq("HML")].set_index("model")
        self.assertAlmostEqual(factor.y_true.loc["half"], .02)
        self.assertAlmostEqual(factor.y_pred.loc["half"], .01)
        self.assertAlmostEqual(factor.y_pred.loc["exact"], .02)

    def test_future_june_cannot_change_january_weights(self):
        early, future = month("1986-06"), month("1987-06")
        future["sort_bm"] = future.sort_bm.iloc[::-1].to_numpy()
        before = FixedPortfolioWeights(early).month(month("1986-12"))
        after = FixedPortfolioWeights(pd.concat([early, future], ignore_index=True)).month(month("1986-12"))
        pd.testing.assert_frame_equal(before, after)

    def test_missing_held_outcome_does_not_change_weights_or_predicted_return(self):
        w = FixedPortfolioWeights(month("1986-06")).month(month("1986-12"))
        actual = np.full(12, .1)
        prediction = np.full((12, 1), .02)
        actual[0] = np.nan
        result = aggregate_month(w, prediction, actual, ["a"], "1987-01").set_index("portfolio")
        self.assertTrue(pd.isna(result.y_true.loc["S&P 500"]))
        self.assertAlmostEqual(result.y_pred.loc["S&P 500"], .02)
        self.assertEqual(result.holdings.loc["S&P 500"], 2)
