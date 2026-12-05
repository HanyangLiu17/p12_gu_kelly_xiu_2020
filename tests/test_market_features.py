"""Check calendar compounding, quote/volume units, and weekly information cutoffs."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.market_features import (daily_features, monthly_features, weekly_market_features,
                                weekly_market_features_reference, weekly_returns)


class MarketFeatureTests(unittest.TestCase):
    def test_daily_statistics_and_legacy_zero_trade_correction(self):
        d = pd.DataFrame({"permno": [1]*3, "date": ["1986-12-29", "1986-12-30", "1986-12-31"],
                          "ret": [.1, -.05, .02], "prc": [10., 10., 10.], "vol": [0., 100., 200.],
                          "shrout": [1., 1., 1.], "askhi": [11., 12., 10.], "bidlo": [9., 10., 10.]})
        r = daily_features(d, min_days=2).iloc[0]
        self.assertEqual(r.maxret, .1)
        self.assertAlmostEqual(r.retvol, np.std([.1, -.05, .02], ddof=1))
        self.assertAlmostEqual(r.std_turn, .1)
        self.assertAlmostEqual(r.ill, np.mean([.05/1000, .02/2000]))
        self.assertAlmostEqual(r.zerotrade, (1+1/300/480000)*7)

    def test_monthly_momentum_skips_the_latest_month(self):
        dates = pd.period_range("1984-01", periods=36, freq="M")
        f = pd.DataFrame({"permno": [1]*36, "asof_month": dates, "ret_total": [.1]*36,
                          "market_equity": [100.]*36, "prc": [10.]*36, "vol": [1.]*36,
                          "shrout": [1.]*36, "sic2": [35]*36})
        f.loc[35, "ret_total"] = .9
        r = monthly_features(f).iloc[-1]
        self.assertAlmostEqual(r.mom12m, 1.1**11-1)
        self.assertAlmostEqual(r.mom36m, 1.1**24-1)
        self.assertEqual(r.mom1m, .9)
        self.assertAlmostEqual(r.turn, .1)

    def test_weekly_compounding_keeps_total_loss_and_all_missing_weeks(self):
        d = pd.DataFrame({"permno": [1, 1, 2], "date": ["2020-01-02", "2020-01-03", "2020-01-03"],
                          "ret": [.1, -1., np.nan]})
        r = weekly_returns(d, end_year=2020).set_index("permno")
        self.assertEqual(r.loc[1, "weekly_return"], -1.)
        self.assertTrue(pd.isna(r.loc[2, "weekly_return"]))
        self.assertEqual(str(r.loc[1, "week_end"].date()), "2020-01-04")

    def test_future_weeks_cannot_change_an_existing_months_beta(self):
        rng = np.random.default_rng(41)
        weeks = pd.date_range("2018-01-06", "2021-03-27", freq="W-SAT")
        market, noise = rng.normal(0, .02, len(weeks)), rng.normal(0, .01, len(weeks))
        f = pd.DataFrame({"permno": [1]*len(weeks)+[2]*len(weeks),
                          "week_end": list(weeks)*2,
                          "weekly_return": np.r_[2*market+noise, -noise]})
        request = pd.DataFrame({"permno": [1], "asof_month": ["2020-12"]})
        before = weekly_market_features(f, request)
        changed = f.copy()
        changed.loc[changed.week_end > "2020-12-31", "weekly_return"] = 99.
        after = weekly_market_features(changed, request)
        np.testing.assert_allclose(before[["beta", "idiovol", "pricedelay"]],
                                   after[["beta", "idiovol", "pricedelay"]])
        valid = weeks <= "2020-12-31"
        x = np.column_stack([np.ones(valid.sum()), market[valid]])
        expected = np.linalg.lstsq(x, 2*market[valid]+noise[valid], rcond=None)[0][1]
        # Four initial market lags are unavailable and are excluded from both regressions.
        valid[:4] = False
        x = np.column_stack([np.ones(valid.sum()), market[valid]])
        expected = np.linalg.lstsq(x, 2*market[valid]+noise[valid], rcond=None)[0][1]
        self.assertAlmostEqual(before.beta.iloc[0], expected)

    def test_prefix_regressions_match_direct_least_squares_with_missing_history(self):
        rng = np.random.default_rng(328)
        weeks = pd.date_range("1980-01-05", "1985-12-28", freq="W-SAT")
        f = pd.DataFrame({"permno": np.repeat([1, 2, 3], len(weeks)),
                          "week_end": list(weeks)*3, "weekly_return": rng.normal(0, .02, 3*len(weeks))})
        f.loc[f.index[::17], "weekly_return"] = np.nan
        f = f.loc[~((f.permno == 2) & f.week_end.between("1981-04-01", "1981-07-01"))]
        requests = pd.DataFrame([(p, str(m)) for p in [1, 2, 3, 99]
                                 for m in pd.period_range("1980-06", "1985-12", freq="6M")],
                                columns=["permno", "asof_month"])
        for adjusted in [False, True]:
            fast = weekly_market_features(f, requests, adjusted_price_delay=adjusted)
            direct = weekly_market_features_reference(f, requests, adjusted_price_delay=adjusted)
            pd.testing.assert_frame_equal(fast, direct, check_exact=False, rtol=1e-8, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
