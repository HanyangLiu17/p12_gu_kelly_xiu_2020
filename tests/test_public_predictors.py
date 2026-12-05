"""Check predictor timing/units and avoid future CPI in non-December fiscal years."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.public_predictors import fiscal_cpi, macro_sample, prepare_macro


class PublicPredictorTests(unittest.TestCase):
    def test_yield_is_not_substituted_for_monthly_risk_free_return(self):
        data = pd.DataFrame({"yyyymm": [198612, 198701], "price": [100., 200.],
                             "d12": [5., 8.], "e12": [10., 16.], "b/m": [.5, .6],
                             "ntis": [.01, .02], "tbl": [.06, .12], "lty": [.08, .14],
                             "AAA": [.08, .09], "BAA": [.10, .12], "svar": [.01, .02],
                             "Rfree": [.0049, .0042]})
        result = macro_sample(prepare_macro(data), "1986-12", "1987-01")
        self.assertEqual(result.risk_free.iloc[1], .0042)
        self.assertEqual(result.macro_tbl.iloc[1], .12)
        self.assertAlmostEqual(result.macro_dp.iloc[0], np.log(.05))
        self.assertAlmostEqual(result.macro_tms.iloc[0], .02)
        self.assertAlmostEqual(result.macro_dfy.iloc[0], .02)
        self.assertEqual(result.month.iloc[0], "1986-12")

    def test_fiscal_cpi_does_not_use_the_rest_of_the_calendar_year(self):
        dates = pd.date_range("1980-01-01", periods=24, freq="MS")
        frame = pd.DataFrame({"observation_date": dates, "CPIAUCNS": np.arange(1., 25.)})
        result = fiscal_cpi(frame)
        # Fiscal June 1981 uses July 1980-June 1981 (7,...,18), never July-Dec 1981.
        self.assertAlmostEqual(result.loc["1981-06"], np.mean(np.arange(7., 19.)))
        changed = frame.copy()
        changed.loc[changed.observation_date >= "1981-07-01", "CPIAUCNS"] *= 100
        self.assertEqual(fiscal_cpi(changed).loc["1981-06"], result.loc["1981-06"])


if __name__ == "__main__":
    unittest.main()
