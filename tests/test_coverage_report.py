"""Coverage uses formation denominators and target-year dating, before filling."""

from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.characteristic_schema import CHARACTERISTICS
from gkx.coverage_report import coverage_tables


class CoverageReportTests(unittest.TestCase):
    def test_weight_counts_and_keep_missing_future_labels_in_the_denominator(self):
        frame = pd.DataFrame({"asof_month": ["1986-12", "1987-01"], "stocks": [1, 9], "labels": [1, 0]})
        for field in CHARACTERISTICS:
            frame[field] = [1, 0]
        output = coverage_tables(frame, "1987-01", "1987-02")
        annual = output["annual"].iloc[0]
        self.assertEqual(annual.target_year, 1987)
        self.assertEqual(annual.stocks, 10)
        self.assertEqual(annual.months, 2)
        self.assertEqual(annual.annual_percent, 10.)  # 1/10, rather than mean(100%, 0%)
        self.assertEqual(annual.observed_return_percent, 10.)
        feature = output["characteristics"].query("period == 'full_panel'").iloc[0]
        self.assertEqual(feature.coverage_percent, 10.)
        self.assertEqual(feature.entirely_missing_months, 1)
        self.assertEqual(output["monthly"].target_month.tolist(), ["1987-01", "1987-02"])

    def test_partial_year_dating_and_invalid_counts_or_missing_calendar_raise(self):
        frame = pd.DataFrame({"asof_month": ["1986-11", "1986-12"], "stocks": [10, 10], "labels": [9, 10]})
        for field in CHARACTERISTICS:
            frame[field] = [5, 5]
        result = coverage_tables(frame, "1986-12", "1987-01")
        self.assertEqual(result["annual"].target_year.tolist(), [1986, 1987])
        with self.assertRaisesRegex(ValueError, "each target month"):
            coverage_tables(frame.iloc[:1], "1986-12", "1987-01")
        invalid = frame.copy()
        invalid.loc[0, "labels"] = 11
        with self.assertRaisesRegex(ValueError, "denominator"):
            coverage_tables(invalid, "1986-12", "1987-01")
        invalid.loc[0, "labels"] = .5
        with self.assertRaisesRegex(ValueError, "integers"):
            coverage_tables(invalid, "1986-12", "1987-01")
