"""Date-boundary and name-switch diagnostics must not make sample decisions."""

from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.formation_review import date_and_name_context


class FormationReviewTests(unittest.TestCase):
    def test_event_on_month_end_is_separate_from_earlier_exit_and_continuing_name(self):
        cases = pd.DataFrame({"permno": [1, 2, 3, 4], "asof_month": ["1987-01"]*4,
                              "date": ["1987-01-30"]*4,
                              "dlstdt": ["1987-01-30", "1987-01-15", "1987-01-30", "1987-01-30"],
                              "nameendt": ["1987-01-30", "1987-01-15", "1988-12-31", "1987-01-30"],
                              "dlstcd": [231, 500, 160, 331]})
        names = pd.DataFrame({"permno": [1, 2, 3, 4, 4], "namedt": ["1980-01-01"]*4+["1987-01-31"],
                              "nameendt": ["1987-01-30", "1987-01-15", "1988-12-31", "1987-01-30", "1989-12-31"],
                              "exchcd": [1, 3, 1, 1, 2]})
        original = cases.copy(deep=True)
        dates = pd.Series(pd.to_datetime(["1987-01-30"]), index=["1987-01"])
        report = date_and_name_context(cases, dates, names)
        self.assertEqual(report["event_date_vs_last_trading_day"], {"on_last_trading_day": 3, "before_last_trading_day": 1})
        self.assertEqual(report["later_name_interval_begins_within_same_calendar_month"], 1)
        context = report["full_name_history_context"]
        self.assertEqual(context["listed_name_interval_ends_on_last_trading_day"], 2)
        self.assertEqual(context["listed_name_interval_extends_past_last_trading_day"], 1)
        self.assertEqual(context["no_name_interval_at_last_trading_day"], 1)
        self.assertFalse(report["eligibility_policy_applied"])
        self.assertFalse(report["future_return_used_for_eligibility"])
        pd.testing.assert_frame_equal(cases, original)

    def test_missing_market_calendar_and_ambiguous_name_history_are_explicit(self):
        cases = pd.DataFrame({"permno": [1], "asof_month": ["1987-01"], "date": ["1987-01-15"],
                              "dlstdt": ["1987-01-15"], "nameendt": ["1987-01-15"], "dlstcd": [233]})
        names = pd.DataFrame({"permno": [1, 1], "namedt": ["1980-01-01"]*2,
                              "nameendt": ["1988-12-31"]*2, "exchcd": [1, 3]})
        with self.assertRaisesRegex(ValueError, "final trading date"):
            date_and_name_context(cases, pd.Series(dtype="datetime64[ns]"), names)
        dates = pd.Series(pd.to_datetime(["1987-01-30"]), index=["1987-01"])
        report = date_and_name_context(cases, dates, names)
        self.assertEqual(report["full_name_history_context"], {"multiple_name_intervals_require_review": 1})
