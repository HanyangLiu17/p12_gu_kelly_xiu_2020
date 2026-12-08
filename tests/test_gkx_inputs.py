"""Check the difference between required training and evaluation series."""

import pandas as pd
import pytest

from gkx_inputs import MACRO_COLUMNS, REALIZED_COLUMNS, public_coverage


def test_public_coverage_uses_previous_month_predictors_and_stops_at_first_gap():
    monthly = pd.DataFrame({"date": pd.date_range("1986-10-31", periods=6, freq="ME")})
    for column in (*MACRO_COLUMNS, *REALIZED_COLUMNS):
        monthly[column] = 0.1
    monthly.loc[:2, "cma"] = float("nan")
    monthly.loc[3, "macro_dp"] = float("nan")
    assert public_coverage(monthly, "1986-11") == pd.Timestamp("1987-01-31")


def test_public_coverage_rejects_missing_first_formation_month():
    monthly = pd.DataFrame({"date": pd.date_range("1987-01-31", periods=2, freq="ME")})
    for column in (*MACRO_COLUMNS, *REALIZED_COLUMNS):
        monthly[column] = 0.1
    with pytest.raises(ValueError, match="first return month"):
        public_coverage(monthly, "1987-01")
