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


def test_fred_outage_recovers_only_the_documented_inputs(tmp_path, monkeypatch):
    """A source outage preserves the CPI definition and the exact released shading dates."""
    import urllib.error

    import gkx_inputs as sources

    def fetch(url, target):
        if url == sources.BLS_ALL_ITEMS:
            target.write_text(
                "series_id year period value\n"
                "CUUR0000SA0 2020 M04 256.389\n"
                "CUUR0000SA0 2020 M13 258.811\n"
                "CUUR0000SA0 2025 M10 -\n"
                "CUSR0000SA0 2020 M04 256.032\n"
            )
        else:
            raise urllib.error.URLError("offline")

    monkeypatch.setattr(sources, "_download", fetch)
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    for name in ("recession.csv", "cpi.csv"):
        info = sources._public_file(name, sources.PUBLIC_SOURCES[name], tmp_path / name)
        assert info["requested_url"] == sources.PUBLIC_SOURCES[name]
    flags = pd.read_csv(tmp_path / "recession.csv").set_index("observation_date").USREC
    assert len(flags) == 468
    assert flags.loc["2020-02-01":"2020-05-01"].tolist() == [0, 1, 1, 0]
    cpi = pd.read_csv(tmp_path / "cpi.csv")
    assert cpi.observation_date.tolist() == ["2020-04-01", "2025-10-01"]
    assert cpi.CPIAUCNS.iloc[0] == 256.389
    assert pd.isna(cpi.CPIAUCNS.iloc[1])
