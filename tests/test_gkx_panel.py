"""Offline checks for GKX timing, feature arithmetic, and pre-imputation coverage."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gkx_market_features import terminal_month_returns
from gkx_panel import (
    ANNUAL,
    CHARACTERISTICS,
    MACRO_PREDICTORS,
    MONTHLY,
    QUARTERLY,
    coverage_by_year,
    panel_features,
    prepare_panel,
)


def test_terminal_returns_require_complete_sessions_and_terminal_marker():
    dates = pd.to_datetime(["2000-01-03", "2000-01-04", "2000-01-05"])
    market = pd.DataFrame({"date": dates})
    requested = pd.DataFrame(
        {"permno": [1, 2, 3, 4, 5], "target_date": [pd.Timestamp("2000-01-31")] * 5}
    )
    daily = pd.DataFrame(
        {
            "permno": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "date": dates[[0, 1, 0, 2, 0, 1, 0, 1, 0, 1]],
            "price": [10, 0, 10, 0, 10, 0, 10, 11, 10, 74.42],
            "ret": [0.1, -0.2, 0.1, -0.2, 0.1, np.nan, 0.1, -0.2, 0.1, -0.05],
            "volume": [100, np.nan, 100, np.nan, 100, np.nan, 100, 50, 100, np.nan],
            "shares": [1000, np.nan, 1000, np.nan, 1000, np.nan, 1000, 1000, 1000, np.nan],
        }
    )
    recovered = terminal_month_returns(requested, daily, market).sort_values("permno")
    assert recovered.permno.tolist() == [1, 5]
    assert recovered.daily_terminal_return.tolist() == pytest.approx(
        [1.1 * 0.8 - 1, 1.1 * 0.95 - 1]
    )


def test_binary_characteristics_support_gkx_rank_zero_and_zero_one_modes():
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2000-01-31"] * 4),
            "mvel1": [1.0, 2.0, 3.0, 4.0],
            "divi": [0.0, 0.0, 1.0, np.nan],
            "sin": [0.0, np.nan, 0.0, 0.0],
        }
    )
    preserved = panel_features(panel, characteristics=("mvel1", "divi", "sin"))
    assert preserved.divi.tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0])
    assert preserved.sin.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert preserved.mvel1.tolist() == pytest.approx([-0.6, -0.2, 0.2, 0.6])

    ranked = panel_features(
        panel, characteristics=("mvel1", "divi", "sin"), binary_mode="rank_zero"
    )
    assert ranked.divi.tolist() == pytest.approx([-0.25, -0.25, 0.5, 0.0])
    assert ranked.sin.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert ranked.mvel1.tolist() == pytest.approx([-0.6, -0.2, 0.2, 0.6])


def sample_months():
    dates = pd.date_range("1998-01-31", "2001-12-31", freq="ME")
    stocks = pd.DataFrame(
        {
            "date": dates,
            "permno": 1,
            "ret": np.arange(len(dates)) / 100,
            "market_cap": 200.0,
            "exchcd": 1,
            "sic2": 20,
            "sp500": True,
            "volume": 120.0,
            "shares": 1000.0,
            "price": 200.0,
        }
    )
    macro = pd.DataFrame(
        {
            "date": dates,
            "rf": np.arange(len(dates)) / 10000,
            **{name: np.arange(len(dates), dtype=float) for name in MACRO_PREDICTORS},
        }
    )
    return stocks, macro


def test_appendix_counts_and_membership():
    assert len(CHARACTERISTICS) == len(set(CHARACTERISTICS)) == 94
    assert (len(ANNUAL), len(QUARTERLY), len(MONTHLY)) == (61, 13, 20)
    assert len(MACRO_PREDICTORS) == 8


def test_formation_uses_exact_next_month_and_never_skips_a_gap():
    stocks, macro = sample_months()
    stocks = stocks.loc[stocks.date.ne("2000-05-31")]
    panel = prepare_panel(stocks, macro, start="2000-04", end="2000-08").set_index(
        "date"
    )
    march = panel.loc["2000-03-31"]
    assert march.target_date == pd.Timestamp("2000-04-30")
    assert march.mom1m == pytest.approx(0.26)
    assert march.ret == pytest.approx(0.27)
    assert march.rf == pytest.approx(0.0027)
    assert march.excess_return == pytest.approx(0.2673)
    assert march.macro_ntis == 26
    assert panel.loc["2000-04-30", ["ret", "excess_return"]].isna().all()
    assert pd.isna(panel.loc["2000-06-30", "mom6m"])
    assert panel.loc["2000-07-31", "dolvol"] == pytest.approx(np.log(200 * 120))


def test_account_lags_link_intervals_and_late_publication():
    stocks, macro = sample_months()
    annual = pd.DataFrame(
        {
            "gvkey": ["001", "001"],
            "datadate": ["1998-12-31", "1999-12-20"],
            "rdq": [None, "2000-07-07"],
            "at": [100.0, 125.0],
            "seq": [100.0, 120.0],
            "csho": [10.0, 10.0],
            "prcc_f": [11.0, 17.0],
            "sale": [140.0, 150.0],
            "cogs": [45.0, 50.0],
        }
    )
    quarterly = pd.DataFrame(
        {
            "gvkey": ["001", "001"],
            "datadate": ["1999-09-30", "1999-12-31"],
            "rdq": [None, "2000-02-12"],
            "atq": [90.0, 100.0],
            "cheq": [15.0, 25.0],
        }
    )
    links = pd.DataFrame(
        {
            "permno": [1],
            "gvkey": ["001"],
            "linkdt": ["1998-01-01"],
            "linkenddt": ["2000-08-01"],
        }
    )
    panel = prepare_panel(
        stocks,
        macro,
        annual=annual,
        quarterly=quarterly,
        links=links,
        start="2000-05",
        end="2000-09",
    ).set_index("date")
    assert panel.loc["2000-04-30", "quarterly_available_date"] == pd.Timestamp(
        "2000-04-30"
    )
    assert panel.loc["2000-04-30", "cash"] == pytest.approx(0.25)
    assert pd.isna(panel.loc["2000-06-30", "agr"])
    july = panel.loc["2000-07-31"]
    assert july.annual_available_date == pd.Timestamp("2000-07-07")
    assert july.annual_datadate == pd.Timestamp("1999-12-20")
    assert july.agr == pytest.approx(-0.25)
    assert july.sort_inv == pytest.approx(0.25)
    assert july.bm == pytest.approx(120 / 170)
    assert july.sort_bm == pytest.approx(120 / 200)
    assert pd.isna(panel.loc["2000-08-31", "annual_datadate"])


def test_duplicate_observations_fail_after_calendar_alignment():
    stocks, macro = sample_months()
    duplicate = stocks.iloc[[10]].assign(date=pd.Timestamp("1998-11-13"))
    with pytest.raises(ValueError, match="null or duplicate keys"):
        prepare_panel(pd.concat([stocks, duplicate]), macro)


def test_daily_features_read_parquet_and_exclude_future_returns(tmp_path):
    stocks, macro = sample_months()
    daily = pd.DataFrame(
        {
            "permno": 1,
            "date": ["2000-05-01", "2000-05-02", "2000-05-03", "2000-06-01"],
            "ret": [0.01, -0.06, 0.03, 0.99],
            "volume": [5.0, 0.0, 5.0, 5.0],
            "price": [100.0, 100.0, 40.0, 7.0],
            "shares": [1000.0, 1000.0, 1000.0, 1000.0],
            "bid": [9.0, 10.0, 15.0, 1.0],
            "ask": [11.0, 10.0, 15.0, 999.0],
        }
    )
    daily["date"] = pd.to_datetime(daily.date)
    path = tmp_path / "daily.parquet"
    daily.to_parquet(path)
    result = prepare_panel(
        stocks, macro, daily=path, start="2000-06", end="2000-06"
    ).iloc[0]
    assert result.maxret == pytest.approx(0.03)
    assert result.baspread == pytest.approx(0.2 / 3)
    assert result.retvol == pytest.approx(np.std([0.01, -0.06, 0.03], ddof=1))
    assert result.ill == pytest.approx((0.01 / 500 + 0.03 / 200) / 2)
    assert result.zerotrade > 7


def test_rank_and_imputation_use_current_month_and_audit_raw_values():
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2000-01-31"] * 4 + ["2000-02-29"] * 2),
            "mvel1": [1.0, 3.0, 3.0, np.nan, 0.0, 1000.0],
            "bm": [np.nan, np.inf, np.nan, np.nan, 2.0, np.nan],
            "market_cap": [1, 3, 3, 0, 1, 1000],
        }
    )
    transformed = panel_features(panel, characteristics=("mvel1", "bm"))
    assert transformed.mvel1.tolist() == pytest.approx(
        [-0.5, 0.25, 0.25, 0.0, -1 / 3, 1 / 3]
    )
    assert transformed.bm.eq(0).all()
    assert transformed.market_cap.equals(panel.market_cap)
    result = coverage_by_year(panel, characteristics=("mvel1", "bm")).set_index(
        "characteristic"
    )
    assert result.loc["mvel1", "coverage"] == pytest.approx(5 / 6)
    assert result.loc["bm", "coverage"] == pytest.approx(1 / 6)


def test_late_older_filing_does_not_enter_a_newer_known_feature():
    stocks, macro = sample_months()
    annual = pd.DataFrame(
        {
            "gvkey": "001",
            "datadate": ["1998-12-31", "1999-12-31"],
            "rdq": ["2000-08-31", "2000-07-01"],
            "at": [100.0, 150.0],
        }
    )
    links = pd.DataFrame(
        {"permno": [1], "gvkey": ["001"], "linkdt": ["1998-01-01"], "linkenddt": [None]}
    )
    panel = prepare_panel(
        stocks, macro, annual=annual, links=links, start="2000-08", end="2000-09"
    )
    assert panel.annual_datadate.eq(pd.Timestamp("1999-12-31")).all()
    assert panel.agr.isna().all()


@pytest.mark.parametrize("singular", [False, True])
def test_rolling_weekly_regressions_match_direct_least_squares(singular):
    from gkx_market_features import _rolling_weekly_estimates

    rng = np.random.default_rng(702)
    values = rng.normal(size=(196, 6)) / 50
    values[:, 0] += 0.7 * values[:, 1] + 0.4 * values[:, 2]
    values[4, 0] = values[88, 4] = np.nan
    if singular:
        values[:, 5] = values[:, 2]
    begins, ends = np.array([0, 3, 50, 21]), np.array([48, 101, 195, 175])
    expected = []
    for window in (values[a:b] for a, b in zip(begins, ends, strict=True)):
        simple = window[np.isfinite(window[:, :2]).all(axis=1), :2]
        full = window[np.isfinite(window).all(axis=1)]
        if len(simple) < 52:
            expected.append([np.nan] * 4)
            continue
        y, x = simple.T
        beta = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
        y, x = full[:, 0], full[:, 1:]
        y, x = y - y.mean(), x - x.mean(axis=0)
        sst = y @ y

        def residual_sum(slopes):
            fitted = slopes @ np.linalg.lstsq(slopes, y, rcond=None)[0]
            return np.square(y - fitted).sum()

        restricted = residual_sum(x[:, :1])
        unrestricted = residual_sum(x)
        base = 1 - restricted * (len(y) - 1) / (sst * (len(y) - 2))
        richer = 1 - unrestricted * (len(y) - 1) / (sst * (len(y) - 6))
        expected.append(
            [
                beta[0],
                beta[0] ** 2,
                np.sqrt(unrestricted / (len(y) - 1)),
                1 - base / richer if richer > 0 else np.nan,
            ]
        )

    actual = _rolling_weekly_estimates(values, begins, ends)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_quarterly_exact_and_conflicting_duplicates_leave_an_audit():
    from gkx_prepare import clean_quarterly

    frame = pd.DataFrame(
        {
            "gvkey": ["same", "same", "different", "different", "unique"],
            "datadate": pd.to_datetime(["2025-03-31"] * 5),
            "rdq": pd.to_datetime([None, None, "2025-05-01", "2025-05-02", None]),
            "atq": [20.0, 20.0, 30.0, 30.0, 50.0],
        }
    )
    cleaned, counts = clean_quarterly(frame)

    assert set(cleaned.gvkey) == {"same", "unique"}
    assert counts == {
        "input_rows": 5,
        "exact_extra_rows": 1,
        "conflicting_keys_removed": 1,
        "conflicting_rows_removed_after_exact_deduplication": 2,
        "retained_rows": 2,
    }


def test_counts_match_last_trading_day_and_include_final_return_month():
    from gkx_study import _calendar_counts

    stocks, macro = sample_months()
    stocks.loc[stocks.date.eq("2000-09-30"), "date"] = pd.Timestamp("2000-09-29")
    stocks.loc[stocks.date.eq("2000-10-31"), "date"] = pd.Timestamp("2000-10-30")
    panel = prepare_panel(stocks, macro, start="2000-10", end="2000-11")

    counts = _calendar_counts(stocks, panel, "2000-10", "2000-11")

    assert counts.target_date.tolist() == [
        pd.Timestamp("2000-10-31"),
        pd.Timestamp("2000-11-30"),
    ]
    assert counts[["raw_stocks", "eligible", "realized"]].eq(1).all().all()
    assert not counts.calendar_gap.any()
