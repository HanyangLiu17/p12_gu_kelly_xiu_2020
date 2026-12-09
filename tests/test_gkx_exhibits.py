"""Hand-calculated and offline integration checks for the GKX evaluation exhibits."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from gkx_exhibits import (
    _monthly_portfolio_weights,
    _paired_portfolio_returns,
    forecast_comparisons,
    generate_exhibits,
    maximum_drawdown,
    portfolio_turnover,
    r2_oos,
)


def test_pooled_r_squared_against_zero():
    """The pooled denominator is raw excess-return squares on paired observations."""
    score = r2_oos([0.02, 0.08, 0.50], [0.00, 0.06, np.nan])
    assert score == pytest.approx(100 * (1 - 2 * 0.02**2 / (0.02**2 + 0.08**2)))
    assert np.isnan(r2_oos([0.0], [0.01]))


def test_forecast_comparison_monthly_overlap_and_sign():
    """Two stocks in one month count as one monthly loss observation, not two."""
    rows = []
    dates = pd.date_range("2000-01-31", periods=4, freq="ME")
    loss_differences = [0.01, 0.02, 0.03, 0.04]
    for date, loss in zip(dates, loss_differences, strict=True):
        rows.extend(
            [
                (date, 1, "OLS", np.sqrt(loss), 0.0),
                (date, 1, "NN4", 0.0, 0.0),
            ]
        )
    rows.extend([(dates[0], 2, "OLS", 0.1, 0.0), (dates[0], 2, "NN4", 0.0, 0.0)])
    rows.append((dates[0], 3, "OLS", 100.0, 0.0))
    forecast = pd.DataFrame(
        rows, columns=["target_date", "permno", "model", "prediction", "excess_return"]
    )
    result = forecast_comparisons(forecast, lags=0).iloc[0]
    losses = np.array(loss_differences)
    assert result.dm == pytest.approx(losses.mean() / (losses.std(ddof=0) / 2))
    assert result.months == 4
    assert result.row_model == "OLS"
    assert result.column_model == "NN4"
    assert result.p_value == pytest.approx(2 * norm.sf(result.dm))
    assert result.adjusted_p_value == pytest.approx(norm.sf(result.dm))


def test_drawdown_and_spread_turnover():
    """The zero-investment spread uses one-way turnover on a signed drift denominator."""
    old = pd.Series({1: 1.0, 2: -1.0})
    current = pd.Series({1: 1.0, 3: -1.0})
    returns = pd.Series({1: 0.10, 2: -0.05})
    expected = 0.5 * (abs(1 - 1.10 / 1.15) + 0.95 / 1.15 + 1)
    assert portfolio_turnover(current, old, returns) == pytest.approx(expected)
    assert portfolio_turnover(current, old, returns, one_way=False) == pytest.approx(
        2 * expected
    )
    assert maximum_drawdown([0.3, -0.2, -0.25, 0.5]) == pytest.approx(1 - 0.8 * 0.75)
    assert np.isnan(portfolio_turnover(current, old, returns.iloc[:1]))
    prior_with_gap = pd.Series({1: 0.97, 4: 0.03, 2: -1.0})
    assert portfolio_turnover(
        current, prior_with_gap, returns, min_leg_support=0.95
    ) == pytest.approx(expected)
    missing_short = pd.Series({1: 1.0, 2: -0.9, 4: -0.1})
    assert np.isnan(
        portfolio_turnover(current, missing_short, returns, min_leg_support=0.95)
    )
    assert maximum_drawdown([-1.0]) == pytest.approx(1.0)


def test_covered_portfolio_pairs_forecasts_with_outcomes_by_signed_leg():
    """Keep leg exposures when missing weight is at most 5% on each side."""
    weights = np.array([0.97, 0.03, -0.95, -0.05])
    predicted = np.array([0.10, 0.80, 0.15, -0.9])
    actual = np.array([0.12, np.nan, 0.21, np.nan])
    formation, paired, outcome, coverage, minimum = _paired_portfolio_returns(
        weights, predicted, actual
    )
    assert formation == pytest.approx(weights @ predicted)
    assert paired == pytest.approx(-0.05)
    assert outcome == pytest.approx(-0.09)
    assert coverage == pytest.approx(0.96)
    assert minimum == pytest.approx(0.95)

    weights = np.array([0.97, 0.03, -0.94, -0.06])
    _, paired, outcome, coverage, minimum = _paired_portfolio_returns(
        weights, predicted, actual
    )
    assert coverage > 0.95
    assert minimum == pytest.approx(0.94)
    assert np.isnan(paired)
    assert np.isnan(outcome)


def test_figure_resumes_for_observed_segments(tmp_path):
    """A failed coverage month stays missing and later legs restart independently."""
    formations = pd.date_range("2000-02-29", periods=4, freq="ME")
    panel = _stock_universe(formations)
    panel["target_date"] = panel.date + pd.offsets.MonthEnd(1)
    panel["excess_return"] = 0.02
    panel.loc[panel.date.eq(formations[1]) & panel.permno.eq(48), "excess_return"] = (
        np.nan
    )
    panel["ret"] = panel.excess_return + 0.001
    forecasts = panel.assign(model="NN4", prediction=panel.permno / 1000)
    monthly = pd.DataFrame({"date": panel.target_date.unique(), "rf": 0.001})
    paths = generate_exhibits(forecasts, monthly, tmp_path, formation_panel=panel)
    long_path = pd.read_csv(paths["figure_09_data"]).query("leg == 'top'")
    assert long_path.monthly_return.tolist() == pytest.approx(
        [0.021, np.nan, 0.021, 0.021], nan_ok=True
    )
    assert long_path.cumulative_log_return.tolist() == pytest.approx(
        [np.log1p(0.02), np.nan, np.log1p(0.02), 2 * np.log1p(0.02)], nan_ok=True
    )
    assert long_path.path_segment.tolist() == pytest.approx(
        [0, np.nan, 1, 1], nan_ok=True
    )
    spread = pd.read_csv(paths["table_08"]).query("weighting == 'VW'").iloc[0]
    assert spread.missing_months == 1
    assert spread.turnover_missing_months == 1
    assert np.isnan(spread.max_drawdown_pct)


def _stock_universe(dates):
    """Create separate size and sortable characteristic rankings in every month."""
    rows = []
    for date in dates:
        for permno in range(1, 49):
            signal = permno % 8
            rows.append(
                {
                    "date": date,
                    "permno": permno,
                    "market_cap": 80 + permno,
                    "nyse": permno % 2 == 1,
                    "sp500": permno > 30,
                    "sort_bm": signal + 0.01,
                    "sort_inv": signal,
                    "sort_op": signal - 4,
                    "sort_mom": signal,
                }
            )
    return pd.DataFrame(rows)


def test_benchmark_membership_known_at_june_formation():
    """July's changed fundamentals only affect portfolios in the next annual sort."""
    dates = pd.to_datetime(["2000-05-31", "2000-06-30", "2000-07-31"])
    stocks = _stock_universe(dates)
    stocks.loc[stocks.date.eq(dates[2]), "sort_bm"] *= -1
    weights = dict(_monthly_portfolio_weights(stocks))
    assert "HML" not in weights[dates[0]]
    assert "UMD" in weights[dates[0]]
    assert len(weights[dates[1]]) == 30
    pd.testing.assert_series_equal(weights[dates[1]]["HML"], weights[dates[2]]["HML"])
    for factor in ("SMB", "HML", "RMW", "CMA", "UMD"):
        assert weights[dates[1]][factor].sum() == pytest.approx(0, abs=1e-12)
    assert weights[dates[1]]["S&P 500"].sum() == pytest.approx(1)


def test_generate_all_exhibit_files(tmp_path):
    """Produce all exhibits from independent forecasts and a monthly factor fixture."""
    formations = pd.date_range("1999-06-30", periods=19, freq="ME")
    panel = _stock_universe(formations)
    predictions = panel.loc[panel.date.dt.year.eq(2000)].copy()
    predictions["target_date"] = predictions.date + pd.offsets.MonthEnd(1)
    signal = (predictions.permno % 8 - 3) / 100
    predictions["excess_return"] = signal + predictions.target_date.dt.month / 1000
    predictions["ret"] = predictions.excess_return + 0.001
    forecasts = pd.concat(
        [
            predictions.assign(model="OLS", prediction=0.0),
            predictions.assign(model="NN4", prediction=signal),
        ]
    )
    months = pd.date_range("2000-02-29", periods=12, freq="ME")
    rng = np.random.default_rng(47)
    monthly = pd.DataFrame(
        rng.uniform(-0.01, 0.03, size=(12, 6)),
        columns=["mktrf", "smb", "hml", "rmw", "cma", "mom"],
    ).assign(date=months, rf=0.001, sp500_return=0.003, recession=False)
    paths = generate_exhibits(
        forecasts,
        monthly,
        tmp_path,
        formation_panel=panel,
        size_count=8,
        plot_label="Synthetic",
    )
    assert all(path.stat().st_size for path in paths.values())
    assert paths["figure_09"].read_bytes().startswith(b"\x89PNG")
    scores = pd.read_csv(paths["table_01"])
    assert sorted(scores.universe.unique()) == ["all", "bottom_8", "top_8"]
    assert scores.loc[scores.universe.eq("top_8"), "stock_months"].eq(12 * 8).all()
    benchmark = pd.read_csv(paths["table_05"])
    assert len(benchmark) == 30
    assert benchmark.months.eq(12).all()
    assert len(pd.read_csv(paths["table_07"])) == 11
    risk = pd.read_csv(paths["table_08"])
    assert risk.turnover_months.eq(11).all()
    assert risk.alpha_pct.notna().all()
    figure_data = pd.read_csv(paths["figure_09_data"])
    assert set(figure_data.leg) == {"top", "bottom", "benchmark"}
    for _, leg in figure_data.groupby("leg"):
        np.testing.assert_allclose(
            leg.cumulative_log_return, np.log1p(leg.monthly_excess_return).cumsum()
        )
        np.testing.assert_allclose(
            leg.monthly_return, leg.monthly_excess_return + 0.001
        )
    market_path = figure_data.query("leg == 'benchmark'")
    assert market_path.monthly_return.eq(0.003).all()
    assert market_path.cumulative_log_return.iloc[-1] == pytest.approx(
        12 * np.log1p(0.002)
    )


def test_generate_exhibits_rejects_ambiguous_forecast_keys(tmp_path):
    """Report a duplicated forecast instead of weighting it twice."""
    predictions = _stock_universe(pd.to_datetime(["2000-05-31"])).iloc[[0, 0]]
    predictions = predictions.assign(
        target_date=pd.Timestamp("2000-06-30"),
        prediction=0.01,
        excess_return=0.02,
        model="NN4",
    )
    with pytest.raises(ValueError, match="duplicate stock-month-model"):
        generate_exhibits(predictions, None, tmp_path)


def test_update_uses_prior_returns_and_holdings_without_scoring_them(tmp_path):
    """Use prior holdings and returns for the first month of an update."""
    formations = pd.to_datetime(["1999-11-30", "1999-12-31", "2000-01-31"])
    panel = _stock_universe(formations)
    panel["target_date"] = panel.date + pd.offsets.MonthEnd(1)
    panel["excess_return"] = np.repeat([0.02, 0.05, 0.10], 48)
    panel["ret"] = panel.excess_return + 0.001
    panel["model"] = "NN4"
    panel["prediction"] = panel.permno / 1000
    paths = generate_exhibits(
        panel.loc[panel.date.ge(formations[1])],
        None,
        tmp_path,
        formation_panel=panel,
        prior_predictions=panel,
        size_count=8,
    )
    january_february = ["2000-01-31", "2000-02-29"]
    returns = pd.read_csv(paths["table_05_monthly"]).query("portfolio == 'S&P 500'")
    assert returns.target_date.tolist() == january_february
    assert returns.prior_mean.tolist() == pytest.approx([0.02, (0.02 + 0.05) / 2])
    risk = pd.read_csv(paths["table_08"])
    assert risk.months.eq(2).all()
    assert risk.turnover_months.eq(2).all()
    assert set(pd.read_csv(paths["turnover_monthly"]).target_date) == set(
        january_february
    )
