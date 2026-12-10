"""Synthetic and published-snapshot checks of the one monthly cost engine."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from gkx_costs import (
    analyze_costs,
    monthly_net_returns,
    relative_break_even,
    summarize_transaction_costs,
)


def _synthetic():
    rows = []
    for period, first in (("original", "2016-07"), ("update", "2017-01")):
        dates = pd.period_range(first, periods=6, freq="M").to_timestamp("M")
        for model, gross, turnover in (
            ("OLS-3", 0.01, 0.5),
            ("NN4", 0.03, 2.0),
            ("GLM", 0.005, 0.25),
        ):
            for weighting in ("EW", "VW"):
                for i, dt in enumerate(dates):
                    rows.append(
                        dict(
                            period=period,
                            target_date=dt,
                            model=model,
                            weighting=weighting,
                            gross_return=gross
                            + (0.005 if model == "NN4" and i % 2 else 0)
                            - (0.002 if period == "update" else 0),
                            traded_fraction=turnover
                            + (0.08 if i % 2 else 0)
                            - (0.1 if period == "update" and model == "NN4" else 0),
                            flat_signal=model == "GLM" and i % 2 == 0,
                        )
                    )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("gross", "turnover", "status", "crossing"),
    [
        (0.01, 2, "advantage_erodes", 50),
        (-0.02, -2, "advantage_emerges", 100),
        (0, 1, "advantage_erodes", 0),
        (0, -1, "advantage_emerges", 0),
        (0.01, -2, "always_ahead", None),
        (-0.01, 2, "always_behind", None),
        (0.01, 0, "always_ahead", None),
        (-0.01, 0, "always_behind", None),
        (0, 0, "equal", None),
        (np.nan, 1, "unknown", None),
    ],
)
def test_relative_break_even_classifies_direction(gross, turnover, status, crossing):
    level, direction = relative_break_even(gross, turnover)
    assert direction == status
    if crossing is None:
        assert np.isnan(level)
    else:
        assert level == pytest.approx(crossing)


def test_unified_math_paired_hac_and_period_decomposition():
    grid = [50, 0, 25, 10]
    result = analyze_costs(_synthetic(), cost_grid=grid)
    summary, monthly = result["cost_summary"], result["cost_monthly"]
    assert len(summary) == 2 * 2 * 3 * len(grid)
    assert len(monthly) == 6 * len(summary)
    assert monthly.cost_bps.unique().tolist() == sorted(grid)
    np.testing.assert_allclose(
        summary.mean_net,
        summary.mean_gross - summary.mean_traded_fraction * summary.cost_bps / 10_000,
    )
    comp = result["benchmark_comparison"]
    row = comp.query(
        'period == "original" and model == "NN4" and weighting == "VW" and cost_bps == 25'
    ).iloc[0]
    assert row.gross_premium == pytest.approx(0.0225)
    assert row.extra_turnover == pytest.approx(1.5)
    assert row.extra_cost_drag == pytest.approx(0.00375)
    assert row.net_premium == pytest.approx(0.01875)
    assert row.relative_break_even_bps == pytest.approx(150)
    assert row.relative_status == "advantage_erodes"
    baseline = monthly.query(
        'period == "original" and weighting == "VW" and cost_bps == 25'
    ).pivot(index="target_date", columns="model", values="net_return")
    fit = sm.OLS((baseline.NN4 - baseline["OLS-3"]).to_numpy(), np.ones(6)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3}
    )
    assert row.hac_se == pytest.approx(fit.bse[0])
    np.testing.assert_allclose([row.ci_lower, row.ci_upper], fit.conf_int()[0])
    assert comp[comp.model.eq("OLS-3")].relative_status.eq("benchmark").all()
    assert comp[comp.model.eq("OLS-3")].relative_break_even_bps.isna().all()
    decomp = result["period_decomposition"]
    r = decomp.query('model == "NN4" and weighting == "VW" and cost_bps == 25').iloc[0]
    assert r.gross_change == pytest.approx(-0.002)
    assert r.cost_savings == pytest.approx(0.00025)
    assert r.net_change == pytest.approx(-0.00175)
    np.testing.assert_allclose(
        decomp.net_change, decomp.gross_change + decomp.cost_savings
    )
    by_flag = result["flat_signal_performance"]
    assert by_flag.query('model=="GLM" and cost_bps==25').months.eq(3).all()
    assert set(result["turnover_performance"].family) == {
        "Simple linear benchmark",
        "Neural network",
        "Nonlinear additive",
    }


def test_missing_common_month_invalidates_paths_and_hac():
    d = _synthetic()
    select = (
        d.period.eq("original")
        & d.target_date.eq("2016-09-30")
        & d.model.eq("GLM")
        & d.weighting.eq("EW")
    )
    d.loc[select, "traded_fraction"] = np.nan
    result = analyze_costs(d)
    original = result["cost_summary"].query('period == "original"')
    assert original.common_months.eq(5).all()
    assert original.path_status.eq("internal_gap").all()
    assert original.cumulative_net.isna().all()
    assert (
        result["benchmark_comparison"].query('period=="original"').hac_se.isna().all()
    )
    with pytest.raises(ValueError, match="incomplete model/weighting/month"):
        analyze_costs(d[~select])
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_costs(pd.concat([d, d.iloc[[0]]]))


def test_baseline_validation_and_unknown_signals():
    d = _synthetic().drop(columns="flat_signal")
    result = analyze_costs(d)
    flags = result["flat_signal_diagnostic"]
    assert flags.flag_known_months.eq(0).all()
    assert result["flat_signal_performance"].empty
    d.loc[0, "traded_fraction"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        analyze_costs(d)


def test_legacy_adapter_and_unified_summary_use_same_math():
    frame = _synthetic().query('period=="original"').copy()
    deciles = frame.assign(decile="H-L", excess_return=frame.gross_return)
    turnover = frame.assign(
        full_turnover=frame.traded_fraction, turnover=frame.traded_fraction / 2
    )
    legacy = summarize_transaction_costs(monthly_net_returns(deciles, turnover))
    unified = analyze_costs(frame)["cost_summary"]
    output = legacy.merge(
        unified, on=["model", "weighting", "cost_bps"], validate="one_to_one"
    )
    np.testing.assert_allclose(output.net_mean_pct / 100, output.mean_net)
    np.testing.assert_allclose(output.max_drawdown_pct / 100, output.max_drawdown)
    np.testing.assert_allclose(output.sharpe_rank, output.net_sharpe_rank)
    with pytest.raises(ValueError, match="full_turnover disagrees"):
        monthly_net_returns(
            deciles, turnover.assign(full_turnover=turnover.full_turnover * 2)
        )
