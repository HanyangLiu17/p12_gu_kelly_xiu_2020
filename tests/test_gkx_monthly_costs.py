"""Numerical and input-contract checks for the independent monthly extension."""

import json
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from gkx_cost_fixture import write_handoff
from gkx_cost_inputs import HANDOFF_FILES, MODELS, PERIODS, WEIGHTINGS, load_handoff
from gkx_costs import apply_costs, summarize_costs
from gkx_transaction_costs import run
from pathlib import Path


def _load(directory, units="one-way"):
    return load_handoff(
        directory, turnover_units=units, source_ref="test-run", fixture=True
    )


def _edit(directory, path, fn):
    target = directory / path
    frame = pd.read_csv(target)
    fn(frame).to_csv(target, index=False)


def _one(frame, *, model="NN4", period="original", weighting="VW", cost=10):
    return frame.loc[
        frame.model.eq(model)
        & frame.period.eq(period)
        & frame.weighting.eq(weighting)
        & frame.cost_bps.eq(cost)
    ].iloc[0]


def test_known_fee_and_wealth_for_one_strategy(tmp_path):
    write_handoff(tmp_path)
    handoff = _load(tmp_path)
    monthly = apply_costs(handoff.monthly)
    summary, paths = summarize_costs(monthly)
    # Original NN4/VW: July has no preceding holding. August-December are paired.
    g = np.array([-0.032, 0.045, 0.015, 0.040, 0.021])
    trades = np.array([1.30, 1.35, 1.40, 1.45, 1.50])
    net = g - 0.001 * trades
    value = np.cumprod(1 + net)
    row = _one(summary)
    assert row.expected_months == 6
    assert row.gross_months == 6
    assert row.turnover_months == row.common_months == 5
    assert row.mean_net == pytest.approx(net.mean())
    assert row.mean_cost_drag == pytest.approx(0.0014)
    assert row.net_sharpe == pytest.approx(np.sqrt(12) * net.mean() / net.std(ddof=1))
    assert row.cumulative_net == pytest.approx(value[-1] - 1)
    assert row.max_drawdown == pytest.approx(0.0333)
    assert row.max_log_drawdown == pytest.approx(-np.log(1 - 0.0333))
    assert row.break_even_bps == pytest.approx(10_000 * g.mean() / trades.mean())
    assert row.path_status == "complete_common_window"
    assert _one(summary, cost=0).net_sharpe == pytest.approx(row.gross_sharpe)
    first = monthly.loc[
        monthly.period.eq("original")
        & monthly.target_date.eq("2016-07-31")
        & monthly.model.eq("NN4")
        & monthly.weighting.eq("VW")
    ]
    assert first.loc[first.cost_bps.eq(0), "net_return"].iloc[0] == pytest.approx(0.035)
    assert first.loc[first.cost_bps.gt(0), "net_return"].isna().all()
    assert len(paths) == len(monthly)
    assert handoff.reconciliation.passed.all()
    assert len(handoff.reconciliation) == 64


def test_two_turnover_conventions_produce_identical_costs(tmp_path):
    a, b = tmp_path / "oneway", tmp_path / "total"
    write_handoff(a, "one-way")
    write_handoff(b, "buys-plus-sells")
    x = apply_costs(_load(a).monthly)
    y = apply_costs(_load(b, "buys-plus-sells").monthly)
    assert_series_equal(x.net_return, y.net_return)
    assert_series_equal(x.traded_fraction, y.traded_fraction)
    zero = x[x.cost_bps.eq(0)]
    assert_series_equal(zero.net_return, zero.gross_return, check_names=False)
    assert x.cost_drag.dropna().ge(0).all()
    assert (
        x.sort_values(["period", "target_date", "model", "weighting", "cost_bps"])
        .groupby(["period", "target_date", "model", "weighting"])
        .net_return.diff()
        .dropna()
        .le(1e-14)
        .all()
    )


def test_internal_missing_month_blocks_wealth_and_uses_common_sample(tmp_path):
    write_handoff(tmp_path)
    monthly = _load(tmp_path).monthly
    bad = (
        monthly.period.eq("original")
        & monthly.target_date.eq("2016-10-31")
        & monthly.model.eq("ENet")
        & monthly.weighting.eq("EW")
    )
    monthly.loc[bad, "gross_return"] = np.nan
    monthly["paired"] = monthly.gross_return.notna() & monthly.traded_fraction.notna()
    monthly["comparable"] = monthly.groupby(["period", "target_date"]).paired.transform(
        "all"
    )
    scenarios = apply_costs(monthly)
    summary, paths = summarize_costs(scenarios)
    original = summary[summary.period.eq("original")]
    assert original.common_months.eq(4).all()
    assert original.internal_missing_months.eq(1).all()
    assert original.path_status.eq("internal_gap").all()
    assert original.cumulative_net.isna().all()
    assert original.max_drawdown.isna().all()
    assert (
        paths.loc[
            paths.period.eq("original") & paths.target_date.ge("2016-10-31"), "wealth"
        ]
        .isna()
        .all()
    )
    assert summary.loc[summary.period.eq("update"), "common_months"].eq(6).all()


def test_insolvency_and_zero_variance_are_not_fabricated(tmp_path):
    write_handoff(tmp_path)
    data = _load(tmp_path).monthly
    strategy = data.period.eq("update") & data.model.eq("NN4") & data.weighting.eq("VW")
    data.loc[strategy, "gross_return"] = -1.01
    data.loc[strategy, "traded_fraction"] = 0
    summary, _ = summarize_costs(apply_costs(data))
    result = _one(summary, period="update")
    assert result.path_status == "nonpositive_wealth"
    assert result.mean_net == pytest.approx(-1.01)
    assert np.isnan(result.net_sharpe)
    assert np.isnan(result.max_drawdown)
    assert np.isnan(result.cumulative_net)
    assert np.isnan(result.break_even_bps)


@pytest.mark.parametrize(
    ("path", "change", "message"),
    [
        ("original/forecast_counts.csv", lambda f: f.iloc[1:], "expected keys"),
        (
            "original/forecast_counts.csv",
            lambda f: f.assign(finite_forecasts=f.finite_forecasts - 1),
            "forecast coverage",
        ),
        (
            "original/forecast_counts.csv",
            lambda f: f.assign(
                eligible=f.eligible + np.where(f.model.eq("NN4"), 1, 0),
                forecast_rows=f.forecast_rows + np.where(f.model.eq("NN4"), 1, 0),
                finite_forecasts=f.finite_forecasts + np.where(f.model.eq("NN4"), 1, 0),
            ),
            "forecast coverage",
        ),
        (
            "original/portfolio_monthly.csv",
            lambda f: pd.concat([f, f.iloc[:1]], ignore_index=True),
            "duplicate",
        ),
        ("original/portfolio_monthly.csv", lambda f: f.iloc[1:], "expected keys"),
        (
            "original/portfolio_monthly.csv",
            lambda f: f.assign(min_leg_weight_coverage=0.94),
            "return coverage",
        ),
        (
            "original/turnover_monthly.csv",
            lambda f: f.assign(turnover=-f.turnover),
            "negative turnover",
        ),
        (
            "original/turnover_monthly.csv",
            lambda f: f.assign(lagged_weight_coverage=0.4),
            "unsupported prior holdings",
        ),
        (
            "update/table_08.csv",
            lambda f: f.assign(turnover_pct=2 * f.turnover_pct),
            "Table 8 reconciliation",
        ),
        (
            "update/table_08.csv",
            lambda f: f.assign(months=f.months - 1),
            "Table 8 reconciliation",
        ),
        (
            "original/turnover_monthly.csv",
            lambda f: f.assign(target_date="2015-12-31"),
            "month-end calendar",
        ),
    ],
)
def test_reject_incomplete_or_mixed_inputs(tmp_path, path, change, message):
    write_handoff(tmp_path)
    _edit(tmp_path, path, change)
    with pytest.raises(ValueError, match=message):
        _load(tmp_path)


def test_fixture_cannot_be_used_as_historical_or_overwrite_historical(tmp_path):
    write_handoff(tmp_path)
    with pytest.raises(ValueError, match="Historical sample"):
        load_handoff(tmp_path, turnover_units="one-way", source_ref="test")
    path = tmp_path / "run_summary.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["sample"] = "Historical sample"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="synthetic handoff"):
        write_handoff(tmp_path)
    with pytest.raises(ValueError, match="full-sample fitted profile"):
        load_handoff(tmp_path, turnover_units="one-way", source_ref="test")
    record["profile"] = "course"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="committed period"):
        load_handoff(tmp_path, turnover_units="one-way", source_ref="test")


def test_missing_handoff_files_and_explicit_units(tmp_path):
    with pytest.raises(FileNotFoundError, match="forecast_counts.csv"):
        _load(tmp_path)
    write_handoff(tmp_path)
    with pytest.raises(ValueError, match="turnover convention"):
        _load(tmp_path, "guess")


def test_v3_full_turnover_is_preferred_and_reconciled(tmp_path):
    write_handoff(tmp_path)
    for period in PERIODS:
        _edit(
            tmp_path,
            f"{period}/turnover_monthly.csv",
            lambda f: f.assign(full_turnover=2 * f.turnover),
        )
        _edit(
            tmp_path,
            f"{period}/table_08.csv",
            lambda f: f.assign(full_turnover_pct=2 * f.turnover_pct),
        )
        _edit(
            tmp_path,
            f"{period}/portfolio_monthly.csv",
            lambda f: f.assign(flat_signal=f.model.eq("ENet")),
        )
    bundle = _load(tmp_path)
    assert bundle.metadata["explicit_full_turnover"] == {
        "original": True,
        "update": True,
    }
    assert bundle.reconciliation.passed.all() and len(bundle.reconciliation) == 80
    assert_series_equal(
        bundle.monthly.traded_fraction, bundle.monthly.full_turnover, check_names=False
    )
    assert bundle.monthly.loc[bundle.monthly.model.eq("ENet"), "flat_signal"].all()
    with pytest.raises(ValueError, match="full_turnover disagrees"):
        _load(tmp_path, "buys-plus-sells")
    _edit(
        tmp_path,
        "original/turnover_monthly.csv",
        lambda f: f.assign(full_turnover=f.full_turnover + 0.001),
    )
    with pytest.raises(ValueError, match="full_turnover disagrees"):
        _load(tmp_path)


def test_v3_reject_mismatched_aggregate_full_turnover(tmp_path):
    write_handoff(tmp_path)
    _edit(
        tmp_path,
        "update/turnover_monthly.csv",
        lambda f: f.assign(full_turnover=2 * f.turnover),
    )
    _edit(
        tmp_path,
        "update/table_08.csv",
        lambda f: f.assign(full_turnover_pct=f.turnover_pct + 1),
    )
    with pytest.raises(ValueError, match="Table 8 reconciliation"):
        _load(tmp_path)


def test_v3_reject_invalid_flat_signal(tmp_path):
    write_handoff(tmp_path)
    _edit(
        tmp_path,
        "update/portfolio_monthly.csv",
        lambda f: f.assign(flat_signal="unknown"),
    )
    with pytest.raises(ValueError, match="flat_signal"):
        _load(tmp_path)


def test_preview_cannot_become_a_final_baseline(tmp_path):
    from gkx_cost_inputs import baseline_from_run

    source = tmp_path / "handoff"
    write_handoff(source)
    (source / "README_PREVIEW_NOTICE.txt").write_text("Preview only", encoding="utf-8")
    with pytest.raises(ValueError, match="preview handoff"):
        baseline_from_run(source, source_ref="preview", fixture=True)


def test_complete_offline_report_preserves_inputs(tmp_path):
    publication = Path(__file__).resolve().parents[1] / "publication/p12"
    pin = publication / "transaction_cost_inputs"
    before = {f.name: f.read_bytes() for f in pin.iterdir() if f.is_file()}
    out = tmp_path / "unified"
    tables, metadata = run(out, publication=publication)
    assert metadata["common_months"] == {"original": 359, "update": 108}
    assert metadata["count_aggregate_mean_checks"] == 240
    assert metadata["count_published_cost_field_checks"] == 1920
    assert set(metadata["flat_signal_robustness"]["never_flat_models"]) == {
        "OLS-3", "PCR", "RF", "NN1", "NN2", "NN3", "NN4", "NN5",
    }
    assert len(tables["cost_summary"]) == 240
    assert len(tables["cost_monthly"]) == 56160
    review = publication.parents[1] / "extension/transaction_costs"
    for name in (
        "cost_summary",
        "benchmark_comparison",
        "period_decomposition",
        "average_cost_reconciliation",
        "turnover_performance",
        "flat_signal_diagnostic",
        "robustness_model_status",
        "robustness_summary",
        "robustness_conditional",
        "robustness_calendar",
    ):
        expected = pd.read_csv(review / f"{name}.csv")
        observed = pd.read_csv(out / f"{name}.csv")
        pd.testing.assert_frame_equal(
            observed, expected, check_dtype=False, rtol=1e-9, atol=1e-8
        )
    for name, content in before.items():
        assert (pin / name).read_bytes() == content
    assert (out / "extension_section.tex").is_file()
    assert (out / "FINDINGS.md").is_file()
    for name in [
        "net_sharpe_sensitivity",
        "cumulative_wealth",
        "turnover_performance",
        "relative_economic_value",
        "period_decomposition",
        "flat_signal_performance",
    ]:
        assert (out / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_direct_compatibility_with_replication_exports(tmp_path):
    """Exercise the actual upstream portfolio, turnover and coverage writers."""
    from gkx_exhibits import _decile_returns, table_eight
    from gkx_training import _forecast_coverage

    # Construct a few stocks and months spanning the sample boundary; call the
    # replication's actual exporters, not a duplicate implementation of them.
    from gkx_cost_inputs import SYNTHETIC_SAMPLE

    months = pd.period_range("2016-07", "2017-06", freq="M")
    keys = pd.MultiIndex.from_product(
        [months.to_timestamp("M"), range(1, 11)], names=["target_date", "permno"]
    ).to_frame(index=False)
    keys["market_cap"] = 100 + keys.permno
    keys["ret"] = (keys.permno - 5.5) / 1000
    keys["excess_return"] = keys.ret - 0.001
    keys["prediction"] = keys.permno / 1000
    # Change the ranks each month without altering the known return calendar.
    keys["prediction"] *= np.where(keys.target_date.dt.month % 2 == 0, -1, 1)
    count = keys.groupby("target_date").size().rename("eligible").reset_index()
    count["realized"] = count.eligible
    from gkx_models import MODEL_NAMES

    forecasts = keys.merge(pd.DataFrame({"model": MODEL_NAMES}), how="cross")
    manifest = {
        "sample": SYNTHETIC_SAMPLE,
        "profile": "fixture",
        "committed_end_return": "2017-06",
        "periods": {},
    }
    calendar = pd.DataFrame({"rf": 0.001}, index=months.to_timestamp("M"))
    portfolios, turnover = _decile_returns(
        forecasts[forecasts.model.isin(MODELS)], calendar
    )
    for period, (first, last) in {
        "original": ("2016-07", "2016-12"),
        "update": ("2017-01", "2017-06"),
    }.items():
        dates = pd.period_range(first, last, freq="M")
        available = dates.to_timestamp("M")
        folder = tmp_path / period
        folder.mkdir()
        deciles = portfolios.loc[portfolios.target_date.isin(available)]
        trades = turnover.loc[turnover.target_date.isin(available)]
        deciles.to_csv(folder / "portfolio_monthly.csv", index=False)
        trades.to_csv(folder / "turnover_monthly.csv", index=False)
        table_eight(deciles, trades, calendar).to_csv(
            folder / "table_08.csv", index=False
        )
        _forecast_coverage(
            forecasts.loc[forecasts.target_date.isin(available)],
            count.loc[count.target_date.isin(available)],
            dates,
        ).to_csv(folder / "forecast_counts.csv", index=False)
        manifest["periods"][period] = {
            "first_return": first,
            "last_return": last,
            "forecast_months": len(dates),
        }
    (tmp_path / "run_summary.json").write_text(json.dumps(manifest), encoding="utf-8")
    bundle = load_handoff(
        tmp_path,
        turnover_units="one-way",
        source_ref="constructed-upstream-format-test",
        fixture=True,
    )
    assert bundle.reconciliation.passed.all()
    assert bundle.metadata["explicit_full_turnover"] == {
        "original": True,
        "update": True,
    }
    assert len(bundle.monthly) == 12 * 8
    assert bundle.monthly.loc[bundle.monthly.comparable].groupby(
        "period"
    ).target_date.nunique().to_dict() == {"original": 5, "update": 6}
