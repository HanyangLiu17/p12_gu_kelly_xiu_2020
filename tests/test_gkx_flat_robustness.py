"""Sample-preserving robustness checks for flat cross-sectional forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gkx_costs import analyze_costs

ROOT = Path(__file__).resolve().parents[1]


def _fixture():
    rows = []
    # Dec flat signal matters for the first update observation. Missing
    # November turnover must not cause the prior-calendar lookup to skip it.
    for i, date in enumerate(pd.date_range("2016-10", periods=6, freq="ME")):
        for model, base in (("OLS-3", 0.01), ("NN4", 0.03), ("GLM", 0.02)):
            for weighting in ("VW", "EW"):
                rows.append(
                    {
                        "period": "original" if i < 3 else "update",
                        "target_date": date,
                        "model": model,
                        "weighting": weighting,
                        "gross_return": base + i * 0.001,
                        "traded_fraction": 0.5 + i * 0.02,
                        "flat_signal": model == "GLM" and i in (1, 2, 4),
                    }
                )
    data = pd.DataFrame(rows)
    data.loc[
        (data.target_date.dt.month.eq(11))
        & data.model.eq("GLM")
        & data.weighting.eq("EW"),
        "traded_fraction",
    ] = np.nan
    return data


def test_robustness_keeps_primary_calendar_and_matches_reference_months():
    result = analyze_costs(_fixture(), (0, 25, 50))
    status = result["robustness_model_status"].set_index("model")
    assert status.loc["GLM", "flag_status"] == "flat_observed"
    assert status.loc["GLM", "flat_months"] == 3
    assert status.loc["NN4", "flag_status"] == "never_flat"
    overview = result["robustness_summary"]
    sample = overview.query('scope == "never_flat"')
    assert sample.models.eq(2).all()
    assert sample.model_names.eq("OLS-3,NN4").all()
    assert sample.query('period == "original"').common_months.eq(2).all()
    assert sample.query('period == "update"').common_months.eq(3).all()
    measures = [
        "common_months",
        "nn4_mean_gross",
        "nn4_mean_net",
        "nn4_mean_traded_fraction",
        "nn4_net_premium",
        "nn4_gross_change",
        "nn4_cost_savings",
        "nn4_net_change",
    ]
    full = overview.query('scope == "all_models"')
    np.testing.assert_allclose(sample[measures], full[measures], equal_nan=True)
    diagnostics = (
        result["robustness_conditional"]
        .query('period == "update" and weighting == "VW" and cost_bps == 25')
        .set_index("condition")
    )
    assert diagnostics.loc["all", "months"] == 3
    assert diagnostics.loc["nonflat", "months"] == 2
    assert diagnostics.loc["nonflat_with_nonflat_prior", "months"] == 0
    # January and March reference returns should be explicitly matched.
    ref = (0.013 - 0.0025 * 0.56 + 0.015 - 0.0025 * 0.60) / 2
    assert diagnostics.loc["nonflat", "benchmark_mean_net"] == pytest.approx(ref)
    assert diagnostics.loc["nonflat", "net_premium"] == pytest.approx(0.01)
    assert pd.isna(diagnostics.loc["nonflat_with_nonflat_prior", "mean_net"])


def test_unknown_is_not_never_flat_and_prior_must_be_observed():
    frame = _fixture()
    frame["flat_signal"] = frame.flat_signal.astype("boolean")
    # One weighting has an unknown flag, so the model is not verified
    # never-flat across the complete record.
    frame.loc[
        frame.model.eq("NN4")
        & frame.weighting.eq("EW")
        & frame.target_date.dt.month.eq(1),
        "flat_signal",
    ] = pd.NA
    # January now has no confirmed flag for GLM. February is
    # nonflat, but is not eligible for the stricter test.
    frame.loc[
        frame.model.eq("GLM") & frame.target_date.dt.month.eq(1),
        "flat_signal",
    ] = pd.NA
    frame.loc[
        frame.model.eq("GLM") & frame.target_date.dt.month.eq(2),
        "flat_signal",
    ] = False
    result = analyze_costs(frame, (0, 25))
    status = result["robustness_model_status"].set_index("model")
    assert status.loc["NN4", "flag_status"] == "unknown"
    assert status.loc["NN4", "known_months"] == 5
    assert (
        result["robustness_summary"]
        .query('scope == "never_flat"')
        .model_names.eq("OLS-3")
        .all()
    )
    diagnostics = (
        result["robustness_conditional"]
        .query('period == "update" and weighting == "VW" and cost_bps == 25')
        .set_index("condition")
    )
    assert diagnostics.loc["nonflat", "months"] == 2
    assert diagnostics.loc["nonflat_with_nonflat_prior", "months"] == 1
    # With no flags, do not publish a misleading "never flat" result.
    unknown = analyze_costs(frame.drop(columns="flat_signal"), (0, 25))
    assert unknown["robustness_model_status"].flag_status.eq("unknown").all()
    assert unknown["robustness_summary"].scope.eq("all_models").all()
    assert unknown["robustness_conditional"].empty
    assert unknown["robustness_calendar"].known_all_flags_months.eq(0).all()


def test_nonflat_prior_uses_even_noncomparable_month_and_rejects_conflict():
    frame = _fixture()
    # December is nonflat, but November was flat and noncomparable.
    frame.loc[
        frame.model.eq("GLM") & frame.target_date.dt.month.eq(12),
        "flat_signal",
    ] = False
    result = analyze_costs(frame, (0, 25))
    cond = (
        result["robustness_conditional"]
        .query('period == "original" and weighting == "VW" and cost_bps == 25')
        .set_index("condition")
    )
    assert cond.loc["nonflat", "months"] == 2
    assert cond.loc["nonflat_with_nonflat_prior", "months"] == 0
    frame.loc[
        frame.model.eq("GLM")
        & frame.target_date.dt.month.eq(12)
        & frame.weighting.eq("VW"),
        "flat_signal",
    ] = True
    with pytest.raises(ValueError, match="disagrees across weightings"):
        analyze_costs(frame, (0, 25))


def test_published_robustness_counts_and_core_claims():
    path = ROOT / "publication/p12/transaction_cost_inputs/monthly_portfolios.csv"
    frame = pd.read_csv(path)
    tables = analyze_costs(frame, (0, 25, 50))
    status = tables["robustness_model_status"]
    assert set(status.query('flag_status == "flat_observed"').model) == {
        "ENet",
        "GLM",
        "GBRT",
        "PLS",
    }
    assert status.query('flag_status == "never_flat"').shape[0] == 8
    checked = tables["robustness_summary"].query('weighting == "VW"')
    full = checked.query('scope == "all_models"').set_index(["period", "cost_bps"])
    clean = checked.query('scope == "never_flat"').set_index(["period", "cost_bps"])
    primary = tables["cost_summary"].query('weighting == "VW"')
    for (period, fee), row in full.iterrows():
        original = primary.query("period == @period and cost_bps == @fee")
        assert row.positive_net_models == original.mean_net.gt(0).sum()
        assert row.models == len(original) == 12
        assert clean.loc[(period, fee), "models"] == 8
        assert row.common_months == clean.loc[(period, fee), "common_months"]
        assert row.common_months == (359 if period == "original" else 108)
    assert full.loc[("original", 50), "positive_net_models"] == 7
    assert full.loc[("update", 50), "positive_net_models"] == 2
    assert clean.loc[("original", 50), "positive_net_models"] == 7
    assert clean.loc[("update", 50), "positive_net_models"] == 1
    assert full.loc[("update", 25), "models_net_declined"] == 11
    assert clean.loc[("update", 25), "models_net_declined"] == 8
    expected_correlation = [0.625852, 0.949751]
    assert clean.xs(25, level="cost_bps").pearson_turnover_mean_return.tolist() == (
        pytest.approx(expected_correlation, abs=1e-6)
    )
    assert not checked.nn_turnover_monotonic.any()
    for field in (
        "nn4_net_premium",
        "nn4_net_change",
        "nn4_gross_change",
        "nn4_cost_savings",
    ):
        np.testing.assert_allclose(full[field], clean[field], equal_nan=True)
    assert clean.loc[("update", 25), "nn4_net_premium"] == pytest.approx(
        0.012642, abs=1e-6
    )
    assert clean.loc[("update", 25), "nn4_net_change"] == pytest.approx(
        -0.012964, abs=1e-6
    )
    conditional = (
        tables["robustness_conditional"]
        .query(
            'period == "update" and weighting == "VW" and model == "GLM" and cost_bps == 50'
        )
        .set_index("condition")
    )
    assert conditional.loc["nonflat", "months"] == 60
    assert conditional.loc["nonflat", "mean_net"] == pytest.approx(0.002865, abs=1e-6)
    stricter = conditional.loc["nonflat_with_nonflat_prior"]
    assert stricter.months == 58
    assert stricter.mean_net == pytest.approx(-0.000121, abs=1e-6)
    calendar = tables["robustness_calendar"].set_index("period")
    assert calendar.any_flat_months.tolist() == [84, 96]
    assert calendar.all_nonflat_months.tolist() == [275, 12]
    assert calendar.all_nonflat_with_nonflat_prior_months.tolist() == [272, 11]
    assert calendar.loc["update", "first_all_nonflat_month"] == pd.Timestamp(
        "2022-01-31"
    )
    assert calendar.loc["update", "last_all_nonflat_month"] == pd.Timestamp(
        "2022-12-31"
    )
