"""Offline checks for GKX calendar boundaries, model families and importance."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gkx_models  # noqa: E402
from gkx_models import (  # noqa: E402
    BASELINE_FEATURES,
    MODEL_NAMES,
    _component_fits,
    _design,
    _importance,
    _Linear,
    fit_predict,
)


@pytest.fixture
def panel():
    """Two stocks per month with stable features and a known return function."""
    rng = np.random.default_rng(51)
    dates = pd.date_range("1983-01-31", "1988-12-31", freq="ME")
    n_stocks = 3
    n = len(dates) * n_stocks
    frame = pd.DataFrame(rng.uniform(-1, 1, (n, 3)), columns=list(BASELINE_FEATURES))
    frame["target_date"] = dates.repeat(n_stocks)
    frame["date"] = frame["target_date"] - pd.offsets.MonthEnd(1)
    frame["permno"] = np.tile([1, 2, 3], len(dates))
    frame["sic2"] = np.tile([11, 22, 22], len(dates))
    frame["macro_dp"] = rng.normal(size=len(dates)).repeat(n_stocks)
    frame["market_cap"] = 10.0 * frame["permno"]
    frame["rf"] = 0.002
    frame["excess_return"] = 0.001 + 0.025 * frame["mvel1"] - 0.01 * frame["bm"]
    frame["ret"] = frame["excess_return"] + frame["rf"]
    return frame


def fit(panel, **kwargs):
    """Run a short study with a two-year rolling validation window."""
    options = {
        "characteristics": BASELINE_FEATURES,
        "macros": ("macro_dp",),
        "first_year": 1987,
        "last_year": 1987,
        "first_validation_year": 1985,
        "profile": "smoke",
    }
    return fit_predict(panel, **(options | kwargs))


def test_all_models_generate_forecasts_and_importance(panel):
    """Exercise the 13 paper methods with actual training on small inputs."""
    results = fit(panel, importance=True)
    assert results.selection["model"].tolist() == list(MODEL_NAMES)
    assert results.selection["forecast_rows"].eq(36).all()
    assert results.selection["train_rows"].eq(72).all()
    assert results.selection["validation_rows"].eq(72).all()
    assert len(results.predictions) == 36 * len(MODEL_NAMES)
    assert not results.predictions.duplicated(["permno", "target_date", "model"]).any()
    assert np.isfinite(results.predictions["prediction"]).all()
    assert results.predictions["rf"].eq(0.002).all()
    assert set(results.importance["model"]) == set(MODEL_NAMES[2:])
    assert set(results.importance["variable"]) == {
        *BASELINE_FEATURES,
        "sic2",
        "macro_dp",
    }
    assert np.isfinite(results.importance["importance"]).all()
    baseline = results.predictions.query("model == 'OLS-3'")
    np.testing.assert_allclose(
        baseline["prediction"], baseline["excess_return"], atol=1e-7
    )


def test_test_returns_and_new_industries_cannot_influence_1987_fit(panel):
    """Future labels and SIC levels cannot feed the prior annual fit."""
    before = fit(panel, model_names=("OLS", "PCR"))
    changed = panel.copy()
    changed.loc[changed["target_date"].dt.year >= 1987, "excess_return"] = np.nan
    changed.loc[changed["target_date"].dt.year == 1988, "sic2"] = 76
    after = fit(changed, model_names=("OLS", "PCR"))
    np.testing.assert_array_equal(
        before.predictions["prediction"], after.predictions["prediction"]
    )
    pd.testing.assert_frame_equal(before.selection, after.selection)
    assert after.predictions["excess_return"].isna().all()


def test_scheduler_subset_preserves_later_year_split(panel):
    """Fitting one later year gives the same values as the continuous run."""
    all_years = fit(panel, last_year=1988, model_names=("OLS-3",))
    one_year = fit(
        panel, last_year=1988, forecast_years=(1988,), model_names=("OLS-3",)
    )
    expected = all_years.predictions[
        all_years.predictions["target_date"].dt.year.eq(1988)
    ]
    pd.testing.assert_frame_equal(one_year.predictions, expected.reset_index(drop=True))
    chosen = one_year.selection.iloc[0]
    assert (
        chosen["first_validation_year"],
        chosen["train_rows"],
        chosen["validation_rows"],
    ) == (1986, 108, 72)


def test_rejects_nonadjacent_return_dates(panel):
    """The next-month target key catches forward-date alignment errors."""
    panel.loc[0, "target_date"] += pd.offsets.MonthEnd(1)
    with pytest.raises(ValueError, match="one month after"):
        fit(panel, model_names=("OLS-3",))


def test_simpls_matches_sklearn_pls_for_a_single_target():
    """Verify the small-matrix SIMPLS computation against an independent estimator."""
    rng = np.random.default_rng(34)
    x = rng.normal(size=(100, 5)).astype(np.float32)
    x[:, 3] *= 9
    y = x[:, 3] - x[:, 1] + rng.normal(size=len(x))
    for count, estimator in _component_fits(x, y, "PLS", [1, 2, 3]):
        expected = PLSRegression(n_components=count, scale=False).fit(x, y).predict(x)
        np.testing.assert_allclose(estimator.predict(x), expected.ravel(), atol=1e-6)


def test_macro_and_characteristic_ablation_groups(panel):
    """Zeroing a characteristic removes its main effect and interaction together."""
    characteristics = ("mvel1", "bm")
    x = _design(panel, characteristics, ("macro_dp",), ())
    np.testing.assert_allclose(x[:, 2], panel["mvel1"] * panel["macro_dp"], atol=1e-7)
    estimator = _Linear(np.array([1.0, 0.0, 2.0, 0.0]), 0.0)
    y = estimator.predict(x)
    values = {
        key: value
        for _, key, value in _importance(
            estimator, x, y, characteristics, ("macro_dp",), ()
        )
    }
    assert values["mvel1"] == pytest.approx(1.0)
    assert values["bm"] == pytest.approx(0)
    assert values["macro_dp"] == pytest.approx(
        np.square(2.0 * x[:, 2]).sum() / np.square(y).sum()
    )


def test_chunked_spline_design_matches_dense_design(panel, monkeypatch):
    """Compare big-matrix spline products with the dense calculation."""
    model = ("GLM",)
    full = fit(panel, model_names=model, importance=True)
    monkeypatch.setattr(gkx_models, "MAX_DENSE_SPLINE_BYTES", 0)
    monkeypatch.setattr(gkx_models, "CHUNK_ROWS", 32)
    chunked = fit(panel, model_names=model, importance=True)
    np.testing.assert_allclose(
        full.predictions["prediction"], chunked.predictions["prediction"], atol=5e-6
    )
    np.testing.assert_allclose(
        full.importance["importance"], chunked.importance["importance"], atol=5e-6
    )


def test_macro_standardization_makes_linear_models_scale_invariant(panel):
    """Positive macro rescaling leaves linear and tree forecasts unchanged without lookahead."""
    rescaled = panel.copy()
    rescaled["macro_dp"] = rescaled["macro_dp"] * 100.0
    base = fit(
        panel,
        model_names=("OLS-3", "OLS", "PCR", "PLS", "ENet", "GLM", "RF", "GBRT"),
        importance=True,
    )
    scaled = fit(
        rescaled,
        model_names=("OLS-3", "OLS", "PCR", "PLS", "ENet", "GLM", "RF", "GBRT"),
        importance=True,
    )
    np.testing.assert_allclose(
        base.predictions["prediction"], scaled.predictions["prediction"], atol=1e-5
    )
    np.testing.assert_allclose(
        base.importance["importance"], scaled.importance["importance"], atol=1e-5
    )
