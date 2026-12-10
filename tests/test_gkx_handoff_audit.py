"""Exercise the strict final audit against independent small constructed tables."""

import json

import numpy as np
import pandas as pd
import pytest

import gkx_handoff_audit as audit_module
from gkx_costs import monthly_net_returns, summarize_transaction_costs
from gkx_exhibits import table_eight, table_seven


@pytest.fixture
def final_bundle(tmp_path, monkeypatch):
    # A small synthetic calendar, never represented as actual historical data.
    spans = {"original": ("2016-10", "2016-12"), "update": ("2017-01", "2017-03")}
    monkeypatch.setattr(audit_module, "PERIODS", spans)
    handoff, publication = tmp_path / "handoff", tmp_path / "publication"
    meta = {
        "sample": "Historical sample",
        "profile": "appendix",
        "binary_mode": "zero_one",
        "first_training_return": "1957-03",
        "first_validation": 1975,
        "first_test": 1987,
        "original_end": "2016-12",
        "committed_end_return": "2017-03",
        "panel_sha256": "synthetic-test-panel",
        "forecast_inputs": {
            "profile": "appendix",
            "panel_revision": "synthetic-test-panel",
        },
        "periods": {},
    }
    for period, (first, last) in spans.items():
        month = pd.period_range(first, last, freq="M").to_timestamp("M")
        eligible = pd.MultiIndex.from_product(
            [month, audit_module.ALL_MODELS], names=["target_date", "model"]
        ).to_frame(index=False)
        for field in (
            "eligible",
            "realized",
            "forecast_rows",
            "finite_forecasts",
            "realized_returns",
        ):
            eligible[field] = 100
        portfolio_rows, trades = [], []
        for k, date in enumerate(month):
            for j, model in enumerate(audit_module.PORTFOLIO_MODELS):
                for weighting in audit_module.WEIGHTINGS:
                    # Give every model a distinct mean/volatility ratio to
                    # avoid unstable ranking among floating-point Sharpe ties.
                    values = (
                        np.arange(1, 11)
                        * 0.001
                        * (1 + k * (0.1 + j / 50))
                        * (1 + j / 20)
                    )
                    h_l = values[-1] - values[0]
                    for name, value, n in zip(
                        audit_module.DECILES,
                        [*values, h_l],
                        [10] * 10 + [20],
                        strict=True,
                    ):
                        portfolio_rows.append(
                            dict(
                                target_date=date,
                                model=model,
                                weighting=weighting,
                                decile=name,
                                excess_return=value,
                                prediction=0.5 * value,
                                formation_prediction=0.5 * value,
                                weight_coverage=1.0,
                                min_leg_weight_coverage=1.0,
                                n_stocks=n,
                                n_stocks_observed=n,
                                flat_signal=False,
                            )
                        )
                    if period == "update" or k > 0:
                        turn = 0.6 + 0.01 * j + 0.02 * k
                        trades.append(
                            dict(
                                target_date=date,
                                model=model,
                                weighting=weighting,
                                turnover=turn,
                                full_turnover=2 * turn,
                                lagged_weight_coverage=1.0,
                            )
                        )
        pf, tr = pd.DataFrame(portfolio_rows), pd.DataFrame(trades)
        a, b = handoff / period, publication / period
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        t8 = table_eight(pf, tr, pd.DataFrame(index=month))
        for name, f in [
            ("forecast_counts", eligible),
            ("portfolio_monthly", pf),
            ("turnover_monthly", tr),
            ("table_08", t8),
        ]:
            f.to_csv(a / f"{name}.csv", index=False)
        t8.to_csv(b / "table_08.csv", index=False)
        table_seven(pf).to_csv(b / "table_07.csv", index=False)
        summarize_transaction_costs(monthly_net_returns(pf, tr)).to_csv(
            b / "table_costs.csv", index=False
        )
        t1 = (
            pd.MultiIndex.from_product(
                [("all", "top_1000", "bottom_1000"), audit_module.ALL_MODELS],
                names=["universe", "model"],
            )
            .to_frame(index=False)
            .assign(r2_oos_pct=0.11, stock_months=100 * len(month), months=len(month))
        )
        t1.to_csv(b / "table_01.csv", index=False)
        pd.DataFrame({"status": ["pass"]}).to_csv(b / "validation.csv", index=False)
        meta["periods"][period] = dict(
            first_return=first,
            last_return=last,
            forecast_months=len(month),
            r2_oos_pct={m: 0.11 for m in audit_module.ALL_MODELS},
            validation={"pass": 1},
        )
    for p in (handoff, publication):
        (p / "run_summary.json").write_text(json.dumps(meta), encoding="utf-8")
    return handoff, publication


def test_complete_final_audit_matches_published_calculations(final_bundle):
    handoff, publication = final_bundle
    result = audit_module.audit(handoff, publication, publication_ref="fixture-only")
    assert result["status"] == "passed"
    assert result["periods"]["original"]["common_cost_months"] == 2
    assert result["periods"]["update"]["common_cost_months"] == 3
    assert result["periods"]["original"]["published_cost_checks"] == 1200


def test_final_audit_rejects_a_wrong_turnover_unit(final_bundle):
    handoff, publication = final_bundle
    path = handoff / "update/turnover_monthly.csv"
    tr = pd.read_csv(path)
    tr["full_turnover"] = tr.turnover
    tr.to_csv(path, index=False)
    with pytest.raises(ValueError, match="full turnover"):
        audit_module.audit(handoff, publication, publication_ref="fixture-only")


def test_final_audit_rejects_a_missing_forecast_model(final_bundle):
    handoff, publication = final_bundle
    path = handoff / "original/forecast_counts.csv"
    data = pd.read_csv(path)
    data[data.model.ne("NN5")].to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing or unexpected keys"):
        audit_module.audit(handoff, publication, publication_ref="fixture-only")


def test_final_audit_rejects_inconsistent_spread(final_bundle):
    handoff, publication = final_bundle
    path = handoff / "original/portfolio_monthly.csv"
    data = pd.read_csv(path)
    data.loc[data.decile.eq("H-L"), "excess_return"] += 0.0001
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="H-L excess_return"):
        audit_module.audit(handoff, publication, publication_ref="fixture-only")


def test_unified_baseline_uses_generated_calendar_not_pinned_dates(final_bundle):
    from gkx_cost_inputs import baseline_from_run

    handoff, _ = final_bundle
    frame, meta = baseline_from_run(handoff, source_ref="fixture-source-test")
    assert meta["source_kind"] == "generated_run"
    assert meta["periods"]["original"]["first_return"] == "2016-10"
    assert frame.model.nunique() == 12
    assert len(frame) == 6 * 12 * 2
    assert frame.loc[frame.comparable].groupby(
        "period"
    ).target_date.nunique().to_dict() == {
        "original": 2,
        "update": 3,
    }
    # Rebuild with an original-only run, leaving the untouched files for the
    # existing update in place; only the declared period is collected.
    manifest_path = handoff / "run_summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["periods"] = {"original": manifest["periods"]["original"]}
    manifest["committed_end_return"] = "2016-12"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    original, meta = baseline_from_run(handoff, source_ref="fixture-source-test")
    assert set(original.period) == {"original"}
    assert meta["committed_end_return"] == "2016-12"


def test_generated_smoke_without_forecast_count_files(final_bundle, tmp_path):
    from gkx_cost_inputs import FORECAST_FIELDS, baseline_from_run

    handoff, _ = final_bundle
    smoke = tmp_path / "smoke"
    smoke.mkdir()
    manifest = json.loads((handoff / "run_summary.json").read_text(encoding="utf-8"))
    manifest.update(sample="Synthetic test data", profile="smoke")
    (smoke / "run_summary.json").write_text(json.dumps(manifest), encoding="utf-8")
    for period in manifest["periods"]:
        (smoke / period).mkdir()
        for f in ("portfolio_monthly.csv", "turnover_monthly.csv", "table_08.csv"):
            (smoke / period / f).write_bytes((handoff / period / f).read_bytes())
    frame, _ = baseline_from_run(smoke, source_ref="fixture-only", fixture=True)
    assert len(frame) == 144
    assert frame[FORECAST_FIELDS].isna().all(axis=None)
    with pytest.raises(ValueError, match="Expected a Historical sample"):
        baseline_from_run(smoke, source_ref="fixture-only")
