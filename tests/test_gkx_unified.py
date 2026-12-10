"""Test source selection, forecast alignment and restartable imports."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gkx_unified_data import checked_forecast, source_token
from gkx_unified_selection import (
    AUTHORS,
    UNIVERSES,
    distances,
    pooled_choice,
    select,
    stock_history,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/team"))
from sync_midway import summarize


def candidate(sse, den, who, mse=1):
    return {
        "sums": np.column_stack([sse, den, [100] * 3]),
        "meta": {
            "validation_mse": mse,
            "validation_rows": 20,
            "first_validation_year": 1975,
        },
        "comparable": True,
        "path": Path(who),
        "sha": who,
    }


def test_joint_pooled_minimum_matches_exhaustive_search():
    rng = np.random.default_rng(32800)
    pairs = {}
    for year in range(1987, 1996):
        den = rng.uniform(3, 200, 3)
        pairs[year] = {
            a: candidate(den * rng.uniform(0.8, 1.2, 3), den, a) for a in AUTHORS
        }
    target = np.array([-0.5, 0.3, 0.4])
    chosen = pooled_choice(pairs, target)

    def loss(t):
        return distances(
            sum(pairs[y][a]["sums"] for y, a in zip(pairs, t, strict=True)), target
        )

    assert loss(chosen.values()) == pytest.approx(
        min(loss(t) for t in product(AUTHORS, repeat=len(pairs))), abs=1e-11
    )
    pairs[1987]["jerry"]["sums"][0, 1] += 1
    with pytest.raises(ValueError, match="denominator"):
        pooled_choice(pairs, target)


def test_paper_has_no_annual_targets_and_update_selection_is_pretest(tmp_path):
    den = np.ones(3) * 100
    annual = {
        year: {
            "ivonne": candidate(den, den, "ivonne", 0.2),
            "jerry": candidate(den * 0.97, den, "jerry", 0.1),
        }
        for year in range(1987, 2018)
    }
    annual[1992]["jerry"]["eligible"] = False
    cfg = {"policy": "paper", "meta": {"historical": True}}
    _, rows = select(cfg, {"RF": annual})
    by_year = {r["year"]: r for r in rows}
    assert by_year[1992]["source"] == "ivonne"
    assert by_year[2017]["source"] == "jerry" and "pre-test" in by_year[2017]["rule"]
    assert "pooled" in by_year[1990]["rule"]
    path = tmp_path / "annual.csv"
    pd.DataFrame(
        [
            {
                "year": 1990,
                "model": "RF",
                "universe": u,
                "r2_oos_pct": 3,
                "source": "supplied annual series",
            }
            for u in UNIVERSES
        ]
    ).to_csv(path, index=False)
    cfg["annual_targets"] = path
    _, rows = select(cfg, {"RF": annual})
    target = next(r for r in rows if r["year"] == 1990)
    assert target["source"] == "jerry" and "annual reference" in target["rule"]
    annual[2017] = {}
    assert select(cfg, {"RF": annual})[1][-1]["source"] is None
    cfg = {"policy": "validation", "meta": {"historical": True}}
    partial = {"RF": {2016: annual[2016]}}
    partial["RF"][2016]["jerry"]["comparable"] = False
    assert select(cfg, partial)[1][0]["source"] == "ivonne"


def test_alignment_rejects_invalid_forecast_and_uses_canonical_outcomes():
    truth = pd.DataFrame(
        {
            "target_date": pd.to_datetime(["2015-01-31"] * 2),
            "date": pd.to_datetime(["2014-12-31"] * 2),
            "permno": [4, 6],
            "excess_return": [0.2, 0.5],
        }
    )
    forecasts = truth.copy().assign(prediction=[0.1, 0.4])
    np.testing.assert_array_equal(
        checked_forecast(forecasts.iloc[::-1], truth, 2015, "RF").prediction, [0.1, 0.4]
    )
    for invalid in (
        forecasts.iloc[:1],
        forecasts.assign(prediction=[0.2, np.nan]),
        forecasts.assign(permno=4),
        forecasts.assign(excess_return=0.3),
        forecasts.assign(date=pd.Timestamp("2014-11-30")),
    ):
        with pytest.raises(ValueError):
            checked_forecast(invalid, truth, 2015, "RF")


def test_stock_history_is_strictly_prior_and_handles_new_issues():
    returns = pd.DataFrame(
        {
            "permno": [1, 1, 1, 1, 2],
            "target_date": pd.to_datetime(
                ["2000-01-31", "2000-02-29", "2000-03-31", "2000-04-30", "2000-04-30"]
            ),
            "excess_return": [0.1, np.nan, 0.3, -2, 0.2],
        }
    )
    np.testing.assert_allclose(
        stock_history(returns).stock_prior,
        [np.nan, 0.1, 0.1, 0.2, np.nan],
        equal_nan=True,
    )


def test_forecast_source_identity_changes_on_replacement(tmp_path):
    (tmp_path / "predictions.csv").write_text("old")
    old = source_token(tmp_path, "forecasts")
    (tmp_path / "predictions.csv").write_text("new")
    assert old != source_token(tmp_path, "forecasts")


def test_midway_controller_count_excludes_preparation():
    ready = dict(
        first_year=2025,
        last_year=2025,
        models={"RF": {}},
        signature="shared",
        train_end="2025-12",
        report_end="2025-12",
    )
    payload = dict(
        ready=ready,
        ledger={
            "status": "ACTIVE",
            "updated": 1,
            "tasks": {
                "prepare": {"state": "DONE"},
                "2025/RF": {"state": "SUBMITTED", "attempts": [{"job": "7"}]},
            },
        },
        source={"head": "head"},
        archives=[],
    )
    state = summarize(payload)
    assert state["model_year_counts"] == {"SUBMITTED": 1}
    assert state["tasks"]["2025/RF"]["job"] == "7"
    payload["ledger"]["tasks"].pop("2025/RF")
    with pytest.raises(ValueError, match="do not match"):
        summarize(payload)


def test_resume_refits_nonconverged_and_damaged_shards(tmp_path):
    from gkx_unified import reusable_shard
    from gkx_unified_data import digest, save

    cfg = {"data_id": "panel", "engine_hash": "engine", "action": "resume"}
    for name in ("predictions.parquet", "importance.parquet"):
        (tmp_path / name).write_bytes(b"placeholder for checksum test")
    meta = tmp_path / "selection.json"
    for converged in (True, False):
        save(meta, {"parameters": {"optimizer": {"converged": converged}}})
        files = {
            name: digest(tmp_path / name)
            for name in ("selection.json", "importance.parquet", "predictions.parquet")
        }
        save(
            tmp_path / "receipt.json",
            {
                "author": "jerry",
                "year": 2003,
                "model": "ENet",
                "source_token": None,
                "files": files,
                **cfg,
            },
        )
        assert reusable_shard(tmp_path, cfg, "jerry", 2003, "ENet", None) is converged
    (tmp_path / "receipt.json").write_text("{")
    assert not reusable_shard(tmp_path, cfg, "jerry", 2003, "ENet", None)
