"""Tests for the small, validated public aggregate pin consumed by the cost study."""

import json
from pathlib import Path

import pandas as pd
import pytest

from gkx_cost_inputs import (
    BASELINE_AUDIT,
    BASELINE_FILE,
    BASELINE_MANIFEST,
    PORTFOLIO_MODELS,
    _canonical_hash,
    load_cost_baseline,
)

PUBLICATION = Path(__file__).resolve().parents[1] / "publication/p12"
PIN = PUBLICATION / "transaction_cost_inputs"


def test_public_aggregate_pin_matches_the_reviewed_v4_run():
    baseline, meta = load_cost_baseline(PIN)
    assert meta["source_kind"] == "pinned_aggregate"
    assert meta["source_ref"] == "e5b1873fe26cdc06226003912b3afcdbb645f784"
    assert meta["periods"]["original"]["validation"] == {"pass": 910, "outside tolerance": 385}
    assert meta["periods"]["original"]["r2_oos_pct"]["OLS"] == pytest.approx(-3.3266222459689354)
    assert set(baseline.model) == set(PORTFOLIO_MODELS)
    assert len(baseline) == 11232
    assert baseline.full_turnover.count() == 11208
    assert baseline.loc[baseline.comparable].groupby(
        "period"
    ).target_date.nunique().to_dict() == {
        "original": 359,
        "update": 108,
    }
    assert baseline.loc[baseline.full_turnover.isna(), "target_date"].nunique() == 1
    assert not {"permno", "gvkey", "cusip", "ticker"} & set(baseline.columns)


def _copy_pin(tmp_path):
    """Keep the real pin immutable; manipulate isolated copies only."""
    target = tmp_path / "pin"
    target.mkdir()
    for name in (BASELINE_FILE, BASELINE_MANIFEST, BASELINE_AUDIT):
        (target / name).write_bytes((PIN / name).read_bytes())
    return target


def _refresh_hash(pin):
    path = pin / BASELINE_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["snapshot_sha256_lf"][BASELINE_FILE] = _canonical_hash(pin / BASELINE_FILE)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_pin_rejects_modified_bytes_before_computing(tmp_path):
    pin = _copy_pin(tmp_path)
    with (pin / BASELINE_FILE).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="digest disagrees"):
        load_cost_baseline(pin, publication=PUBLICATION)


@pytest.mark.parametrize(
    "corruption, message",
    [
        ("calendar", "baseline key|missing .*expected keys"),
        ("turnover", "invalid full turnover"),
        ("comparable", "invalid paired/common"),
        ("coverage", "inconsistent forecast"),
    ],
)
def test_pin_rejects_corrupted_data_even_with_new_hash(tmp_path, corruption, message):
    pin = _copy_pin(tmp_path)
    data = pd.read_csv(pin / BASELINE_FILE, float_precision="round_trip")
    observed = data.index[data.comparable][0]
    if corruption == "calendar":
        data = data.iloc[1:]
    elif corruption == "turnover":
        data.loc[observed, "full_turnover"] *= 0.5
    elif corruption == "comparable":
        data.loc[observed, "comparable"] = False
    else:
        data.loc[observed, "eligible"] += 1
    data.to_csv(pin / BASELINE_FILE, index=False)
    _refresh_hash(pin)
    with pytest.raises(ValueError, match=message):
        load_cost_baseline(pin, publication=PUBLICATION)


def test_pin_rejects_publication_from_different_run(tmp_path):
    public = tmp_path / "publication"
    public.mkdir()
    meta = json.loads((PUBLICATION / "run_summary.json").read_text(encoding="utf-8"))
    meta["periods"]["original"]["r2_oos_pct"]["NN4"] += 1
    (public / "run_summary.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Publication run summary disagrees: periods"):
        load_cost_baseline(PIN, publication=public)
