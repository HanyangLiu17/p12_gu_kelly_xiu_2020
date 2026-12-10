"""Interrupted fits, incompatible shards and completed pre-split years."""

import json

import pytest

from gkx.pipeline.artifacts import _json
from gkx.pipeline.model_tasks import assemble_years, missing_tasks


def save_fits(path, year, names, signature):
    directory = path / "years" / str(year)
    for name in names:
        folder = directory / name
        folder.mkdir(parents=True, exist_ok=True)
        _json(folder / "fit.json", {"year": year, "model": name})
        for item in ("predictions.csv", "importance.csv", "checkpoint.pkl"):
            (folder / item).write_bytes(name.encode())
    _json(
        directory / "complete.json",
        {"year": year, "models": names, "signature": signature},
    )
    return directory


def test_retry_assembles_only_complete_matching_fits(tmp_path):
    destination = tmp_path / "full"
    sources = {m: (tmp_path / m, m + "-signature") for m in ("OLS", "GBRT")}
    args = ([1987], destination, "full-signature", sources)
    save_fits(tmp_path / "OLS", 1987, ["OLS"], "OLS-signature")
    interrupted = tmp_path / "GBRT/years/.1987-temporary/1987/GBRT"
    interrupted.mkdir(parents=True)
    (interrupted / "predictions.csv").write_bytes(b"partial")
    final = destination / "years/1987"

    assert list(missing_tasks(*args)) == [(1987, "GBRT")]
    with pytest.raises(ValueError, match="1987 GBRT"):
        assemble_years(*args)
    assert not final.exists()

    source = save_fits(tmp_path / "GBRT", 1987, ["GBRT"], "wrong-signature")
    assert list(missing_tasks(*args)) == [(1987, "GBRT")]
    with pytest.raises(ValueError, match="1987 GBRT"):
        assemble_years(*args)
    assert not final.exists()
    save_fits(tmp_path / "GBRT", 1987, ["GBRT"], "GBRT-signature")
    (source / "GBRT/checkpoint.pkl").unlink()
    assert list(missing_tasks(*args)) == [(1987, "GBRT")]
    save_fits(tmp_path / "GBRT", 1987, ["GBRT"], "GBRT-signature")

    assemble_years(*args)
    assert list(missing_tasks(*args)) == []
    assert (final / "GBRT/predictions.csv").read_bytes() == b"GBRT"
    assert json.loads((final / "complete.json").read_text())["models"] == [
        "OLS",
        "GBRT",
    ]
    before = (final / "complete.json").stat().st_mtime_ns
    assemble_years(*args)
    assert (final / "complete.json").stat().st_mtime_ns == before


def test_reuses_legacy_year_and_identifies_wrong_model(tmp_path):
    names = ["OLS", "RF"]
    sources = {name: (tmp_path / name, name) for name in names}
    final = save_fits(tmp_path / "full", 1987, names, "full")
    args = ([1987], tmp_path / "full", "full", sources)
    assert list(missing_tasks(*args)) == []
    assemble_years(*args)
    (final / "RF").rename(final / "GBRT")
    assert list(missing_tasks(*args)) == [(1987, "OLS"), (1987, "RF")]
    single = save_fits(tmp_path / "RF", 1987, ["RF"], "RF")
    _json(single / "RF/fit.json", {"year": 1988, "model": "RF"})
    assert (1987, "RF") in list(missing_tasks(*args))
