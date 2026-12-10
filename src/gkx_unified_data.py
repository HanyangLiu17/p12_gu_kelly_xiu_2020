"""Prepare and identify the one ranked panel used by both FINM 32800 estimators."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from filelock import FileLock

from gkx_fixture import make_fixture
from gkx_inputs import fetch_public
from gkx_panel import CHARACTERISTICS, MACRO_PREDICTORS, prepare_panel
from gkx_prepare import _write_ranked, prepare_study
from gkx_study import SOURCES, _calendar_counts

FILES = (
    "panel.parquet",
    "monthly.parquet",
    "coverage.parquet",
    "filter_counts.parquet",
)
ROOT = Path(__file__).resolve().parents[1]
# All model families run in the offline demonstration. Shrink the synthetic design only.
SMALL = ("mvel1", "bm", "mom12m", "mom1m", "turn", "retvol", "lev", "ep")
SMALL_MACRO = MACRO_PREDICTORS[:2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    """Commit a JSON record atomically on the same volume."""
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False, default=str)
        f.write("\n")
    os.replace(f.name, path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def make_shared_fixture(out):
    """Create one synthetic original year and one update year."""
    stocks, monthly = make_fixture(CHARACTERISTICS)
    start, end = "2010-01", "2016-12"
    panel = prepare_panel(stocks, monthly, start=start, end=end)
    out.mkdir()
    _write_ranked(panel, out / FILES[0], None).to_parquet(out / FILES[2], index=False)
    _calendar_counts(stocks, panel, start, end).to_parquet(out / FILES[3], index=False)
    monthly.to_parquet(out / FILES[1], index=False)
    save(
        out / "manifest.json",
        {
            "sample": "Synthetic test data",
            "historical": False,
            "first_training_return": start,
            "committed_end_return": end,
            "original_end": "2015-12",
            "first_test": 2015,
            "first_validation": 2013,
            "binary_mode": "zero_one",
            "panel_sha256": digest(out / FILES[0]),
        },
    )


def prepared_source(out, snapshot, public, end, fixture, existing=None):
    """Build once or verify an explicitly mounted Ivonne prepared directory."""
    if existing is not None:
        target = Path(existing).resolve()
    elif fixture:
        target = out / "prepared-fixture"
    else:
        # A revised input vintage gets its own prepared directory.
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(snapshot) + ".lock"):
            if not all((snapshot / f"{name}.parquet").is_file() for name in SOURCES):
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "src/gkx_wrds_export.py"),
                        "--connect",
                        "--through",
                        end,
                        "--output",
                        str(snapshot),
                    ],
                    check=True,
                )
        public.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(public) + ".lock"):
            if not all(
                (public / n).is_file()
                for n in ("monthly.parquet", "cpi.parquet", "manifest.json")
            ):
                fetch_public(public)
        sources = [snapshot / f"{n}.parquet" for n in SOURCES]
        sources += [
            p
            for p in [snapshot / "delists.parquet", snapshot / "export_manifest.json"]
            if p.exists()
        ]
        sources += [
            public / n for n in ("monthly.parquet", "cpi.parquet", "manifest.json")
        ]
        sources += [
            ROOT / "src" / f"gkx_{n}.py"
            for n in (
                "panel",
                "prepare",
                "study",
                "market_features",
                "accounting_features",
                "inputs",
            )
        ]
        target = (
            out / "prepared" / fingerprint([end, [digest(p) for p in sources]])[:20]
        )
    if existing is None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock"):
            if not target.exists():
                if fixture:
                    with TemporaryDirectory(dir=target.parent) as temp:
                        stage = Path(temp) / "data"
                        make_shared_fixture(stage)
                        stage.rename(target)
                else:
                    prepare_study(target, snapshot=snapshot, public=public, end=end)
    meta = load(target / "manifest.json")
    if fixture == meta.get("historical", True):
        raise ValueError(
            "Prepared historical/fixture designation does not match this run"
        )
    if not fixture and meta["committed_end_return"] != end:
        raise ValueError(
            f"Prepared panel ends {meta['committed_end_return']}, requested {end}"
        )
    hashes = {name: digest(target / name) for name in FILES}
    for name, sha in hashes.items():
        field = Path(name).stem + "_sha256"
        if meta.get(field) and meta[field] != sha:
            raise ValueError(f"Prepared checksum mismatch: {name}")
    hashes["manifest.json"] = digest(target / "manifest.json")
    return target, meta, fingerprint(hashes)


def year_panel(prepared, year, *, history=False, columns=None):
    filters = [("target_date", "<", pd.Timestamp(year + 1, 1, 1))]
    if not history:
        filters.append(("target_date", ">=", pd.Timestamp(year, 1, 1)))
    return pd.read_parquet(
        Path(prepared) / "panel.parquet", filters=filters, columns=columns
    ).sort_values(["target_date", "permno"], ignore_index=True)


def checked_forecast(frame, truth, year, name):
    """Validate forecast keys, dates and realized returns against the common panel."""
    keys = ["target_date", "permno"]
    if len(frame) != len(truth) or truth.empty or truth.duplicated(keys).any():
        raise ValueError("forecast/panel observation counts or keys differ")
    if "model" in frame and not frame.model.eq(name).all():
        raise ValueError("forecast contains another model")
    forecast = frame.copy(deep=False)
    if "target_date" not in forecast:
        forecast = forecast.rename(columns={"date": "target_date"})
    if forecast.duplicated(keys).any():
        raise ValueError("duplicate forecast key")
    if "date" in forecast and "date" in truth:
        dates = truth[keys + ["date"]].merge(
            forecast[keys + ["date"]], on=keys, validate="1:1"
        )
        if not dates.date_x.equals(dates.date_y):
            raise ValueError("candidate formation dates differ from common panel")
    joined = truth.merge(
        forecast[[*keys, "prediction"]], on=keys, how="left", validate="1:1"
    )
    if (
        not joined.target_date.dt.year.eq(year).all()
        or not np.isfinite(joined.prediction).all()
    ):
        raise ValueError("missing, nonfinite or off-year forecast")
    # Never let a copied prediction file replace realized returns or portfolio weights.
    if "excess_return" in forecast:
        old = truth[keys + ["excess_return"]].merge(
            forecast[keys + ["excess_return"]], on=keys, validate="1:1"
        )
        if not np.allclose(
            old.excess_return_x,
            old.excess_return_y,
            rtol=1e-6,
            atol=1e-8,
            equal_nan=True,
        ):
            raise ValueError("candidate realized returns differ from common panel")
    return joined


def eligible_fit(meta):
    flags = [meta.get("converged")]
    params = meta.get("parameters")
    if isinstance(params, dict):
        flags.append(params.get("converged"))
        if isinstance(params.get("optimizer"), dict):
            flags.append(params["optimizer"].get("converged"))
    return not any(flag is False for flag in flags)


def legacy_panel_matches(directory, expected):
    if not expected:
        return False
    for root in (directory, *list(directory.parents)[:4]):
        for name in ("run_summary.json", "manifest.json"):
            if not (root / name).is_file():
                continue
            record = load(root / name)
            hashes = (
                record.get("panel_sha256"),
                record.get("snapshot_hashes", {}).get("panel.parquet"),
                record.get("forecast_inputs", {}).get("panel_revision"),
            )
            if expected in hashes:
                return True
    return False


def input_path(config, author, year, model):
    if not config["sources"][author]:
        return None
    root = Path(config["sources"][author])
    # A caller selects one Ivonne run hash, never an arbitrary glob across runs.
    for p in [
        root / str(year) / model,
        root / author / str(year) / model,
        root / "years" / str(year) / model,
        root / "accepted" / str(year) / model,
    ]:
        if p.is_dir():
            return p
    return root / str(year) / model


def source_token(source, action):
    if source is None:
        return None
    if action == "weights":
        names = (
            "weights.pkl",
            "checkpoint.pkl",
            "fit.json",
            "selection.json",
            "importance.parquet",
            "importance.csv",
            "receipt.json",
        )
    else:
        names = (
            "predictions.parquet",
            "predictions.csv",
            "fit.json",
            "selection.json",
            "importance.parquet",
            "importance.csv",
            "receipt.json",
        )
    files = [(n, digest(source / n)) for n in names if (source / n).is_file()]
    if source.is_dir() and not (source / "receipt.json").exists():
        for depth, root in enumerate((source, *list(source.parents)[:4])):
            for name in ("manifest.json", "run_summary.json"):
                if (root / name).is_file():
                    files.append((f"{depth}/{name}", digest(root / name)))
    return fingerprint(files)
