"""Coordinate immutable input snapshots, independently resumable year jobs, and reports."""

import hashlib
from importlib.metadata import version
import json
import logging
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits

from settings import COST_GRID_BPS, FIRST_OOS_YEAR, ORIGINAL_END_YEAR, START_DATE, run_dirs

from .data import snapshot_path
from .features import CHARS, MACROS
from .models import MODEL_NAMES, check_candidates, model_grid


LOG = logging.getLogger(__name__)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _json(path, value):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _install_directory(source, destination):
    """All writers hold the same target lock. A failed publish restores the last completed result."""
    backup = source.parent / ("previous-" + uuid4().hex)
    if destination.exists():
        destination.rename(backup)
    try:
        source.rename(destination)
    except BaseException:
        if backup.exists():
            backup.rename(destination)
        raise


def _experiment(args):
    selected = (
        MODEL_NAMES if not args.models else tuple(x.strip() for x in args.models.split(","))
    )
    if not selected or set(selected) - set(MODEL_NAMES) or len(selected) != len(set(selected)):
        raise ValueError(f'Choose distinct models from {", ".join(MODEL_NAMES)}')
    names = tuple(name for name in MODEL_NAMES if name in selected)
    custom = _read(args.grid) if args.grid else {}
    if not isinstance(custom, dict) or set(custom) - set(names):
        raise ValueError("Grid keys must be selected model names")
    for name, candidates in custom.items():
        check_candidates(name, candidates)
    path = run_dirs(args.root)[1] / args.data / args.profile
    if names != MODEL_NAMES or custom or args.seed != 32800:
        path /= "spec-" + _digest([names, custom, args.seed])[:12]
    return names, custom, path


def _years(args, panel):
    dates = pd.to_datetime(panel.target_date)
    available = sorted(
        dates.loc[panel.excess_return.notna()].dt.year.unique().astype(int).tolist()
    )
    first = 2003 if args.data == "debug" else FIRST_OOS_YEAR
    allowed = [y for y in available if y >= first]
    if args.data == "real" and args.period != "all":
        allowed = [
            y for y in allowed if (y <= ORIGINAL_END_YEAR) == (args.period == "original")
        ]
    selected = (
        (
            [args.year]
            if args.year
            else sorted(set(int(y.strip()) for y in args.years.split(",")))
        )
        if (args.year or args.years)
        else allowed
    )
    if not selected or set(selected) - set(allowed):
        raise ValueError(f"OOS year selection unavailable. Eligible years: {allowed}")
    if args.data == "real":
        observed = pd.PeriodIndex(dates[panel.excess_return.notna()], freq="M").unique()
        expected = pd.period_range(
            START_DATE.strftime("%Y-%m"), f"{max(selected)-1}-12", freq="M"
        )
        missing = expected.difference(observed)
        if len(missing):
            raise ValueError(
                f"Real training requires continuous history since {START_DATE:%Y-%m}. First missing return month: {missing[0]}"
            )
    return selected, selected == allowed and args.period == "all"


def _signature(snapshot, names, args, custom):
    folder = Path(__file__).parent
    sources = [
        "models.py",
        "training.py",
        "features.py",
        "data.py",
        "accounting.py",
        "market_features.py",
    ]
    versions = {
        n: hashlib.sha256((folder / n).read_text(encoding="utf-8").encode()).hexdigest()
        for n in sources
    }
    return _digest(
        {
            "snapshot": snapshot["sha256"],
            "names": names,
            "profile": args.profile,
            "seed": args.seed,
            "grid": custom,
            "methods": versions,
        }
    )


def _shards(directory, names, require_checkpoint=True):
    files = sorted(directory.glob("*/fit.json"))
    if len(files) != len(names):
        raise ValueError(
            f"{directory}: expected {len(names)} fitted models; found {len(files)}"
        )
    required = ["predictions.csv", "importance.csv"]
    if require_checkpoint:
        required.append("checkpoint.pkl")
    for file in files:
        for item in required:
            if not (file.parent / item).is_file():
                raise FileNotFoundError(file.parent / item)
    return [f.parent for f in files]


def _train(panel, yrs, path, sig, names, args, custom):
    from .training import train_year, replay_year
    from shutil import copytree

    fitroot = path / "years"
    fitroot.mkdir(parents=True, exist_ok=True)
    for year in yrs:
        final = fitroot / str(year)
        with FileLock(str(fitroot / f"{year}.lock"), timeout=5):
            marker = final / "complete.json"
            matches = marker.is_file() and _read(marker)["signature"] == sig
            if args.action == "replay" and not matches:
                raise ValueError(
                    f"{year}: checkpoint and source snapshot must match the selected experiment"
                )
            if matches and args.action != "replay":
                try:
                    _shards(final, names)
                except (FileNotFoundError, ValueError) as exc:
                    LOG.warning("Rebuild incomplete artifacts for %s: %s", year, exc)
                else:
                    LOG.info("Reuse completed year %s", year)
                    continue
            LOG.info(
                "%s %s in %s",
                "Replay" if args.action == "replay" else "Train",
                year,
                args.profile,
            )
            with TemporaryDirectory(prefix=f".{year}-", dir=fitroot) as temporary:
                stage = Path(temporary)
                if args.action == "replay":
                    copytree(final, stage / str(year))
                    replay_year(panel, year=year, output=stage, models=names)
                else:
                    train_year(
                        panel,
                        year=year,
                        characteristics=CHARS,
                        macros=MACROS,
                        profile=args.profile,
                        debug=args.data == "debug",
                        output=stage,
                        seed=args.seed,
                        models=names,
                        device=args.device,
                        grid=custom,
                    )
                _shards(stage / str(year), names)
                _json(
                    stage / str(year) / "complete.json",
                    {"year": year, "signature": sig, "models": names},
                )
                _install_directory(stage / str(year), final)


def _report(panel, yrs, path, sig, names, args, snap, complete_period):
    from .figures import write_figures
    from .portfolios import decile_returns
    from .tables import write_tables

    from .costs import parse_cost_grid, write_cost_exhibits

    cost_grid = parse_cost_grid(args.cost_bps)
    if cost_grid != COST_GRID_BPS:
        path_for_report = path / "cost_scenarios" / _digest(cost_grid)[:12]
    else:
        path_for_report = path
    target = path_for_report / "exhibits"
    if not complete_period:
        target = (
            path_for_report
            / "periods"
            / (f"{yrs[0]}-{yrs[-1]}-" + _digest(yrs)[:6])
            / "exhibits"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    forecasts, scores = [], []
    for year in yrs:
        folder = path / "years" / str(year)
        with FileLock(str(folder.parent / f"{year}.lock"), timeout=5):
            marker = folder / "complete.json"
            if not marker.is_file() or _read(marker)["signature"] != sig:
                raise ValueError(
                    f"Year {year} is incomplete for this snapshot/configuration. Run train first."
                )
            for shard in _shards(folder, names, require_checkpoint=False):
                forecasts.append(pd.read_csv(shard / "predictions.csv", parse_dates=["date"]))
                sc = pd.read_csv(shard / "importance.csv")
                if not sc.empty:
                    scores.append(sc)
    preds = pd.concat(forecasts, ignore_index=True)
    if preds.duplicated(["date", "permno", "model"]).any() or set(preds.model) != set(names):
        raise ValueError("Invalid prediction keys or model coverage")
    ind = (
        pd.concat(scores, ignore_index=True)
        if scores
        else pd.DataFrame(columns=["year", "model", "kind", "variable", "delta_r2"])
    )
    lookup = panel[
        ["target_date", "permno", "date", "market_cap", "ret", "excess_return"]
    ].rename(columns={"date": "formation_date", "target_date": "date"})
    preds = preds.merge(
        lookup, on=["date", "permno"], validate="many_to_one", how="left", indicator=True
    )
    if not preds["_merge"].eq("both").all():
        raise ValueError("Forecast keys missing from the scoring snapshot")
    preds = preds.drop(columns="_merge")
    market = pd.read_parquet(snap / "monthly.parquet")
    coverage = pd.read_parquet(snap / "coverage.parquet")
    with (
        FileLock(str(target.parent / "render.lock"), timeout=5),
        TemporaryDirectory(dir=target.parent) as tmp,
    ):
        stage = Path(tmp) / "exhibits"
        stage.mkdir()
        scored = preds.dropna(subset=["prediction", "excess_return"]).copy()
        scored["error2"] = (scored.excess_return - scored.prediction) ** 2
        scored["baseline2"] = scored.excess_return**2
        summary = scored.groupby("model", sort=False).agg(
            n=("error2", "size"), sse=("error2", "sum"), zero_sse=("baseline2", "sum")
        )
        summary["r2_oos_percent"] = 100 * (
            1 - summary.sse / summary.zero_sse.where(summary.zero_sse > 0)
        )
        summary.to_csv(stage / "model_summary.csv")
        period = (
            "synthetic"
            if args.data == "debug"
            else scored.date.dt.year.le(ORIGINAL_END_YEAR).map(
                {True: "1987–2016", False: "2017+"}
            )
        )
        by_period = (
            scored.assign(period=period)
            .groupby(["model", "period"])
            .agg(
                first_month=("date", "min"),
                last_month=("date", "max"),
                months=("date", "nunique"),
                stock_months=("error2", "size"),
                sse=("error2", "sum"),
                zero_sse=("baseline2", "sum"),
            )
        )
        by_period["r2_oos_percent"] = 100 * (
            1 - by_period.sse / by_period.zero_sse.where(by_period.zero_sse > 0)
        )
        by_period.to_csv(stage / "forecast_periods.csv")
        if names == MODEL_NAMES:
            # Include December holdings when reporting a later subperiod in isolation.
            before = path / "years" / str(yrs[0] - 1)
            with_prior = preds
            if (before / "complete.json").is_file():
                with FileLock(str(before.parent / f"{yrs[0]-1}.lock"), timeout=5):
                    if _read(before / "complete.json")["signature"] == sig:
                        prev = pd.concat(
                            [
                                pd.read_csv(shard / "predictions.csv", parse_dates=["date"])
                                for shard in _shards(before, names, require_checkpoint=False)
                            ]
                        )
                        prev = prev.loc[prev.date.dt.month.eq(12)].merge(
                            lookup, on=["permno", "date"], validate="many_to_one"
                        )
                        with_prior = pd.concat([prev, preds], ignore_index=True)
            legs, turnover = decile_returns(with_prior)
            legs = legs[legs.date.dt.year.isin(yrs)]
            turnover = turnover[pd.to_datetime(turnover.date).dt.year.isin(yrs)]
            write_cost_exhibits(stage, legs, turnover, cost_grid, debug=args.data == "debug")
            write_tables(stage, preds, ind, panel, market, legs, turnover)
            write_figures(stage, ind, legs, market, coverage)
        meta = {
            "data": args.data,
            "profile": args.profile,
            "years": yrs,
            "models": names,
            "signature": sig,
            "first_target": scored.date.min(),
            "last_target": scored.date.max(),
            "fixture": args.data == "debug",
            "cost_bps": cost_grid,
            "snapshot_sha256": _read(snap / "manifest.json")["sha256"],
            "software": {
                "python": platform.python_version(),
                **{
                    p: version(p)
                    for p in (
                        "numpy",
                        "pandas",
                        "scipy",
                        "scikit-learn",
                        "pyarrow",
                        "torch",
                        "matplotlib",
                        "pypdf",
                    )
                },
            },
            "full_model_set": names == MODEL_NAMES,
            "files": sorted(p.name for p in stage.iterdir()),
        }
        if names == MODEL_NAMES:
            from .publication import write_publication

            from .validation import write_validation

            write_validation(
                stage,
                panel,
                coverage,
                market,
                months=scored.date.unique(),
                debug=meta["fixture"],
            )
            write_publication(stage, meta, summary)
            meta["files"] = sorted(p.name for p in stage.iterdir())
        _json(stage / "manifest.json", meta)
        _install_directory(stage, target)
    return target


def execute(args):
    names, custom, path = _experiment(args)
    data_dir, _ = run_dirs(args.root)
    snap = snapshot_path(data_dir, args.data == "debug", args.seed)
    if args.action == "grid":
        return {
            name: custom.get(name, model_grid(name, args.profile, args.data == "debug"))
            for name in names
        }
    if args.action == "status":
        return {
            "snapshot": str(snap),
            "prepared": (snap / "manifest.json").is_file(),
            "experiment": str(path),
            "completed_years": [
                x.parent.name for x in sorted(path.glob("years/*/complete.json"))
            ],
            "exhibits": [
                str(x.relative_to(path)) for x in sorted(path.rglob("exhibits/manifest.json"))
            ],
        }
    if args.action in ("prepare", "run"):
        from .data import prepare_data

        snap.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(snap.parent / (args.data + ".lock")), timeout=8):
            prepare_data(
                data_dir,
                debug=args.data == "debug",
                username=args.wrds_user,
                seed=args.seed,
                inputs=args.inputs,
            )
        if args.action == "prepare":
            return {"snapshot": str(snap), "metadata": _read(snap / "manifest.json")}
    if not (snap / "manifest.json").is_file():
        raise FileNotFoundError(f"{snap}: use prepare first")
    meta = _read(snap / "manifest.json")
    panel = pd.read_parquet(snap / "panel.parquet")
    yrs, complete_period = _years(args, panel)
    path.mkdir(parents=True, exist_ok=True)
    sig = _signature(meta, names, args, custom)
    with threadpool_limits(
        limits=int(
            os.environ.get(
                "GKX_THREADS",
                "1" if args.data == "debug" else os.getenv("SLURM_CPUS_PER_TASK", "4"),
            )
        )
    ):
        if args.action in ("train", "run", "replay"):
            _train(panel, yrs, path, sig, names, args, custom)
        if args.action in ("run", "report"):
            return {
                "exhibits": str(
                    _report(panel, yrs, path, sig, names, args, snap, complete_period)
                ),
                "years": yrs,
                "data": args.data,
            }
    return {"years": yrs, "models": names, "path": str(path)}
