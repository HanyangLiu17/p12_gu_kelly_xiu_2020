"""Join saved predictions to realized returns and render the selected evaluation period."""

import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from filelock import FileLock

from settings import COST_GRID_BPS, ORIGINAL_END_YEAR

from ..models import MODEL_NAMES
from .annual import model_directories
from .artifacts import _digest, _install_directory, _json, _read


def _write_forecast_scores(stage, preds, debug):
    """Save pooled and by-period R² from the same squared errors and zero benchmark."""
    scored = preds.dropna(subset=["prediction", "excess_return"]).copy()
    scored["error2"] = (scored.excess_return - scored.prediction) ** 2
    scored["baseline2"] = scored.excess_return**2
    summary = scored.groupby("model", sort=False).agg(
        n=("error2", "size"), sse=("error2", "sum"), zero_sse=("baseline2", "sum")
    )
    period = (
        "synthetic"
        if debug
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
    for result, filename in (
        (summary, "model_summary.csv"),
        (by_period, "forecast_periods.csv"),
    ):
        benchmark = result.zero_sse.where(result.zero_sse > 0)
        result["r2_oos_percent"] = 100 * (1 - result.sse / benchmark)
        result.to_csv(stage / filename)
    return scored, summary


def build_report(panel, yrs, path, sig, names, args, snap, complete_period):
    from ..figures import write_figures
    from ..portfolios import decile_returns
    from ..tables import write_tables

    from ..costs import parse_cost_grid, write_cost_exhibits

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
            for shard in model_directories(folder, names, require_checkpoint=False):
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
        scored, summary = _write_forecast_scores(stage, preds, args.data == "debug")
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
                                for shard in model_directories(before, names, require_checkpoint=False)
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
            from ..publication import write_publication

            from ..validation import write_validation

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
