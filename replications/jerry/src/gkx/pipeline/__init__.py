"""Route CLI actions and identify the exact experiment, snapshot and forecast years."""

import hashlib
import os
from pathlib import Path

import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits

from settings import FIRST_OOS_YEAR, ORIGINAL_END_YEAR, run_dirs, START_DATE

from ..data import snapshot_path
from ..models import check_candidates, model_grid, MODEL_NAMES
from .annual import run_annual_jobs
from .artifacts import _digest, _read
from .model_tasks import assemble_years, missing_tasks
from .report import build_report


def _experiment_path(args, names, custom):
    path = run_dirs(args.root)[1] / args.data / args.profile
    if names != MODEL_NAMES or custom or args.seed != 32800:
        path /= "spec-" + _digest([names, custom, args.seed])[:12]
    return path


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
    return names, custom, _experiment_path(args, names, custom)


def _requested_years(args):
    if args.year is not None:
        return [args.year]
    if args.years is not None:
        return sorted({int(y.strip()) for y in args.years.split(",")})
    return None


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
    selected = _requested_years(args) or allowed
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
    folder = Path(__file__).resolve().parents[1]
    sources = [
        "models.py",
        "training.py",
        "neural.py",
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


def _model_sources(meta, names, args, custom):
    sources = {}
    for name in names:
        grid = {name: custom[name]} if name in custom else {}
        sources[name] = (
            _experiment_path(args, (name,), grid),
            _signature(meta, (name,), args, grid),
        )
    return sources


def execute(args):
    names, custom, path = _experiment(args)
    data_dir, _ = run_dirs(args.root)
    snap = snapshot_path(data_dir, args.data == "debug", args.seed)
    if args.action == "plan":
        years = _requested_years(args)
        if args.data == "debug" and not (snap / "manifest.json").is_file():
            return [(year, name) for year in years for name in names]
        if not (snap / "manifest.json").is_file():
            raise FileNotFoundError(f"{snap}: use prepare first")
        meta = _read(snap / "manifest.json")
        sources = _model_sources(meta, names, args, custom)
        sig = _signature(meta, names, args, custom)
        return list(missing_tasks(years, path, sig, sources))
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
        from ..data import prepare_data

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
            run_annual_jobs(panel, yrs, path, sig, names, args, custom)
        if args.action in ("run", "report"):
            if getattr(args, "from_models", False):
                sources = _model_sources(meta, names, args, custom)
                to_assemble = yrs
                # A subperiod can use the previous December's portfolio for turnover.
                prior = yrs[0] - 1
                if names == MODEL_NAMES and not any(
                    missing_tasks([prior], path, sig, sources)
                ):
                    to_assemble = [prior, *yrs]
                assemble_years(to_assemble, path, sig, sources)
            return {
                "exhibits": str(
                    build_report(panel, yrs, path, sig, names, args, snap, complete_period)
                ),
                "years": yrs,
                "data": args.data,
            }
    return {"years": yrs, "models": names, "path": str(path)}
