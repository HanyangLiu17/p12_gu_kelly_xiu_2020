"""Read-only legacy inventory, immutable data snapshots, year/model workers and reports."""

import collections
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from common import USER
from filelock import FileLock
from common import (
    BASE,
    NAMES,
    RUN,
    config,
    digest,
    events,
    read,
    roots,
    save,
    set_clock,
    verify_code,
)


def marked(folder):
    m = read(folder / "complete.json")
    names = m["models"]
    year = int(folder.name)
    if (
        m["year"] != year
        or not names
        or len(set(names)) != len(names)
        or not set(names) <= set(NAMES)
        or len(m["signature"]) != 64
    ):
        raise ValueError("invalid marker")
    for n in names:
        sub = folder / n
        if any(
            not (sub / k).is_file() or (sub / k).stat().st_size == 0
            for k in ("fit.json", "checkpoint.pkl", "predictions.csv", "importance.csv")
        ):
            raise ValueError(f"{n}: missing/empty artifact")
        f = read(sub / "fit.json")
        if (f["year"], f["model"]) != (year, n):
            raise ValueError(f"{n}: wrong identity")
    return names


def audit():
    import subprocess

    if shutil.which("squeue"):
        p = subprocess.run(
            [
                "squeue",
                "-u",
                USER,
                "-o",
                "%.25i %.16j %.10T %.16P %.12M %R %Z",
            ],
            check=False,
        )
        if p.returncode:
            print("squeue unavailable; filesystem inventory follows")
    found = False
    for r in roots():
        for prof in sorted((r / "_output/real").glob("*")):
            if not prof.is_dir():
                continue
            models = collections.defaultdict(set)
            aggregate = set()
            for marker in sorted(
                [
                    *prof.glob("years/*/complete.json"),
                    *prof.glob("spec-*/years/*/complete.json"),
                ]
            ):
                try:
                    names = marked(marker.parent)
                    y = int(marker.parent.name)
                    models[y].update(names)
                    if marker.parent.parent.parent == prof and set(names) == set(NAMES):
                        aggregate.add(y)
                except (ValueError, OSError, KeyError, TypeError) as ex:
                    print(f"INVALID {marker}: {ex}")
            print(f"\n{prof}")
            if not models:
                print("  0 published year/model results")
            for y, names in sorted(models.items()):
                found = True
                print(
                    f"  {y}: {len(names)}/{len(NAMES)}  {', '.join(n for n in NAMES if n in names)}  aggregate={'yes' if y in aggregate else 'no'}"
                )
    if not found:
        print("No structurally valid published model found.")


def result(year, model):
    if model not in NAMES:
        raise ValueError(f"Choose one of {NAMES}")
    import csv

    found = False
    for root in roots():
        for prof in sorted((root / "_output/real").glob("*")):
            for folder in [
                prof / "years" / str(year),
                *sorted(prof.glob(f"spec-*/years/{year}")),
            ]:
                if not (folder / "complete.json").is_file():
                    continue
                try:
                    names = marked(folder)
                except (OSError, KeyError, ValueError):
                    continue
                if model not in names:
                    continue
                found = True
                sub = folder / model
                f = read(sub / "fit.json")
                print(f"\n{sub}")
                print(
                    "train:",
                    f.get("train_months"),
                    "validation:",
                    f.get("validation_months"),
                    "test:",
                    f.get("test_months"),
                    "parameters:",
                    f.get("selected"),
                )
                with (sub / "predictions.csv").open() as pf:
                    import itertools

                    for row in itertools.islice(csv.reader(pf), 4):
                        print(",".join(row))
                break
    if not found:
        print(f"No valid published {year}/{model} found in the project.")


def args(**kw):
    x = dict(
        action="train",
        root=RUN,
        data="real",
        seed=32800,
        profile=config()["profile"],
        models=None,
        grid=None,
        device="cpu",
        year=None,
        years=None,
        period="all",
        cost_bps="0,5,10,25,50",
    )
    return SimpleNamespace(**(x | kw))


def context():
    import pandas as pd

    cutoff = read(RUN / "coverage.json")
    set_clock(pd.Period(cutoff["train_end"], freq="M").end_time)
    from gkx.data import snapshot_path
    from gkx.pipeline import _experiment_path, _model_sources, _signature

    a = args()
    snap = snapshot_path(RUN / "_data", False, a.seed)
    meta = read(snap / "manifest.json")
    return (
        snap,
        _experiment_path(a, NAMES, {}),
        _signature(meta, NAMES, a, {}),
        _model_sources(meta, NAMES, a, {}),
    )


def read_slice(path, year, one=False, columns=None):
    import pandas as pd

    filt = [("target_date", "<", pd.Timestamp(year + 1, 1, 1))]
    if one:
        filt.append(("target_date", ">=", pd.Timestamp(year, 1, 1)))
    return pd.read_parquet(path, columns=columns, filters=filt)


def dated_years(root):
    import re

    return sorted(
        {
            int(f.parent.name)
            for pattern in ("years/*/complete.json", "spec-*/years/*/complete.json")
            for f in root.glob(pattern)
            if re.fullmatch(r"\d{4}", f.parent.name)
        }
    )


def import_compatible():
    """Reuse only when old science signatures match and every input row through test end is identical in training order."""
    import pandas as pd
    from gkx.pipeline import _model_sources, _signature
    from gkx.pipeline.annual import completed_year
    from gkx.pipeline.artifacts import _install_directory

    snap, dest, all_sig, new = context()
    decisions = []
    for root in roots():
        if root == RUN:
            continue
        old = root / "_output/real" / config()["profile"]
        yrs = dated_years(old)
        yrs = [
            y
            for y in yrs
            if 1987 <= y <= int(read(RUN / "coverage.json")["train_end"][:4])
        ]
        if not yrs:
            continue
        manifests = list((root / "_data/real").glob("*/manifest.json"))
        # Earlier work directories sometimes share the course-root snapshot.
        manifests += list((BASE / "_data/real").glob("*/manifest.json"))
        for mf in dict.fromkeys(p.resolve() for p in manifests):
            meta = read(mf)
            sources = _model_sources(meta, NAMES, args(root=root), {})
            oldsig = _signature(meta, NAMES, args(root=root), {})
            valid = {}
            for y in yrs:
                folder = old / "years" / str(y)
                if completed_year(folder, NAMES, oldsig):
                    valid[y] = {n: folder for n in NAMES}
                else:
                    valid[y] = {
                        n: path / "years" / str(y)
                        for n, (path, sig) in sources.items()
                        if completed_year(path / "years" / str(y), (n,), sig)
                    }
            matched = [y for y in yrs if valid[y]]
            if not matched:
                continue
            oldpanel = mf.parent / "panel.parquet"
            if digest(oldpanel) != meta["sha256"]["panel.parquet"]:
                decisions.append(
                    {"source": str(oldpanel), "action": "skip corrupt legacy panel"}
                )
                continue
            old_first = int(meta["config"]["start"][:4])
            if old_first != 1957:
                continue
            for yr in range(old_first, max(matched) + 1):
                previous = read_slice(oldpanel, yr, one=True).reset_index(drop=True)
                current = read_slice(snap / "panel.parquet", yr, one=True).reset_index(
                    drop=True
                )
                if not previous.equals(current):
                    decisions.append(
                        {
                            "source": str(mf),
                            "first_different_year": yr,
                            "action": "refit this year and later",
                        }
                    )
                    events(
                        f"Vintage differs in {yr}; keeping older outputs separate: {root.name}"
                    )
                    break
                if yr not in matched:
                    continue
                for n, folder in valid[yr].items():
                    spec, sig = new[n]
                    final = spec / "years" / str(yr)
                    final.parent.mkdir(parents=True, exist_ok=True)
                    with FileLock(str(final.parent / f"{yr}.lock"), timeout=12):
                        if completed_year(final, (n,), sig):
                            continue
                        with FileLock(str(folder.parent / f"{yr}.lock"), timeout=12):
                            old_names = NAMES if folder.parent.parent == old else (n,)
                            expected = oldsig if old_names == NAMES else sources[n][1]
                            if not completed_year(folder, old_names, expected):
                                continue
                            pred = pd.read_csv(
                                folder / n / "predictions.csv",
                                usecols=["date", "permno", "prediction", "model"],
                                parse_dates=["date"],
                            )
                            import numpy as np

                            keys = (
                                current[["target_date", "permno"]]
                                .rename(columns={"target_date": "date"})
                                .sort_values(["date", "permno"])
                                .reset_index(drop=True)
                            )
                            if (
                                not pred.model.eq(n).all()
                                or not np.isfinite(pred.prediction).all()
                                or not pd.MultiIndex.from_frame(keys).equals(
                                    pd.MultiIndex.from_frame(
                                        pred[["date", "permno"]].sort_values(
                                            ["date", "permno"]
                                        )
                                    )
                                )
                            ):
                                decisions.append(
                                    {
                                        "source": str(folder / n),
                                        "action": "skip invalid legacy forecasts",
                                    }
                                )
                                continue
                            with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
                                stage = Path(tmp) / str(yr)
                                stage.mkdir()
                                # Independent copies keep later legacy edits out of the new run.
                                shutil.copytree(folder / n, stage / n)
                                save(
                                    stage / "complete.json",
                                    {
                                        "year": yr,
                                        "models": [n],
                                        "signature": sig,
                                        "verified_source": str(folder),
                                        "old_signature": expected,
                                        "old_panel_sha256": meta["sha256"][
                                            "panel.parquet"
                                        ],
                                    },
                                )
                                _install_directory(stage, final)
                            decisions.append(
                                {
                                    "year": yr,
                                    "model": n,
                                    "source": str(folder),
                                    "action": "identical ordered history and verified signature",
                                }
                            )
    save(RUN / "reuse.json", decisions)


def prepare():
    import pandas as pd
    import sources
    from gkx import data
    from prepare_resume import install

    cfg = sources.pack()
    set_clock(pd.Period(cfg["train_end"], freq="M").end_time)
    cache = install(data, cfg)
    snap = data.prepare_data(
        RUN / "_data", False, config()["wrds_user"], 32800, inputs=sources.INPUT
    )
    try:
        import_compatible()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Optional historical reuse must never block valid fits on a fresh snapshot.
        save(
            RUN / "reuse-interrupted.json",
            {
                "issue": str(exc),
                "action": "Refit unpublished pairs on the fresh snapshot",
            },
        )
        events(
            f"Legacy comparison interrupted; scheduling remaining pairs from fresh data: {exc}"
        )
    shutil.rmtree(cache, ignore_errors=True)
    _, path, sig, src = context()
    keys = {n: {"path": str(p), "signature": s} for n, (p, s) in src.items()}
    models = tuple(__import__("gkx.models", fromlist=["MODEL_NAMES"]).MODEL_NAMES)
    if models != NAMES:
        raise ValueError(f"Unknown model list: {models}")
    save(
        RUN / "ready.json",
        {
            "snapshot": str(snap),
            "experiment": str(path),
            "signature": sig,
            "models": keys,
            "first_year": 1987,
            "last_year": int(cfg["train_end"][:4]),
            "train_end": cfg["train_end"],
            "report_end": cfg["report_end"],
        },
    )


def fit(y, n):
    from gkx.pipeline.annual import completed_year, run_annual_jobs
    from gkx.pipeline import _years
    from resume_fit import enable

    snap, _, _, src = context()
    path, sig = src[n]
    work = RUN / "work" / f"{y}-{n}-{sig}"
    if completed_year(path / "years" / str(y), (n,), sig):
        return
    enable(work)
    panel = read_slice(snap / "panel.parquet", y)
    a = args(year=y, models=n)
    _years(a, panel)
    run_annual_jobs(panel, [y], path, sig, (n,), a, {})
    if not completed_year(path / "years" / str(y), (n,), sig):
        raise ValueError(f"Missing fit {y} {n}")
    shutil.rmtree(work, ignore_errors=True)


def reports():
    import numpy as np
    import pandas as pd
    from gkx.pipeline.model_tasks import assemble_years
    from gkx.pipeline import report as module

    snap, path, sig, src = context()
    info = read(RUN / "ready.json")
    yrs = list(range(info["first_year"], info["last_year"] + 1))
    assemble_years(yrs, path, sig, src)
    # Full scores include the partially observed latest year, even without all benchmarks.
    chunks = []
    for y in yrs:
        truth = read_slice(
            snap / "panel.parquet",
            y,
            one=True,
            columns=["target_date", "permno", "excess_return"],
        ).rename(columns={"target_date": "date"})
        for n in NAMES:
            f = pd.read_csv(
                path / "years" / str(y) / n / "predictions.csv", parse_dates=["date"]
            )
            if len(f) != len(truth) or not f.model.eq(n).all():
                raise ValueError(f"Wrong forecast count or identity {y}/{n}")
            f = f.merge(
                truth,
                on=["date", "permno"],
                validate="one_to_one",
                how="left",
                indicator=True,
            )
            if not f["_merge"].eq("both").all() or not np.isfinite(f.prediction).all():
                raise ValueError(f"Wrong forecast keys or values {y}/{n}")
            f = f.loc[np.isfinite(f.excess_return)].copy()
            f["sse"] = (f.prediction - f.excess_return) ** 2
            f["zero_sse"] = f.excess_return**2
            tab = (
                f.groupby("date")
                .agg(
                    n=("sse", "size"), sse=("sse", "sum"), zero_sse=("zero_sse", "sum")
                )
                .reset_index()
            )
            tab["model"] = n
            chunks.append(tab)
    scores = pd.concat(chunks, ignore_index=True)
    expected = pd.period_range(f"{yrs[0]}-01", info["train_end"], freq="M")
    for n in NAMES:
        if (
            not pd.PeriodIndex(scores.loc[scores.model.eq(n), "date"], freq="M")
            .sort_values()
            .equals(expected)
        ):
            raise ValueError(f"Missing score months for {n}")
    scores["r2_oos_percent"] = 100 * (
        1 - scores.sse / scores.zero_sse.where(scores.zero_sse > 0)
    )
    from wrds_format import staged

    with staged(RUN / "scores-monthly.csv") as tmp:
        scores.to_csv(tmp, index=False)
    pooled = scores.groupby("model")[["n", "sse", "zero_sse"]].sum()
    pooled["r2_oos_percent"] = 100 * (
        1 - pooled.sse / pooled.zero_sse.where(pooled.zero_sse > 0)
    )
    with staged(RUN / "scores-all.csv") as tmp:
        pooled.to_csv(tmp)
    through = pd.Period(info["report_end"], freq="M").to_timestamp("M")
    panel = read_slice(snap / "panel.parquet", through.year)
    panel = panel.loc[panel.target_date.le(through)]
    # Give the unmodified renderer an exact dated view; publish only its self-contained exhibits.
    from gkx.pipeline.artifacts import _install_directory

    market = pd.read_parquet(snap / "monthly.parquet")
    cov = pd.read_parquet(snap / "coverage.parquet")
    cov = cov.loc[cov.date.lt(through)].copy()
    counts = panel.groupby(panel.date.dt.year // 10 * 10).permno.nunique()
    cov["n_securities_decade"] = (cov.date.dt.year // 10 * 10).map(counts)
    report_root = path / ("report-through-" + info["report_end"])
    report_root.mkdir(parents=True, exist_ok=True)
    report_years = [y for y in yrs if y <= through.year]
    with (
        FileLock(str(report_root / "publish.lock"), timeout=15),
        tempfile.TemporaryDirectory(dir=report_root) as td,
    ):
        view = Path(td) / "evaluation"
        view_data = Path(td) / "inputs"
        view_data.mkdir()
        (view / "years").mkdir(parents=True)
        market.loc[market.date.le(through)].to_parquet(
            view_data / "monthly.parquet", index=False
        )
        cov.to_parquet(view_data / "coverage.parquet", index=False)
        shutil.copyfile(snap / "manifest.json", view_data / "manifest.json")
        for y in report_years:
            original = path / "years" / str(y)
            dest = view / "years" / str(y)
            if (
                y != through.year
                or through.month == 12
                or info["train_end"] == info["report_end"]
            ):
                dest.symlink_to(original, target_is_directory=True)
                continue
            dest.mkdir()
            (dest / "complete.json").symlink_to(original / "complete.json")
            for name in NAMES:
                partial = dest / name
                partial.mkdir()
                preds = pd.read_csv(
                    original / name / "predictions.csv", parse_dates=["date"]
                )
                preds.loc[preds.date.le(through)].to_csv(
                    partial / "predictions.csv", index=False
                )
                for filename in ("importance.csv", "fit.json", "checkpoint.pkl"):
                    (partial / filename).symlink_to(original / name / filename)
        staged = module.build_report(
            panel, report_years, view, sig, NAMES, args(), view_data, True
        )
        save(
            staged / "evaluation-window.json",
            {
                "train_through": info["train_end"],
                "report_through": info["report_end"],
                "parent_snapshot": str(snap),
                "evaluation_sha256": {
                    n: digest(view_data / n)
                    for n in ("monthly.parquet", "coverage.parquet")
                },
            },
        )
        meta = read(staged / "manifest.json")
        meta["files"] = sorted(set(meta["files"]) | {"evaluation-window.json"})
        save(staged / "manifest.json", meta)
        folder = report_root / "exhibits"
        _install_directory(staged, folder)
    manifest = read(folder / "manifest.json")
    if (
        pd.Period(manifest["last_target"], freq="M") != pd.Period(through, freq="M")
        or manifest["signature"] != sig
    ):
        raise ValueError("Report publication month/signature mismatch")
    save(
        RUN / "finished.json",
        {
            "snapshot": str(snap),
            "train_end": info["train_end"],
            "report_end": info["report_end"],
            "exhibits": str(folder),
            "model_years": len(yrs) * len(NAMES),
            "scores": str(RUN / "scores-all.csv"),
        },
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if sys.argv[1] == "audit":
        return audit()
    if sys.argv[1] == "result":
        return result(int(sys.argv[2]), sys.argv[3])
    set_clock(config()["asof"])
    if sys.argv[1] == "fetch":
        from sources import download

        return download()
    verify_code()
    if sys.argv[1] == "prepare":
        return prepare()
    if sys.argv[1] == "report":
        return reports()
    if sys.argv[1] == "fit":
        return fit(int(sys.argv[2]), sys.argv[3])
    raise ValueError("Unknown action")


if __name__ == "__main__":
    main()
