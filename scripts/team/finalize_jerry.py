"""Render the original and update from deeply verified baseline and repair checkpoints."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from campaign import FILES, atomic, catalog, read, sha, write_csv
from filelock import FileLock
from verify_fit import setup, size_time


def finalize(run, repairs, output):
    info = setup(run)
    cfg = read(run / "run.json")
    rows = catalog(run, repairs)
    if not (repairs / "quality.json").is_file():
        raise ValueError(
            "Run inspect.sbatch for a full checkpoint replay before final assembly"
        )
    quality = read(repairs / "quality.json")
    end = pd.Period(info["report_end"], freq="M")
    through = end.to_timestamp("M")
    if (
        quality["signature"] != info["signature"]
        or info["first_year"] != 1987
        or end < pd.Period("2017-01", freq="M")
    ):
        raise ValueError(
            "Expected an original and update historical campaign with a matching audit"
        )
    from engine import args, read_slice
    from gkx.pipeline.report import build_report

    snap = Path(info["snapshot"])
    snapshot = read(snap / "manifest.json")
    if snapshot["config"]["debug"]:
        raise ValueError("Final historical assembly requires a historical snapshot")
    selected = []
    issues = []
    for r in rows:
        if r["year"] > end.year:
            continue
        key = f"{r['year']}/{r['model']}"
        item = quality["items"].get(key, {})
        if (
            r["decision"] != "accept"
            or not item.get("ok")
            or item.get("path") != r["path"]
            or item.get("identity") != size_time(Path(r["path"]))
        ):
            issues.append(key)
            continue
        if r["source"] == "repair":
            p = Path(r["path"])
            rec = read(p / "recovery.json")
            if any(sha(p / n) != rec["sha256"][n] for n in FILES):
                raise ValueError(f"Repair checksum changed for {key}")
        selected.append(r)
    if issues:
        raise ValueError(
            f"{len(issues)} model-years need training or checkpoint replay: "
            + ", ".join(issues[:30])
        )
    if len(selected) != len(info["models"]) * (end.year - info["first_year"] + 1):
        raise ValueError("Incomplete expected model-year grid")
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(
        json.dumps(
            [
                [
                    r["year"],
                    r["model"],
                    r["source"],
                    quality["items"][f"{r['year']}/{r['model']}"]["identity"],
                ]
                for r in selected
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    with (
        FileLock(str(output) + ".lock"),
        tempfile.TemporaryDirectory(dir=output.parent) as tmp,
    ):
        if output.exists():
            m = read(output / "manifest.json")
            if (
                m.get("signature") == identity
                and m.get("report_end") == str(end)
                and all(
                    (output / t / f"table_{n:02}.csv").is_file()
                    for t in ("original", "update")
                    for n in [1, 3, 4, 5, 7, 8]
                )
            ):
                return
            raise FileExistsError(
                f"Choose a new final output path for this result set: {output}"
            )
        stage = Path(tmp) / "result"
        stage.mkdir()
        view = Path(tmp) / "view"
        view.mkdir()
        years = view / "years"
        years.mkdir()
        from gkx.models import MODEL_NAMES

        names = tuple(MODEL_NAMES)
        if set(names) != set(info["models"]):
            raise ValueError("Unexpected model universe")
        for r in selected:
            yr = years / str(r["year"])
            yr.mkdir(exist_ok=True)
            src = Path(r["path"])
            dest = yr / r["model"]
            dest.mkdir()
            for n in FILES:
                if n == "predictions.csv" and r["year"] == end.year and end.month != 12:
                    f = pd.read_csv(src / n, parse_dates=["date"])
                    f[f.date <= through].to_csv(dest / n, index=False)
                else:
                    (dest / n).symlink_to(src / n)
        for yr in years.iterdir():
            atomic(
                yr / "complete.json",
                dict(year=int(yr.name), models=names, signature=identity),
            )
        panel = read_slice(snap / "panel.parquet", end.year)
        panel = panel[panel.target_date <= through]
        for period, y0, y1 in [("original", 1987, 2016), ("update", 2017, end.year)]:
            ylist = list(range(y0, y1 + 1))
            last = pd.Timestamp(y1, 12, 31) if period == "original" else through
            sample = panel[panel.target_date <= last]
            part = Path(tmp) / ("snapshot-" + period)
            part.mkdir()
            shutil.copyfile(snap / "manifest.json", part / "manifest.json")
            for n in ("monthly", "coverage"):
                f = pd.read_parquet(snap / (n + ".parquet"))
                sel = f.date.le(last) if n == "monthly" else f.date.lt(last)
                f = f.loc[sel].copy()
                if n == "coverage":
                    counts = sample.groupby(
                        sample.date.dt.year // 10 * 10
                    ).permno.nunique()
                    f["n_securities_decade"] = (f.date.dt.year // 10 * 10).map(counts)
                f.to_parquet(part / (n + ".parquet"), index=False)
            dest = build_report(
                sample, ylist, view, identity, names, args(), part, False
            )
            score = sample[sample.target_date.dt.year.isin(ylist)][
                ["target_date", "permno", "market_cap", "excess_return"]
            ].sort_values(["target_date", "market_cap", "permno"])
            ranking = score.groupby("target_date", sort=False)
            tags = {
                "all": np.ones(len(score), dtype=bool),
                "top_1000": ranking.cumcount(ascending=False) < 1000,
                "bottom_1000": ranking.cumcount() < 1000,
            }
            cover = []
            for u, mask in tags.items():
                observed = score[mask & np.isfinite(score.excess_return)]
                cover.extend(
                    dict(
                        universe=u,
                        model=m,
                        jerry_months=observed.target_date.nunique(),
                        jerry_stock_months=len(observed),
                    )
                    for m in names
                )
            write_csv(dest / "table1_coverage.csv", cover)
            shutil.move(str(dest), stage / period)
        write_csv(stage / "model_year_status.csv", selected)
        atomic(
            stage / "manifest.json",
            dict(
                fixture=False,
                signature=identity,
                source_signature=info["signature"],
                profile=cfg["profile"],
                report_end=str(end),
                model_years=len(selected),
                repair_count=sum(r["source"] == "repair" for r in selected),
                panel_sha256=snapshot["sha256"]["panel.parquet"],
            ),
        )
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("repairs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    finalize(a.run.resolve(), a.repairs.resolve(), a.output.resolve())
