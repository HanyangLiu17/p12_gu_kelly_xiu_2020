"""Check every saved forecast against its trusted local model and the frozen test panel."""

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from campaign import FILES, atomic, catalog, check_fit, read, size_time, write_csv


def setup(run):
    os.environ["GKX_RUN"] = str(run)
    sys.path[:0] = [str(run / "ops"), str(run / "code/src")]
    import common

    # Legacy pickles resolve their original modules first; repaired NN members add a new module name.
    import gkx

    extra = str(Path(__file__).resolve().parents[2] / "replications/jerry/src/gkx")
    if extra not in gkx.__path__:
        gkx.__path__.append(extra)
    common.verify_code()
    from campaign import sha

    for name, expected in read(run / "run.json").get("ops", {}).items():
        if sha(run / "ops" / name) != expected:
            raise ValueError(f"Frozen worker file differs: {name}")
    info = read(run / "ready.json")
    common.set_clock(pd.Period(info["train_end"], freq="M").end_time)
    return info


def replay(folder, panel, year, name, profile, historical=True):
    meta = check_fit(folder, year, name, profile, historical=historical)
    key = ["date", "permno"]
    pred = pd.read_csv(folder / "predictions.csv", parse_dates=["date"])
    if (
        len(pred) != meta["test_rows"]
        or not pred.model.eq(name).all()
        or not np.isfinite(pred.prediction).all()
    ):
        raise ValueError("Invalid forecast count, model or values")
    truth = (
        panel[["target_date", "permno", "excess_return"]]
        .rename(columns={"target_date": "date"})
        .copy()
    )
    if len(truth) != len(pred):
        raise ValueError("Forecast rows differ from frozen test panel")
    pred = truth.merge(pred, on=key, how="left", validate="one_to_one", sort=False)
    if pred.prediction.isna().any():
        raise ValueError("Missing forecast key in test panel")
    with (folder / "checkpoint.pkl").open("rb") as stream:
        design, fit, saved = pickle.load(stream)
    if saved != meta:
        raise ValueError("Checkpoint metadata differs from fit.json")
    if (
        meta["features"] != design.width
        or list(design.characteristics) != meta["characteristics"]
        or list(design.macros) != meta["macros"]
        or list(design.industries) != meta["sic2"]
    ):
        raise ValueError("Design differs from fit.json")
    # Match the producing block size. Check keys first, then predict in panel order.
    predictions = np.concatenate(
        [
            fit.predict(design.matrix(panel.iloc[i : i + 8192]))
            for i in range(0, len(panel), 8192)
        ]
    )
    np.testing.assert_allclose(
        predictions, pred.prediction.to_numpy(), rtol=2e-5, atol=2e-7
    )
    imp = pd.read_csv(folder / "importance.csv")
    expected = (
        set()
        if name in {"OLS", "OLS-3"}
        else {(kind, var) for kind, var, _ in design.groups()}
    )
    if (
        len(imp) != len(expected)
        or set(zip(imp.kind, imp.variable)) != expected
        or not np.isfinite(
            pd.to_numeric(imp.delta_r2, errors="raise").to_numpy(dtype="f8")
        ).all()
        or not imp.model.eq(name).all()
        or not imp.year.eq(year).all()
    ):
        raise ValueError("Importance groups or values do not match fitted design")
    y = pred.excess_return.to_numpy()
    observed = np.isfinite(y)
    y = y[observed].astype(float)
    p = pred.prediction.to_numpy()[observed]
    return dict(
        rows=len(pred),
        scored=len(y),
        sse=float((y - p) @ (y - p)),
        zero_sse=float(y @ y),
        replay_max_diff_bp=float(1e4 * np.max(np.abs(predictions - pred.prediction))),
    )


def audit(run, repair, dest, fresh=False):
    info = setup(run)
    cfg = read(run / "run.json")
    rows = catalog(run, repair)
    old = dest / "quality.json"
    prior = read(old) if old.exists() else {}
    if prior and prior.get("signature") != info["signature"]:
        raise ValueError("Existing audit belongs to a different campaign")
    items = prior.get("items", {}).copy()
    results = []
    from campaign import sha
    from engine import read_slice

    snapshot = Path(info["snapshot"])
    manifest = read(snapshot / "manifest.json")
    for name, digest in manifest["sha256"].items():
        if sha(snapshot / name) != digest:
            raise ValueError(f"Frozen snapshot checksum changed: {name}")
    for year in sorted({r["year"] for r in rows}):
        panel = None
        for row in (r for r in rows if r["year"] == year and r["path"]):
            folder = Path(row["path"])
            item = dict(path=str(folder), identity=size_time(folder), ok=False)
            previous = items.get(f"{year}/{row['model']}", {})
            if (
                not fresh
                and previous.get("ok")
                and all(previous.get(k) == item[k] for k in ("path", "identity"))
            ):
                item = previous
            else:
                try:
                    if panel is None:
                        panel = read_slice(snapshot / "panel.parquet", year, one=True)
                    item.update(
                        replay(folder, panel, year, row["model"], cfg["profile"]),
                        ok=True,
                    )
                except (
                    ValueError,
                    OSError,
                    TypeError,
                    KeyError,
                    EOFError,
                    AssertionError,
                    pickle.UnpicklingError,
                    AttributeError,
                ) as e:
                    item["issue"] = str(e)[:350]
            items[f"{year}/{row['model']}"] = item
            results.append(
                {
                    **row,
                    "replay_ok": item["ok"],
                    "replay_issue": item.get("issue", ""),
                    "scored": item.get("scored"),
                    "sse": item.get("sse"),
                    "zero_sse": item.get("zero_sse"),
                    "max_diff_bp": item.get("replay_max_diff_bp"),
                }
            )
        atomic(dest / "quality.json", dict(signature=info["signature"], items=items))
        print(f"Audited through {year}: {len(items)} available model-years", flush=True)
    if results:
        write_csv(dest / "quality.csv", results)
    return sum(not row["replay_ok"] for row in results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repair", type=Path)
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Replay every available checkpoint, including cached passes",
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(a.output / "audit.lock")):
        if audit(a.run.resolve(), a.repair, a.output, fresh=a.fresh):
            raise SystemExit("See quality.csv for failing model-years")
