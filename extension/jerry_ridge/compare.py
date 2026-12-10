"""Compare ridge with and without macro interactions on Jerry's annual holdout."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/team"))
from campaign import atomic, catalog, read, sha
from verify_fit import replay, setup

PENALTIES = (0.001, 0.01, 0.1, 1.0)


class DesignRows:
    """Expose the frozen feature matrix one block at a time to Jerry's moments routine."""

    def __init__(self, design, frame):
        self.design, self.frame = design, frame
        self.shape = len(frame), design.width

    def __getitem__(self, rows):
        return self.design.matrix(self.frame.iloc[rows])


def predictions(design, frame, columns, coefficients, intercepts):
    blocks = []
    for i in range(0, len(frame), 8192):
        x = design.matrix(frame.iloc[i : i + 8192])[:, columns].astype("f8", copy=False)
        blocks.append(x @ coefficients + intercepts)
    return np.concatenate(blocks)


def ridge_path(gram, xy, xbar, ybar, n, penalties=PENALTIES):
    """Minimize half the mean squared error plus lambda times half the slope norm squared."""
    g, cov = gram / n, xy / n
    values, vectors = eigh(g)
    beta = vectors @ (
        (vectors.T @ cov)[:, None] / (np.maximum(values, 0)[:, None] + penalties)
    )
    residual = g @ beta + np.asarray(penalties) * beta - cov[:, None]
    if not np.isfinite(beta).all() or np.max(np.abs(residual)) > 1e-8 * (
        1 + np.max(np.abs(cov))
    ):
        raise ValueError("Ridge solution failed the normal equations")
    return beta, ybar - xbar @ beta


def run(args):
    fixture = args.fixture_root is not None
    if fixture:
        sys.path.insert(0, str(ROOT / "replications/jerry/src"))
        from gkx.data import snapshot_path

        snapshot = snapshot_path(args.fixture_root.resolve() / "_data", True, 32800)
        year = args.year if args.year is not None else 2003
        src = args.fixture_root.resolve() / "_output/debug/midway/years" / str(year)
        references = {name: src / name for name in ("OLS-3", "ENet")}
        profile = "midway"
    else:
        if args.year is None:
            raise ValueError("Select a return year for the historical comparison")
        run_dir = args.run.resolve()
        info = setup(run_dir)
        year = args.year
        if not info["first_year"] <= year <= info["last_year"]:
            raise ValueError("Return year falls outside the frozen campaign")
        if info["report_end"] < f"{year}-12":
            raise ValueError("This extension requires a complete calendar year")
        snapshot = Path(info["snapshot"])
        profile = read(run_dir / "run.json")["profile"]
        references = {
            r["model"]: Path(r["path"])
            for r in catalog(run_dir, args.repair)
            if r["year"] == year
            and r["model"] in ("OLS-3", "ENet")
            and r["decision"] == "accept"
        }

    from gkx import models, training
    from gkx.features import CHARS, MACROS
    from settings import START_DATE

    manifest = read(snapshot / "manifest.json")
    if bool(manifest["config"]["debug"]) != fixture:
        raise ValueError("Frozen panel sample differs from the requested study")
    panel_path = snapshot / "panel.parquet"
    panel_hash = sha(panel_path)
    if manifest["sha256"]["panel.parquet"] != panel_hash:
        raise ValueError("Panel checksum differs from the frozen manifest")
    protocol = dict(
        year=year,
        fixture=fixture,
        panel_sha256=panel_hash,
        validation_years=1 if fixture else 12,
        penalties=list(PENALTIES),
        source_files={
            p.name: sha(p)
            for p in (Path(__file__), Path(training.__file__), Path(models.__file__))
        },
        baseline={
            name: {
                f: sha(p / f) for f in ("fit.json", "predictions.csv", "checkpoint.pkl")
            }
            for name, p in references.items()
            if (p / "fit.json").is_file()
        },
    )
    identity = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()[:16]
    base = args.output.resolve()
    if (
        base == snapshot
        or base.is_relative_to(snapshot)
        or (not fixture and base.is_relative_to(run_dir))
    ):
        raise ValueError("Use a separate extension output directory")
    dest = base / str(year) / identity
    dest.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest) + ".lock"):
        if dest.exists():
            prior = read(dest / "manifest.json")
            if prior["protocol"] != protocol or any(
                sha(dest / n) != h for n, h in prior["sha256"].items()
            ):
                raise ValueError(f"Changed extension output at {dest}")
            print(dest)
            return
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            panel = pd.read_parquet(
                panel_path, filters=[("target_date", "<", pd.Timestamp(year + 1, 1, 1))]
            )
            start = int(panel.target_date.dt.year.min()) if fixture else START_DATE.year
            tr, va, te = training.split(
                panel, year, protocol["validation_years"], start
            )
            design = training.Design(
                tuple(CHARS),
                tuple(MACROS),
                tuple(
                    sorted(
                        pd.to_numeric(tr.sic2).dropna().astype(int).unique().tolist()
                    )
                ),
            )
            y = tr.excess_return.to_numpy("f4").astype("f8")
            g, xy, xbar, ybar = models.moments(DesignRows(design, tr), y)
            chars = len(design.characteristics)
            industries = np.arange(chars * (1 + len(design.macros)), design.width)
            variants = {
                "Ridge-main": np.r_[np.arange(chars), industries],
                "Ridge-interactions": np.arange(design.width),
            }
            forecast = (
                te[["target_date", "permno", "excess_return"]]
                .rename(columns={"target_date": "date"})
                .copy()
            )
            validation = []
            for name, cols in variants.items():
                beta, intercept = ridge_path(
                    g[np.ix_(cols, cols)], xy[cols], xbar[cols], ybar, len(tr)
                )
                vhat = predictions(design, va, cols, beta, intercept)
                error = np.mean(
                    (vhat - va.excess_return.to_numpy("f4")[:, None]) ** 2, axis=0
                )
                if not np.isfinite(error).all():
                    raise ValueError("Nonfinite validation losses")
                winner = int(np.argmin(error))
                validation.extend(
                    dict(
                        model=name,
                        penalty=lam,
                        validation_mse=float(mse),
                        selected=i == winner,
                    )
                    for i, (lam, mse) in enumerate(zip(PENALTIES, error))
                )
                saved = stage / (name + ".npz")
                np.savez_compressed(
                    saved,
                    coefficients=beta[:, winner],
                    intercept=intercept[winner],
                    columns=cols,
                )
                forecast[name] = predictions(
                    design, te, cols, beta[:, winner], intercept[winner]
                )
                with np.load(saved, allow_pickle=False) as weights:
                    again = predictions(
                        design,
                        te,
                        weights["columns"],
                        weights["coefficients"],
                        weights["intercept"],
                    )
                    np.testing.assert_array_equal(again, forecast[name])
            included, missing = list(variants), {}
            for name in ("OLS-3", "ENet"):
                if name not in protocol["baseline"]:
                    missing[name] = "No accepted baseline checkpoint available"
                    continue
                folder = references[name]
                if (
                    name == "ENet"
                    and read(folder / "fit.json").get("optimizer", {}).get("converged")
                    is not True
                ):
                    missing[name] = "Selected baseline fit did not converge"
                    continue
                replay(folder, te, year, name, profile, historical=not fixture)
                pred = pd.read_csv(folder / "predictions.csv", parse_dates=["date"])[
                    ["date", "permno", "prediction"]
                ]
                before = len(forecast)
                forecast = forecast.merge(
                    pred.rename(columns={"prediction": name}),
                    on=["date", "permno"],
                    how="left",
                    validate="one_to_one",
                )
                if len(forecast) != before or forecast[name].isna().any():
                    raise ValueError("Baseline test keys differ")
                included.append(name)
            if not np.isfinite(forecast[included].to_numpy()).all():
                raise ValueError("Incomplete test forecasts")
            scored = forecast[np.isfinite(forecast.excess_return)]
            truth = scored.excess_return.to_numpy("f8")
            denominator = float(truth @ truth)
            if denominator <= 0:
                raise ValueError("Zero benchmark loss")
            rows = []
            for name in included:
                e = truth - scored[name].to_numpy("f8")
                sse = float(e @ e)
                rows.append(
                    dict(
                        year=year,
                        model=name,
                        stock_months=len(truth),
                        sse=sse,
                        zero_sse=denominator,
                        r2_pct=100 * (1 - sse / denominator),
                        fixture=fixture,
                    )
                )
            pd.DataFrame(rows).to_csv(stage / "scores.csv", index=False)
            pd.DataFrame(validation).to_csv(stage / "validation.csv", index=False)
            forecast.drop(columns="excess_return").to_parquet(
                stage / "predictions.parquet", index=False
            )
            atomic(
                stage / "manifest.json",
                dict(
                    protocol=protocol,
                    design=dict(
                        characteristics=design.characteristics,
                        macros=design.macros,
                        industries=design.industries,
                    ),
                    windows={
                        label: [
                            str(f.target_date.min().date()),
                            str(f.target_date.max().date()),
                            len(f),
                        ]
                        for label, f in (
                            ("train", tr),
                            ("validation", va),
                            ("test", te),
                        )
                    },
                    omitted_baselines=missing,
                    sha256={p.name: sha(p) for p in stage.iterdir()},
                ),
            )
            stage.rename(dest)
            print(dest)
            print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture-root", type=Path)
    source.add_argument("--run", type=Path)
    p.add_argument("--repair", type=Path)
    p.add_argument("--year", type=int)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
