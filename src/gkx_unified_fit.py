"""Fit or replay the two model implementations against exactly the same dated panel."""

import os
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from gkx_models import IMPORTANCE_COLUMNS, _design, _Neural, _predict, fit_predict
from gkx_panel import CHARACTERISTICS, MACRO_PREDICTORS
from gkx_training import FORECAST_FIELDS
from gkx_unified_data import (
    ROOT,
    SMALL,
    SMALL_MACRO,
    checked_forecast,
    digest,
    legacy_panel_matches,
    load,
    save,
)

JERRY = ROOT / "replications/jerry"
sys.path.append(str(JERRY / "src"))


class LocalPickles:
    """Atomically store a trusted local solver state or fitted estimator."""

    @staticmethod
    def store(path, obj):
        with NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(f.name, path)

    @staticmethod
    def load(path):
        with path.open("rb") as f:
            return pickle.load(f)


def fitted_ivonne(
    panel, year, model, meta, stage, features, macros, profile, device, jobs
):
    def save_weights(y, name, estimator, design):
        if isinstance(estimator, _Neural):
            estimator = replace(
                estimator,
                members=tuple(n.cpu() for n in estimator.members),
                device="cpu",
            )
        LocalPickles.store(
            stage / "weights.pkl",
            {"year": y, "model": name, "spec": design, "fit": estimator},
        )

    result = fit_predict(
        panel,
        characteristics=features,
        macros=macros,
        first_year=meta["first_test"],
        last_year=int(meta["committed_end_return"][:4]),
        first_validation_year=meta["first_validation"],
        forecast_years=(year,),
        model_names=(model,),
        profile=profile,
        importance=True,
        jobs=jobs,
        device=device,
        on_fitted=save_weights,
    )
    return result.predictions, result.importance, result.selection.iloc[0].to_dict()


def jerry_importance(raw):
    f = raw.rename(columns={"delta_r2": "importance"}).copy()
    f["kind"] = f.kind.replace({"stock": "characteristic"})
    f["variable"] = f.variable.replace({"ind": "sic2"})
    return f[IMPORTANCE_COLUMNS]


def fitted_jerry(
    panel, year, model, meta, stage, features, macros, profile, device, jobs, work
):
    from gkx import models, training

    os.environ["GKX_THREADS"] = str(jobs)
    fixture = not meta.get("historical", True)
    originals = (
        training.fit_best,
        training.model_artifacts,
        models.spline_basis,
        models.train_network,
    )
    try:
        if not fixture:
            sys.path[:0] = [
                str(JERRY / "acceleration"),
                str(JERRY / "scripts/midway_latest"),
            ]
            from resume_fit import enable

            enable(
                work / "baseline",
                log=lambda m: print(m, flush=True),
                cache=LocalPickles,
            )
        if not fixture and model in {"GLM", "ENet", "GBRT"}:
            sys.path.insert(0, str(ROOT / "scripts/team"))
            import subprocess

            from native import library
            from repair import install_search

            work.mkdir(parents=True, exist_ok=True)
            try:
                lib = (
                    library(work.parent.parent / "native") if model != "ENet" else None
                )
            except (OSError, subprocess.CalledProcessError):
                lib = None
            settings = {
                "max_iter": 100000,
                "cache_bytes": 256 * 2**20,
                "presort_bytes": 512 * 2**20,
                "tolerance": 1e-7,
                "cpp_trees": lib is not None,
                "try_gpu_enet": device == "cuda",
            }
            install_search(
                work, lib, settings, lambda m: print(m, flush=True), cache=LocalPickles
            )
        training.train_year(
            panel,
            year=year,
            characteristics=features,
            macros=macros,
            models=(model,),
            validation_years=meta["first_test"] - meta["first_validation"],
            start_year=int(meta["first_training_return"][:4]),
            profile=profile,
            debug=fixture,
            output=stage,
            device=device,
        )
    finally:
        (
            training.fit_best,
            training.model_artifacts,
            models.spline_basis,
            models.train_network,
        ) = originals
    src = stage / str(year) / model
    note = load(src / "fit.json")
    for file in ("checkpoint.pkl", "fit.json"):
        (src / file).rename(stage / file)
    f = pd.read_csv(src / "predictions.csv", parse_dates=["date"]).rename(
        columns={"date": "target_date"}
    )
    imp = jerry_importance(pd.read_csv(src / "importance.csv"))
    import shutil

    shutil.rmtree(stage / str(year))
    return f, imp, jerry_note(note)


def jerry_note(note):
    return {
        "year": note["year"],
        "model": note["model"],
        "first_validation_year": int(note["validation_months"][0][:4]),
        "validation_mse": min(s["validation_mse"] for s in note["validation_scores"]),
        "validation_rows": note["validation_rows"],
        "train_rows": note["train_rows"],
        "parameters": note["selected"],
        "profile": note["profile"],
        "converged": (
            (note.get("optimizer") or {}).get("converged") is True
            and all(
                (s.get("optimizer") or {}).get("converged") is not False
                for s in note["validation_scores"]
            )
            if note["model"] in {"ENet", "GLM"}
            else (note.get("optimizer") or {}).get("converged")
        ),
    }


def replay_weight(source, test, year, model, author, panel=None):
    """Load Ivonne's fitted design or Jerry's original checkpoint tuple."""
    if author == "ivonne":
        obj = LocalPickles.load(source / "weights.pkl")
        if (obj["year"], obj["model"]) != (year, model):
            raise ValueError("Ivonne weight has a different year/model")

        def infer(frame):
            return _predict(obj["fit"], _design(frame, *obj["spec"]))
    else:
        design, fit, meta = LocalPickles.load(source / "checkpoint.pkl")
        if (meta["year"], meta["model"]) != (year, model):
            raise ValueError("Jerry weight has a different year/model")

        def infer(frame):
            return fit.predict(design.matrix(frame))

    pred = np.concatenate(
        [infer(test.iloc[start : start + 8192]) for start in range(0, len(test), 8192)]
    )
    frame = test[["target_date", "permno"]].assign(prediction=pred)
    if (source / "selection.json").is_file():
        note = load(source / "selection.json")
    else:
        note = jerry_note(meta)
    if (source / "importance.parquet").is_file():
        imp = pd.read_parquet(source / "importance.parquet")
    elif (source / "importance.csv").is_file():
        imp = jerry_importance(pd.read_csv(source / "importance.csv"))
    elif model in ("OLS", "OLS-3"):
        imp = pd.DataFrame(columns=IMPORTANCE_COLUMNS)
    elif author == "jerry" and panel is not None:
        # A legacy models.zip contains fit metadata but may omit its original ablations.
        from tempfile import TemporaryDirectory

        from gkx.training import model_artifacts, split

        tr, _, te = split(
            panel, year, meta["validation_years"], meta["train_start_year"]
        )
        with TemporaryDirectory() as tmp:
            model_artifacts(
                Path(tmp),
                fit,
                design,
                design.matrix(tr),
                tr.excess_return.to_numpy(dtype="float32"),
                te,
                year,
                model,
            )
            imp = jerry_importance(pd.read_csv(Path(tmp) / "importance.csv"))
    else:
        raise ValueError(
            "Weights need matching training-importance records for the paper exhibits"
        )
    return frame, imp, note


def validate_importance(imp, year, model, features, macros):
    if model in ("OLS", "OLS-3"):
        if not imp.empty:
            raise ValueError("Unexpected OLS importance")
        return
    if (
        imp.empty
        or not imp.year.eq(year).all()
        or not imp.model.eq(model).all()
        or imp.duplicated(["kind", "variable"]).any()
        or not np.isfinite(imp.importance).all()
    ):
        raise ValueError("Invalid or absent fitted importance records")
    for kind, required in [("characteristic", features), ("macro", macros)]:
        if not set(required) <= set(imp.loc[imp.kind.eq(kind), "variable"]):
            raise ValueError(f"Missing {kind} ablations")


def produce(stage, panel, year, model, author, config, native, work):
    meta = config["meta"]
    mode = config["action"]
    fixture = not meta.get("historical", True)
    features = SMALL if fixture else CHARACTERISTICS
    macros = SMALL_MACRO if fixture else MACRO_PREDICTORS
    test = panel.loc[panel.target_date.dt.year.eq(year)]
    origin = "common-fit"
    comparable = True
    if mode == "train":
        args = (
            panel,
            year,
            model,
            meta,
            stage,
            features,
            macros,
            config["profiles"][author],
            config["device"],
            config["jobs"],
        )
        f, imp, note = (
            fitted_ivonne(*args) if author == "ivonne" else fitted_jerry(*args, work)
        )
    else:
        if native is None or not native.is_dir():
            raise FileNotFoundError(f"Missing {author} {model}/{year} source")
        old = (
            load(native / "receipt.json")
            if (native / "receipt.json").is_file()
            else None
        )
        if old:
            if (old["data_id"], old["author"], old["year"], old["model"]) != (
                config["data_id"],
                author,
                year,
                model,
            ):
                raise ValueError(
                    "Imported receipt disagrees with panel, year, model or author"
                )
            for name, sha in old["files"].items():
                # Check the files needed for the requested replay mode.
                if mode == "weights" and name == "predictions.parquet":
                    continue
                if mode == "forecasts" and name in (
                    "weights.pkl",
                    "checkpoint.pkl",
                    "fit.json",
                ):
                    continue
                if digest(native / name) != sha:
                    raise ValueError(f"Invalid checksum for {name}")
            comparable = old["validation_comparable"]
        else:
            comparable = False
            if mode == "forecasts" and not legacy_panel_matches(
                native, meta.get("panel_sha256")
            ):
                raise ValueError(
                    "Historical forecast has no matching prepared-panel hash"
                )
        if mode == "weights":
            f, imp, note = replay_weight(native, test, year, model, author, panel=panel)
            origin = "weight-replay" if old else "legacy-weight-on-common-panel"
        else:
            if (native / "predictions.parquet").is_file():
                f = pd.read_parquet(native / "predictions.parquet")
                imp = pd.read_parquet(native / "importance.parquet")
                note = load(native / "selection.json")
            else:
                f = pd.read_csv(
                    native / "predictions.csv", parse_dates=["date"]
                ).rename(columns={"date": "target_date"})
                imp = jerry_importance(pd.read_csv(native / "importance.csv"))
                note = jerry_note(load(native / "fit.json"))
            origin = (
                "saved-forecast" if old else "legacy-forecast-validated-on-common-keys"
            )
        if note.get("input_origin", "").startswith("legacy"):
            comparable = False
    if (note["year"], note["model"]) != (year, model):
        raise ValueError("Selection metadata has a different model/year")
    f = checked_forecast(f, test[list(FORECAST_FIELDS)], year, model)
    validate_importance(imp, year, model, features, macros)
    f.to_parquet(stage / "predictions.parquet", index=False)
    imp.to_parquet(stage / "importance.parquet", index=False)
    note = {**note, "author": author, "input_origin": origin}
    save(stage / "selection.json", note)
    files = {p.name: digest(p) for p in stage.iterdir() if p.is_file()}
    save(
        stage / "receipt.json",
        {
            "year": year,
            "model": model,
            "author": author,
            "files": files,
            "data_id": config["data_id"],
            "validation_comparable": comparable,
            "origin": origin,
        },
    )
