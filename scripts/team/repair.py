"""Refit one selected model-year into a separate directory and replay its checkpoint."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from campaign import FILES, PENALIZED, atomic, catalog, read, sha
from filelock import FileLock
from threadpoolctl import threadpool_limits
from verify_fit import replay, setup

HERE = Path(__file__).resolve().parent
ACCEL = HERE.parents[1] / "replications/jerry/acceleration"
sys.path.insert(0, str(ACCEL))


def install_search(work, lib, settings, log, *, cache=None):
    if cache is None:
        import resume_fit
        resume_fit.enable(work / "baseline")
    else:
        resume_fit = cache
    from gkx import models, training
    from native import qualify_spline, spline, tree_backend
    from proximal import SplineDesign, solve

    baseline_search = training.fit_best

    def search(name, xt, yt, xv, yv, candidates, three, profile, debug, seed, device):
        if name.startswith("NN"):
            from gkx.neural import train_network

            models.train_network = train_network
        if name not in PENALIZED:
            ctx = (
                tree_backend(xt, yt, xv, seed, lib, settings["presort_bytes"], log)
                if name == "GBRT" and settings["cpp_trees"]
                else nullcontext(
                    "pytorch-verified-export"
                    if name.startswith("NN")
                    else ("sklearn" if name == "GBRT" else "frozen")
                )
            )
            with ctx as backend:
                log(f"{name} backend={backend}")
                atomic(work / "backend.json", {"backend": backend})
                return baseline_search(
                    name,
                    xt,
                    yt,
                    xv,
                    yv,
                    candidates,
                    three,
                    profile,
                    debug,
                    seed,
                    device,
                )
        gpu = None
        if (
            name == "ENet"
            and settings.get("try_gpu_enet")
            and os.environ.get("GKX_CPU_ONLY") != "1"
        ):
            from gpu_blas import QualifiedGPU

            gpu = QualifiedGPU(log)
        knots = None
        features = xt
        backend = "blas-working-set"
        pilot = {}
        if name == "GLM":
            native_ok, pilot = qualify_spline(xt, models.spline_basis, lib)
            log(f"GLM training-fold spline pilot {pilot}")
            if native_ok:
                baseline_basis = models.spline_basis
                models.spline_basis = lambda x, k: spline(x, k, baseline_basis, lib)
                backend += "+cpp-splines"
            knots = np.empty((3, xt.shape[1]), dtype="f4")
            # Keep training-quantile temporaries below about 64 MiB per block.
            batch = max(1, min(64, 64 * 2**20 // max(4 * len(xt), 1)))
            for start in range(0, xt.shape[1], batch):
                cols = slice(start, start + batch)
                knots[:, cols] = np.quantile(xt[:, cols], [0.25, 0.5, 0.75], axis=0)
            features = SplineDesign(xt, knots, models.spline_basis)
        atomic(work / "backend.json", {"backend": backend, "spline_pilot": pilot})
        log(
            f"{name} backend={backend} design={features.shape} cache_MiB={settings['cache_bytes'] // 2**20}"
        )
        scores = []
        best = None
        best_loss = float("inf")
        for i, params in enumerate(candidates):
            key = work / f"penalty-{i}"
            done = key.with_suffix(".pkl")
            state = key.with_suffix(".state")
            if done.exists():
                fit, mse = resume_fit.load(done)
            else:

                def run_solver(accelerator, initial):
                    return solve(
                        features,
                        yt,
                        params["penalty"],
                        knots,
                        settings["max_iter"],
                        settings["cache_bytes"],
                        log,
                        tolerance=settings["tolerance"],
                        resume=initial,
                        save=lambda s: resume_fit.store(state, s),
                        gpu=accelerator,
                    )

                initial = resume_fit.load(state) if state.is_file() else None
                gpu_used = False
                if gpu:
                    before = gpu.used
                    try:
                        fit = run_solver(gpu, initial)
                    except (RuntimeError, FloatingPointError) as exc:
                        log(
                            f"GPU candidate failed; restarting this penalty on CPU: {exc}"
                        )
                        fit = run_solver(None, None)
                    else:
                        gpu_used = gpu.used > before
                        if gpu_used and not fit.optimizer["converged"]:
                            log("CPU certificate failed; restarting candidate on CPU")
                            fit = run_solver(None, None)
                            gpu_used = False
                else:
                    fit = run_solver(None, initial)
                if name == "ENet":
                    fit.optimizer["working_set_backend"] = (
                        "cuda-fp64+cpu-kkt" if gpu_used else "cpu"
                    )
                if not fit.optimizer["converged"]:
                    raise RuntimeError(
                        f"{name} candidate {params} at iteration cap: {fit.optimizer}"
                    )
                pred = np.concatenate(
                    [fit.predict(xv[j : j + 8192]) for j in range(0, len(xv), 8192)]
                )
                mse = float(np.mean((pred.astype("f8") - yv) ** 2))
                if not np.isfinite(mse):
                    raise FloatingPointError("Nonfinite validation MSE")
                resume_fit.store(done, (fit, mse))
                state.unlink(missing_ok=True)
            log(
                f"{name} candidate {i + 1}/{len(candidates)} params={params} validation_mse={mse:.10g} KKT={fit.optimizer['kkt_residual']:.3g}"
            )
            scores.append(
                dict(params=params, validation_mse=mse, optimizer=fit.optimizer)
            )
            if mse < best_loss:
                best, best_p, best_loss = fit, params, mse
        if gpu:
            # Retain pilot evidence even when the CPU wins every comparison.
            used = any(
                v["optimizer"].get("working_set_backend") == "cuda-fp64+cpu-kkt"
                for v in scores
            )
            atomic(
                work / "backend.json",
                {
                    "backend": backend + ("+cuda-fp64" if used else ""),
                    "cuda_matrix_allocations": gpu.used,
                    "gpu_pilots": gpu.pilots,
                },
            )
            gpu.close()
        return best, best_p, scores

    training.fit_best = search


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("index", type=int)
    a = p.parse_args()
    run = a.run.resolve()
    out = a.output.resolve()
    plan = read(a.plan)
    year, name = plan["pairs"][a.index]
    settings = plan["settings"]
    info = setup(run)
    from common import events as log

    if info["signature"] != plan["signature"]:
        raise ValueError("Plan belongs to a different run")
    cfg = read(run / "run.json")
    source = info["models"][name]
    target = out / "accepted" / str(year) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=1):
        row = next(
            r for r in catalog(run, out) if (r["year"], r["model"]) == (year, name)
        )
        if (
            row["decision"] in ("in_flight", "accept")
            or row["decision"] == "controller"
            and (not plan.get("include_waiting") or row["state"] != "WAIT")
        ):
            log(f"Skipped {year}/{name}: {row['decision']}")
            return
        if row["decision"] == "inspect" or target.exists():
            raise ValueError(
                f"Existing repair failed validation at {target}; select a new output for a replacement"
            )
        from engine import args, read_slice
        from gkx import models, training
        from gkx.pipeline import _signature
        from native import library

        snapshot = Path(info["snapshot"])
        manifest = read(snapshot / "manifest.json")
        if (
            manifest["config"]["debug"]
            or _signature(manifest, (name,), args(year=year, models=name), {})
            != source["signature"]
        ):
            raise ValueError(
                "Prepared data or frozen science signature disagrees with this plan"
            )
        model_hash = sha(Path(models.__file__))
        if (
            name in PENALIZED
            or name.startswith("NN")
            or settings["cpp_trees"]
            and name == "GBRT"
        ) and model_hash not in {
            "27b2e147c4052087da359945b314fab416461f08e8e8524a0ed312d9c6c83faa",
            "caebd0f858488da2fc696f5b93d575b4efc44aca82478e1a33cd6d5b64dd2ae9",
        }:
            raise ValueError(
                "Frozen estimator differs from the qualified optimization target. Compare the model source before enabling this backend."
            )
        algorithms = {
            f.name: sha(f)
            for f in [
                Path(__file__),
                HERE / "verify_fit.py",
                ACCEL.parent / "src/gkx/neural.py",
                run / "ops/resume_fit.py",
                *sorted(ACCEL.glob("*.py")),
                *sorted(ACCEL.glob("*.cpp")),
            ]
        }
        options = dict(
            source_signature=source["signature"],
            campaign_signature=info["signature"],
            model=name,
            year=year,
            settings=settings,
            algorithms=algorithms,
            versions={
                k: version(k)
                for k in ("numpy", "scikit-learn", "scipy", "torch", "pyarrow")
            },
            python=sys.version.split()[0],
            device_policy=(
                "qualified-cuda-fp64"
                if name == "ENet"
                and settings.get("try_gpu_enet")
                and os.environ.get("GKX_CPU_ONLY") != "1"
                else "cpu"
            ),
        )
        work = (
            out
            / "work"
            / f"{year}-{name}"
            / hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()[
                :16
            ]
        )
        work.mkdir(parents=True, exist_ok=True)
        atomic(work / "settings.json", options)
        lib = None
        if name == "GLM" or (name == "GBRT" and settings["cpp_trees"]):
            try:
                lib = library(out / "native")
            except (OSError, subprocess.CalledProcessError) as e:
                log(
                    f"Native compilation unavailable, continuing with stock kernels: {e}"
                )
        install_search(work, lib, settings, log)
        log(f"{year}/{name}: reading frozen panel; output={target}")
        panel = read_slice(snapshot / "panel.parquet", year)
        with (
            tempfile.TemporaryDirectory(dir=target.parent) as td,
            threadpool_limits(int(os.getenv("GKX_THREADS", "1"))),
        ):
            training.train_year(
                panel,
                year=year,
                models=(name,),
                profile=cfg["profile"],
                debug=False,
                output=Path(td),
                seed=32800,
                device="cpu",
            )
            folder = Path(td) / str(year) / name
            test = panel.loc[panel.target_date.dt.year.eq(year)]
            check = replay(folder, test, year, name, cfg["profile"])
            comparison = None
            old_predictions = (
                Path(row["path"]) / "predictions.csv"
                if row["path"]
                else run.parent / "previous" / str(year) / name / "predictions.csv"
            )
            if old_predictions.is_file():
                old = pd.read_csv(old_predictions)
                new = pd.read_csv(folder / "predictions.csv")
                keys = ["date", "permno", "model"]
                joined = old.merge(
                    new, on=keys, validate="one_to_one", how="outer", indicator=True
                )
                if (
                    joined["_merge"].eq("both").all()
                    and np.isfinite(joined[["prediction_x", "prediction_y"]])
                    .all()
                    .all()
                ):
                    diff = 10000 * (joined.prediction_y - joined.prediction_x)
                    comparison = dict(
                        stock_months=len(diff),
                        rms_delta_bp=float(np.sqrt((diff**2).mean())),
                        max_abs_delta_bp=float(diff.abs().max()),
                    )
            settings_meta = read(work / "backend.json")
            atomic(
                folder / "recovery.json",
                dict(
                    **options,
                    **settings_meta,
                    replay=check,
                    comparison=comparison,
                    sha256={f: sha(folder / f) for f in FILES},
                    bytes={f: (folder / f).stat().st_size for f in FILES},
                ),
            )
            folder.rename(target)
        log(
            f"ACCEPTED {year}/{name} replayed={check['rows']} max_delta_bp={check['replay_max_diff_bp']:.4g}"
        )


if __name__ == "__main__":
    main()
