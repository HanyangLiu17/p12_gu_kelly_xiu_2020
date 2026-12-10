"""Persistent validation candidates and resumable sklearn Huber boosting paths."""

import copy
import pickle
import time
import numpy as np


def store(path, obj):
    from wrds_format import staged

    with staged(path) as tmp, tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load(path):
    with path.open("rb") as f:
        return pickle.load(f)


def glm_design(x):
    """Compute training quartiles and the native float32 basis with bounded temporaries."""
    from gkx.models import spline_basis

    knots = np.empty((3, x.shape[1]), dtype="float32")
    for start in range(0, x.shape[1], 64):
        cols = slice(start, start + 64)
        knots[:, cols] = np.quantile(x[:, cols], (0.25, 0.5, 0.75), axis=0)
    basis = np.empty((len(x), 4 * x.shape[1]), dtype="float32")
    for start in range(0, len(x), 4096):
        rows = slice(start, start + 4096)
        basis[rows] = spline_basis(x[rows], knots)
    return knots, basis


def enable(work, *, log=None, cache=None):
    """Use the frozen Midway storage by default or portable atomic callbacks."""
    import hashlib
    if log is None:
        from common import events
    else:
        events = log
    if cache is None:
        def read_state(path):
            return load(path)

        def write_state(path, value):
            store(path, value)
    else:
        read_state, write_state = cache.load, cache.store
    from gkx import training
    from gkx.models import GradientBoostingRegressor

    original = training.fit_best
    from pathlib import Path
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    import gkx.models

    compatible = (
        digest(Path(gkx.models.__file__))
        == "27b2e147c4052087da359945b314fab416461f08e8e8524a0ed312d9c6c83faa"
    )
    if not compatible and digest(Path(gkx.models.__file__)) == "caebd0f858488da2fc696f5b93d575b4efc44aca82478e1a33cd6d5b64dd2ae9":
        portable = Path(gkx.models.__file__).with_name('neural.py')
        compatible = portable.is_file() and digest(portable) == "f840ca80c3cdfaf224378df1a4d5532a4002039bbc7cffa7c110324a9dfb9e22"
    if not compatible:
        events(
            "Local estimator code differs from the validated release; using its native candidate selection and saving the selected fit."
        )
    work.mkdir(exist_ok=True, parents=True)

    def fit_best(name, xt, yt, xv, yv, candidates, three, profile, debug, seed, device):
        all_done = work / "selected.pkl"
        if all_done.is_file():
            return read_state(all_done)
        if not compatible or name in ("PLS", "PCR", "OLS", "OLS-3"):
            result = original(
                name, xt, yt, xv, yv, candidates, three, profile, debug, seed, device
            )
        else:
            if name == "GBRT":
                groups = {}
                for p in candidates:
                    groups.setdefault((p["depth"], p["learning_rate"]), []).append(p)
                groups = [groups[k] for k in sorted(groups)]
            else:
                groups = [[p] for p in candidates]
            prepared_glm = None
            best_loss = float("inf")
            best = None
            scores = []
            for i, group in enumerate(groups):
                prefix = work / f"candidate-{i}"
                result_file = prefix.with_suffix(".pkl")
                if not result_file.is_file():
                    if name == "GBRT":
                        stage = work / f"boost-{i}.pkl"
                        p = group[0]
                        clf = (
                            read_state(stage)
                            if stage.exists()
                            else GradientBoostingRegressor(
                                loss="huber",
                                alpha=0.999,
                                max_depth=p["depth"],
                                learning_rate=p["learning_rate"],
                                random_state=seed,
                                warm_start=True,
                            )
                        )
                        n = getattr(clf, "n_estimators_", 0)
                        final = max(p["trees"] for p in group)
                        while n < final:
                            n = min(n + 5, final)
                            clf.set_params(n_estimators=n)
                            clf.fit(xt, yt)
                            write_state(stage, clf)
                            events(
                                f"GBRT path {i + 1}/{len(groups)}: {n}/{final} trees"
                            )
                        wanted = {p["trees"]: p for p in group}
                        losses = []
                        for n, yhat in enumerate(clf.staged_predict(xv), 1):
                            if n in wanted:
                                mse = float(np.mean((yhat.astype(float) - yv) ** 2))
                                if not np.isfinite(mse):
                                    raise FloatingPointError("Nonfinite validation MSE")
                                losses.append(
                                    {"params": wanted[n], "validation_mse": mse}
                                )
                        chosen = min(losses, key=lambda s: s["validation_mse"])[
                            "params"
                        ]
                        fit = copy.copy(clf)
                        n = chosen["trees"]
                        fit.estimators_ = fit.estimators_[:n].copy()
                        fit.n_estimators = fit.n_estimators_ = n
                        fit.warm_start = False
                        part = (fit, chosen, losses)
                    elif name == "GLM":
                        # Penalties share the training-only knots and design. Each fit keeps its own checkpoint.
                        from gkx.models import proximal_fit

                        if prepared_glm is None:
                            prepared_glm = glm_design(xt)
                        knots, features = prepared_glm
                        params = group[0]
                        fit = proximal_fit(
                            features, yt, params["penalty"], knots, debug
                        )
                        pred = np.concatenate(
                            [
                                fit.predict(xv[j : j + 8192])
                                for j in range(0, len(xv), 8192)
                            ]
                        )
                        mse = float(np.mean((pred.astype(float) - yv) ** 2))
                        if not np.isfinite(mse):
                            raise FloatingPointError("Nonfinite validation MSE")
                        part = fit, params, [{"params": params, "validation_mse": mse}]
                    else:
                        part = original(
                            name,
                            xt,
                            yt,
                            xv,
                            yv,
                            group,
                            three,
                            profile,
                            debug,
                            seed,
                            device,
                        )
                    write_state(result_file, part)
                    if name == "GBRT":
                        stage.unlink(missing_ok=True)
                    events(f"{name} candidate group {i + 1}/{len(groups)} checkpointed")
                else:
                    part = read_state(result_file)
                fit, selected, history = part
                scores.extend(history)
                loss = min(s["validation_mse"] for s in history)
                if loss < best_loss:
                    best, best_p, best_loss = fit, selected, loss
            result = (best, best_p, scores)
        write_state(all_done, result)
        for path in work.glob("candidate-*.pkl"):
            path.unlink()
        return result

    training.fit_best = fit_best
    # Keep the repository's exact math and loop order. Only the accumulator is persisted.
    # Fail explicitly on an unsupported Midway source layout.
    import inspect, textwrap

    src = textwrap.dedent(inspect.getsource(training.model_artifacts))
    old = "        delta_sse = np.zeros(len(groups))\n        for i in range(0, len(yt), 4096):"
    new = """        progress = work / "ablation.pkl"
        if progress.is_file():
            offset, delta_sse = load(progress)
        else:
            offset, delta_sse = 0, np.zeros(len(groups))
        last_save = time.monotonic()
        for i in range(offset, len(yt), 4096):"""
    anchor = "        denom = np.square(yt.astype(float)).sum()"
    insertion = """            if time.monotonic() - last_save >= 180 or i + 4096 >= len(yt):
                store(progress, (min(i + 4096, len(yt)), delta_sse))
                last_save = time.monotonic()
                events(f"{name} importance: {min(i+4096,len(yt))}/{len(yt)} rows")
"""
    if src.count(old) != 1 or src.count(anchor) != 1:
        events("Using the local working tree’s original importance calculation.")
        return
    ns = {
        **vars(training),
        "work": work,
        "load": read_state,
        "store": write_state,
        "time": time,
        "events": events,
    }
    exec(
        compile(
            src.replace(old, new).replace(anchor, insertion + anchor),
            "<gkx-durable-artifacts>",
            "exec",
        ),
        ns,
    )
    training.model_artifacts = ns["model_artifacts"]
