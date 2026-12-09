"""Same sklearn Huber boosting grid, four independent paths and resumable trees.

Parallelism is across depth/learning-rate paths, not across sequential trees.
Warm starts preserve sklearn's fitted RNG and estimator state. Every requested
tree prefix is evaluated in the same deterministic order as the frozen runner.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pickle
import uuid

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .artifacts import file_sha256
from .direct_runs import write_immutable
from .slurm_submission import write_new


class PathCheckpoints:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        write_immutable(self.directory/"scope.json", identity)

    def load(self):
        receipts = []
        for path in self.directory.glob("receipt_*.json"):
            try:
                receipts.append(json.loads(path.read_text()))
            except json.JSONDecodeError:
                continue
        if not receipts:
            return None
        best = max(receipts, key=lambda x: x["trees"])
        if len({r["sha256"] for r in receipts if r["trees"] == best["trees"]}) != 1:
            raise ValueError("Competing boosting checkpoint states require review.")
        name = best["file"]
        if Path(name).name != name or file_sha256(self.directory/name) != best["sha256"]:
            raise ValueError("A boosting checkpoint changed.")
        with (self.directory/name).open("rb") as stream:
            estimator = pickle.load(stream)
        if estimator.n_estimators_ != best["trees"]:
            raise ValueError("Checkpoint stage count does not match its fitted trees.")
        return estimator

    def save(self, estimator):
        token = uuid.uuid4().hex
        path = self.directory/f"trees_{token}.pkl"
        with path.open("xb") as stream:
            pickle.dump(estimator, stream, protocol=pickle.HIGHEST_PROTOCOL)
        write_new(self.directory/f"receipt_{token}.json", {
            "trees": int(estimator.n_estimators_), "file": path.name, "sha256": file_sha256(path)})


def fit_boosting_paths(xt, yt, xv, yv, candidates, *, seed, directory,
                       identity, workers=4, checkpoint_every=25, progress=lambda _: None):
    if workers < 1 or checkpoint_every < 1:
        raise ValueError("Positive worker count and checkpoint interval required.")
    yt, yv = np.asarray(yt, dtype=float), np.asarray(yv, dtype=float)
    if (xt.ndim != 2 or xv.ndim != 2 or xt.shape[1] != xv.shape[1]
            or yt.shape != (len(xt),) or yv.shape != (len(xv),) or not len(yv)
            or not np.isfinite(yt).all() or not np.isfinite(yv).all()):
        raise ValueError("Invalid boosting training/validation arrays.")
    pairs = sorted({(p["depth"], p["learning_rate"]) for p in candidates})
    if not pairs:
        raise ValueError("At least one boosting path is required.")

    def fit_path(pair):
        depth, rate = pair
        counts = sorted({p["trees"] for p in candidates
                         if (p["depth"], p["learning_rate"]) == pair})
        if not counts or counts[0] < 1:
            raise ValueError("Boosting tree counts must be positive.")
        scope = {**identity, "depth": depth, "learning_rate": rate,
                 "seed": seed, "counts": counts}
        store = PathCheckpoints(Path(directory)/f"depth{depth}_rate{rate}", scope)
        fitted = store.load()
        if fitted is not None:
            expected = {"loss": "huber", "alpha": .999, "init": "zero",
                        "max_depth": depth, "learning_rate": rate, "random_state": seed}
            if any(fitted.get_params()[k] != v for k, v in expected.items()):
                raise ValueError("Boosting checkpoint parameters differ from the original fit.")
            progress({"phase": "boosting_path_resumed", "depth": depth,
                      "learning_rate": rate, "trees": fitted.n_estimators_})
        else:
            fitted = GradientBoostingRegressor(loss="huber", alpha=.999, init="zero",
                max_depth=depth, learning_rate=rate, n_estimators=min(checkpoint_every, max(counts)),
                random_state=seed, warm_start=True)
        stage = getattr(fitted, "n_estimators_", 0)
        while stage < max(counts):
            fitted.set_params(n_estimators=min(stage+checkpoint_every, max(counts)))
            fitted.fit(xt, yt)
            stage = fitted.n_estimators_
            store.save(fitted)
            progress({"phase": "boosting_path_checkpoint", "depth": depth,
                      "learning_rate": rate, "trees": stage, "total_trees": max(counts)})
        scores, best_count, best_mse = [], None, float("inf")
        requested = set(counts)
        for count, prediction in enumerate(fitted.staged_predict(xv), 1):
            if count not in requested:
                continue
            mse = float(np.mean((prediction.astype(float)-yv)**2))
            if not np.isfinite(mse):
                raise FloatingPointError("Nonfinite boosting validation forecast.")
            parameters = {"depth": depth, "learning_rate": rate, "trees": count}
            scores.append({"parameters": parameters, "validation_mse": mse})
            if mse < best_mse:
                best_count, best_mse = count, mse
        # All scoring has finished before removing unused suffix trees.
        fitted.estimators_ = fitted.estimators_[:best_count].copy()
        fitted.n_estimators = fitted.n_estimators_ = best_count
        fitted.train_score_ = fitted.train_score_[:best_count].copy()
        return fitted, scores

    with ThreadPoolExecutor(max_workers=min(workers, len(pairs))) as pool:
        outputs = list(pool.map(fit_path, pairs))
    records = [record for _, scores in outputs for record in scores]
    best_record = min(records, key=lambda r: r["validation_mse"])
    pair = (best_record["parameters"]["depth"], best_record["parameters"]["learning_rate"])
    return outputs[pairs.index(pair)][0], best_record["parameters"], records
