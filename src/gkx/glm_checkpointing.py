"""Restartable copies of the frozen cached-APG steps, without statistical changes.

Moments and completed iteration states are saved in new immutable NPZ files.
Only a checksummed receipt commits a snapshot. Old attempts are never removed.
The frozen optimizer remains untouched for the already queued OLS worker.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np

from .artifacts import file_sha256, signature
from .direct_runs import write_immutable
from .huber_cached import HuberMoments
from .linear_models import LinearFit, huber_value_gradient, penalty_and_prox, validate_xy
from .slurm_submission import read_json, write_new


def array_digest(value):
    if value is None:
        return None
    value = np.ascontiguousarray(value)
    return {"shape": list(value.shape), "dtype": value.dtype.str,
            "sha256": hashlib.sha256(value.tobytes()).hexdigest()}


class CheckpointStore:
    def __init__(self, directory, identity):
        self.key = signature(identity)
        self.directory = Path(directory)/self.key[:24]
        self.directory.mkdir(parents=True, exist_ok=True)
        write_immutable(self.directory/"scope.json", {"identity": identity, "identity_sha256": self.key})

    def save(self, slot, arrays, *, iteration=0, complete=False):
        directory = self.directory/slot
        directory.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        path = directory/f"state_{token}.npz"
        with path.open("xb") as stream:
            np.savez(stream, **arrays)
        receipt = {"scope_sha256": self.key, "iteration": int(iteration), "complete": bool(complete),
                   "file": path.name, "sha256": file_sha256(path),
                   "created_utc": datetime.now(timezone.utc).isoformat()}
        write_new(directory/f"receipt_{token}.json", receipt)
        return receipt

    def load(self, slot):
        directory = self.directory/slot
        receipts = []
        for path in directory.glob("receipt_*.json"):
            try:
                value = read_json(path)
            except json.JSONDecodeError:
                continue  # an interrupted receipt never commits its NPZ
            if value.get("scope_sha256") != self.key:
                raise ValueError("Checkpoint scope changed.")
            receipts.append(value)
        if not receipts:
            return None
        best = max(receipts, key=lambda value: (value["iteration"], value["complete"]))
        peers = [item for item in receipts if (item["iteration"], item["complete"]) ==
                 (best["iteration"], best["complete"])]
        if len({item["sha256"] for item in peers}) != 1:
            raise ValueError("Competing checkpoint states require review.")
        filename = best["file"]
        if Path(filename).name != filename or file_sha256(directory/filename) != best["sha256"]:
            raise ValueError("Checkpoint artifact changed.")
        with np.load(directory/filename, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        if not all(np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("Nonfinite checkpoint state.")
        return best, arrays


def training_moments(x, y, delta, store, progress=lambda _: None):
    """Reuse precisely the saved Gram moments instead of recomputing on resume."""
    x, y = validate_xy(x, y)
    slot = "moments_"+signature({"shape": list(x.shape), "target": array_digest(y), "delta": delta})[:24]
    saved = store.load(slot)
    if saved is None:
        engine = HuberMoments(x, y, delta, progress=progress)
        store.save(slot, {"gram": engine.gram, "cross": engine.cross, "row_norm": engine.row_norm,
                          "target_square": np.asarray(engine.target_square)}, complete=True)
        return engine
    _, arrays = saved
    n, p = x.shape
    if (arrays["gram"].shape != (p, p) or arrays["cross"].shape != (p,)
            or arrays["row_norm"].shape != (n,)):
        raise ValueError("Cached training moments have incompatible dimensions.")
    engine = HuberMoments.__new__(HuberMoments)
    engine.x, engine.y, engine.delta, engine.batch_size = x, y, float(delta), 8192
    engine.gram, engine.cross, engine.row_norm = arrays["gram"], arrays["cross"], arrays["row_norm"]
    engine.target_square = float(arrays["target_square"])
    engine.anchor, engine.anchor_residual = np.zeros(p), -y.copy()
    engine.full_refreshes, engine.residual_rows = 0, 0
    progress({"phase": "huber_training_moments_reused", "rows": n})
    return engine


def engine_state(engine):
    return {"anchor": engine.anchor, "anchor_residual": engine.anchor_residual,
            "full_refreshes": np.asarray(engine.full_refreshes), "residual_rows": np.asarray(engine.residual_rows)}


def restore_engine(engine, state):
    if state["anchor"].shape != (engine.x.shape[1],) or state["anchor_residual"].shape != engine.y.shape:
        raise ValueError("Checkpoint screening state has incompatible dimensions.")
    engine.anchor, engine.anchor_residual = state["anchor"].copy(), state["anchor_residual"].copy()
    engine.full_refreshes, engine.residual_rows = int(state["full_refreshes"]), int(state["residual_rows"])


def fit_huber_resumable(moments, store, *, lam=0., rho=.5, groups=None, unpenalized=None,
                         initial=None, max_iter=3000, tolerance=1e-7, checkpoint_every=250,
                         progress=lambda _: None):
    """The frozen APG equations/order, with an iteration-boundary checkpoint."""
    if max_iter < 1 or tolerance <= 0 or checkpoint_every < 1:
        raise ValueError("Positive iteration cap, tolerance and checkpoint interval required.")
    p = moments.x.shape[1]
    penalty, prox = penalty_and_prox(p, lam, rho, groups, unpenalized)
    coef = np.zeros(p) if initial is None else np.asarray(initial, dtype=float).copy()
    if coef.shape != (p,) or not np.isfinite(coef).all():
        raise ValueError("Invalid initial coefficient vector.")
    scope = {"lambda": lam, "rho": rho, "groups": array_digest(groups), "unpenalized": unpenalized,
             "initial": array_digest(coef), "max_iter": max_iter, "tolerance": tolerance,
             "shape": list(moments.x.shape), "target": array_digest(moments.y), "delta": moments.delta}
    slot = "candidate_"+signature(scope)[:24]
    momentum, acceleration, lipschitz, iteration = coef.copy(), 1., 1., 0
    saved = store.load(slot)
    if saved is None:
        old_objective = moments.value_gradient(coef)[0]+penalty(coef)
    else:
        receipt, state = saved
        restore_engine(moments, state)
        coef, lipschitz, iteration = state["coef"].copy(), float(state["lipschitz"]), receipt["iteration"]
        if coef.shape != (p,) or lipschitz < 1 or not 1 <= iteration <= max_iter:
            raise ValueError("Invalid APG checkpoint dimensions or iteration budget.")
        if receipt["complete"]:
            value, gradient = huber_value_gradient(moments.x, moments.y, coef, moments.delta, moments.batch_size)
            certificate = lipschitz*np.linalg.norm(coef-prox(coef-gradient/lipschitz, 1/lipschitz), ord=np.inf)
            objective = value+penalty(coef)
            if (not 0 <= certificate <= tolerance or not np.isfinite(objective)
                    or abs(objective-float(state["objective"])) > 1e-10*max(1., abs(objective))):
                raise ValueError("Completed candidate failed its original full-row convergence certificate.")
            progress({"phase": "huber_candidate_reused", "lambda": lam, "iterations": iteration})
            return LinearFit(coef, iterations=iteration, objective=objective, stationarity=float(certificate))
        momentum, acceleration, old_objective = state["momentum"].copy(), float(state["acceleration"]), float(state["old_objective"])
        if momentum.shape != (p,) or acceleration < 1:
            raise ValueError("Invalid APG momentum checkpoint.")
        progress({"phase": "huber_iterations_resumed", "lambda": lam, "iterations": iteration})
    stationarity = float(state["stationarity"]) if saved is not None else np.inf
    for iteration in range(iteration+1, max_iter+1):
        value, gradient = moments.value_gradient(momentum)
        for _ in range(60):
            candidate = prox(momentum-gradient/lipschitz, 1/lipschitz)
            candidate_value, candidate_gradient = moments.value_gradient(candidate)
            change = candidate-momentum
            bound = value+gradient @ change+.5*lipschitz*(change @ change)
            if candidate_value <= bound+1e-14*max(1., abs(value)):
                break
            lipschitz *= 2
        else:
            raise RuntimeError("Cached Huber line search failed.")
        objective = candidate_value+penalty(candidate)
        stationarity = lipschitz*np.linalg.norm(candidate-prox(candidate-candidate_gradient/lipschitz, 1/lipschitz), ord=np.inf)
        if iteration == 1 or iteration % 250 == 0:
            progress({"phase": "huber_iterations", "lambda": lam, "iterations": iteration,
                      "stationarity": float(stationarity), "full_residual_refreshes": moments.full_refreshes})
        if stationarity <= tolerance:
            direct_value, direct_gradient = huber_value_gradient(moments.x, moments.y, candidate, moments.delta, moments.batch_size)
            certificate = lipschitz*np.linalg.norm(candidate-prox(candidate-direct_gradient/lipschitz, 1/lipschitz), ord=np.inf)
            if abs(direct_value-candidate_value) > 1e-10*max(1., abs(direct_value)):
                raise RuntimeError("Cached and original full-row Huber objectives disagree.")
            if certificate <= tolerance:
                fit = LinearFit(candidate, iterations=iteration, objective=direct_value+penalty(candidate), stationarity=float(certificate))
                store.save(slot, {**engine_state(moments), "coef": fit.coef, "lipschitz": np.asarray(lipschitz),
                    "objective": np.asarray(fit.objective)}, iteration=iteration, complete=True)
                return fit
        next_acceleration = (1+np.sqrt(1+4*acceleration**2))/2
        if objective > old_objective:
            momentum, next_acceleration = candidate.copy(), 1.
        else:
            momentum = candidate+(acceleration-1)/next_acceleration*(candidate-coef)
        coef, acceleration, old_objective = candidate, next_acceleration, objective
        if iteration % checkpoint_every == 0 or iteration == max_iter:
            store.save(slot, {**engine_state(moments), "coef": coef, "momentum": momentum,
                "acceleration": np.asarray(acceleration), "lipschitz": np.asarray(lipschitz),
                "old_objective": np.asarray(old_objective), "stationarity": np.asarray(stationarity)}, iteration=iteration)
            progress({"phase": "huber_checkpoint_saved", "lambda": lam, "iterations": iteration})
    raise RuntimeError(f"Cached Huber fit did not converge in {max_iter} iterations; stationarity={stationarity:.3g}.")
