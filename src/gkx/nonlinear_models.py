"""Nonlinear GKX estimators with an explicit formal-training entry point.

Network routines adapted from the team's jiarui/gkx-replication-v3 branch,
commit e2b1978d48ac1859ccf79903b5a8a407761dc6a6 (models.py). Formal calls use
the paper's 10-member ensemble, 100 epochs, 10000 batch size, patience 5,
32/16/8/4/2 hidden-width pyramid, ReLU then batch normalization, and L1 penalty.
Synthetic self-checks never qualify as historical results.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

HIDDEN = (32, 16, 8, 4, 2)
DEBUG_EPOCHS = 20
DEBUG_BATCH_SIZE = 64

@dataclass
class NeuralEnsemble:
    """Portable weights plus running batch-norm moments; inference needs only NumPy."""

    members: list
    histories: list

    def predict(self, x):
        result = np.zeros(len(x), dtype="float64")
        for layers in self.members:
            h = x
            for weight, bias in layers[:-1]:
                h = np.maximum(h @ weight + bias, 0.0)
            weight, bias = layers[-1]
            result += (h @ weight + bias).reshape(-1)
        return result / len(self.members)


def train_network(name, p, xt, yt, xv, yv, seed, profile, debug, device):
    import torch
    from torch import nn

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"} or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError(f"PyTorch device unavailable: {device}")
    count = 1 if debug else (2 if profile == "midway" else 10)
    epochs = DEBUG_EPOCHS if debug else 100
    batch_size = min(len(yt), DEBUG_BATCH_SIZE if debug else 10000)
    if batch_size < 2:
        raise ValueError("BatchNorm requires at least two training observations.")
    width = [xt.shape[1], *HIDDEN[: int(name[2:])]]
    members, histories = [], []
    for member in range(count):
        run_seed = seed + member
        torch.manual_seed(run_seed)
        generator = np.random.default_rng(run_seed)
        layers = []
        for a, b in zip(width, width[1:]):
            layers.extend((nn.Linear(a, b), nn.ReLU(), nn.BatchNorm1d(b)))
        layers.append(nn.Linear(width[-1], 1))
        if debug:
            # Start the small synthetic run at the intercept-only forecast.
            # Random hidden weights still distinguish features and depths.
            with torch.no_grad():
                layers[-1].weight.zero_()
                layers[-1].bias.fill_(float(np.mean(yt)))
        net = nn.Sequential(*layers).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=p["learning_rate"])
        best, best_state, stale = math.inf, None, 0
        losses = []
        for epoch in range(1, epochs + 1):
            net.train()
            order = generator.permutation(len(yt))
            # Split the final singleton together with its predecessor for BN.
            starts = list(range(0, len(yt), batch_size))
            if len(starts) > 1 and len(yt) - starts[-1] == 1:
                starts.pop()
            for lo, hi in zip(starts, starts[1:] + [len(yt)]):
                idx = order[lo:hi]
                xb = torch.from_numpy(xt[idx]).to(device)
                yb = torch.from_numpy(yt[idx]).to(device)
                prediction = net(xb).flatten()
                loss = (prediction - yb).square().mean()
                loss += p["l1"] * sum(
                    layer.weight.abs().sum()
                    for layer in net
                    if isinstance(layer, nn.Linear)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            net.eval()
            val_sse = 0.0
            with torch.no_grad():
                for lo in range(0, len(yv), batch_size):
                    xb = torch.from_numpy(xv[lo : lo + batch_size]).to(device)
                    err = net(xb).flatten().cpu().numpy() - yv[lo : lo + batch_size]
                    val_sse += float(err.astype(float) @ err)
            losses.append(val_sse / len(yv))
            if val_sse < best:
                best, stale = val_sse, 0
                best_state = copy.deepcopy(net.state_dict())
                best_epoch = epoch
            else:
                stale += 1
                if stale >= 5:
                    break
        if best_state is None:
            raise FloatingPointError("Nonfinite neural validation loss")
        net.load_state_dict(best_state)
        net.cpu().eval()
        # Appendix B.3 applies BN *after* ReLU. At inference its affine
        # transformation can therefore be folded into the next linear layer.
        affine = []
        for k in range(0, len(layers), 3):
            layer = layers[k]
            w, b = layer.weight.detach().T, layer.bias.detach()
            if k:
                bn = layers[k - 1]
                scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
                shift = bn.bias.detach() - bn.running_mean * scale
                b = b + shift @ w
                w = scale[:, None] * w
            affine.append((w.numpy().copy(), b.numpy().copy()))
        members.append(affine)
        histories.append(
            {"seed": run_seed, "selected_epoch": best_epoch, "validation_mse": losses}
        )
        # Verify the checkpoint's portable representation against PyTorch.
        probe = xv[:32]
        with torch.no_grad():
            expected = net(torch.from_numpy(probe)).numpy().ravel()
        np.testing.assert_allclose(
            NeuralEnsemble([affine], []).predict(probe), expected, rtol=2e-5, atol=2e-6
        )
    return NeuralEnsemble(members, histories)


def candidate_grid(name):
    """Committed discretization of the published hyperparameter ranges."""
    if name == "RF":
        return [{"depth": depth, "features": features, "trees": 300}
                for depth in range(1, 7) for features in [3, 5, 10, 20, 30, 50, 100, 150, 200]]
    if name == "GBRT+H":
        return [{"depth": depth, "learning_rate": rate, "trees": trees}
                for depth in [1, 2] for rate in [.01, .1] for trees in range(1, 1001)]
    if name in [f"NN{k}" for k in range(1, 6)]:
        return [{"l1": float(penalty), "learning_rate": rate}
                for penalty in np.geomspace(1e-5, 1e-3, 5) for rate in [.001, .01]]
    raise ValueError(f"Unknown nonlinear model: {name}")


def fit_candidates(name, xt, yt, xv, yv, *, candidates=None, seed=32800, threads=1, device="cpu"):
    """Select on validation MSE; the test sample never enters this function.

    Boosting evaluates all requested nested prefixes from four fits. Forest
    threads are explicit, respecting the Slurm allocation. Formal neural calls
    always use the strict 10-member ensemble; custom candidate grids must be
    identified in run metadata rather than silently labeled the paper grid.
    """
    if threads < 1:
        raise ValueError("threads must be positive.")
    if xt.ndim != 2 or xv.ndim != 2 or xt.shape[1] != xv.shape[1]:
        raise ValueError("Train/validation designs have different shapes.")
    yt, yv = np.asarray(yt, dtype=float), np.asarray(yv, dtype=float)
    if yt.shape != (len(xt),) or yv.shape != (len(xv),) or not len(yv) or not np.isfinite(yt).all() or not np.isfinite(yv).all():
        raise ValueError("Invalid train/validation labels.")
    candidates = candidate_grid(name) if candidates is None else list(candidates)
    if not candidates:
        raise ValueError("No model candidates.")
    best, best_parameters, best_loss, scores = None, None, math.inf, []

    def consider(parameters, fitted, prediction=None):
        nonlocal best, best_parameters, best_loss
        if prediction is None:
            prediction = np.concatenate([fitted.predict(xv[i:i+8192]) for i in range(0, len(xv), 8192)])
        if not np.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite validation forecast.")
        mse = float(np.mean((prediction.astype(float)-yv)**2))
        scores.append({"parameters": dict(parameters), "validation_mse": mse})
        if mse < best_loss:
            best, best_parameters, best_loss = fitted, dict(parameters), mse

    if name == "GBRT+H":
        for depth, rate in sorted({(p["depth"], p["learning_rate"]) for p in candidates}):
            counts = {p["trees"] for p in candidates if p["depth"] == depth and p["learning_rate"] == rate}
            fitted = GradientBoostingRegressor(loss="huber", alpha=.999, init="zero", max_depth=depth,
                                               learning_rate=rate, n_estimators=max(counts), random_state=seed).fit(xt, yt)
            for trees, prediction in enumerate(fitted.staged_predict(xv), 1):
                if trees in counts:
                    consider({"depth": depth, "learning_rate": rate, "trees": trees}, fitted, prediction)
        best = copy.copy(best)
        best.estimators_ = best.estimators_[:best_parameters["trees"]].copy()
        best.n_estimators = best.n_estimators_ = best_parameters["trees"]
        best.train_score_ = best.train_score_[:best_parameters["trees"]].copy()
    elif name == "RF":
        for parameters in candidates:
            fitted = RandomForestRegressor(n_estimators=parameters["trees"], max_depth=parameters["depth"],
                                            max_features=min(parameters["features"], xt.shape[1]),
                                            bootstrap=True, n_jobs=threads, random_state=seed).fit(xt, yt)
            consider(parameters, fitted)
    elif name in [f"NN{k}" for k in range(1, 6)]:
        import torch
        if xt.dtype != np.dtype("float32") or xv.dtype != np.dtype("float32"):
            raise ValueError("Neural train/validation designs must provide float32 batches.")
        torch.set_num_threads(threads)
        for parameters in candidates:
            # PyTorch minibatches and BatchNorm use float32, as in the reviewed producer.
            fitted = train_network(name, parameters, xt, yt.astype("float32"), xv, yv.astype("float32"),
                                    seed, "strict", False, device)
            consider(parameters, fitted)
    else:
        raise ValueError(f"Unknown nonlinear model: {name}")
    return best, best_parameters, scores


