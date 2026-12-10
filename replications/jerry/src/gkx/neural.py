"""Train the original networks and preserve BatchNorm operations when folding loses precision."""

import copy
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class UnfoldedMember:
    """Portable CPU arrays in the original PyTorch inference order."""

    hidden: list
    output: tuple

    @classmethod
    def from_network(cls, net):
        def array(t):
            return t.detach().cpu().contiguous().numpy().copy()

        hidden = []
        for i in range(0, len(net) - 1, 3):
            layer, bn = net[i], net[i + 2]
            hidden.append(
                (
                    array(layer.weight),
                    array(layer.bias),
                    array(bn.running_mean),
                    array(bn.running_var),
                    array(bn.weight),
                    array(bn.bias),
                    bn.eps,
                )
            )
        return cls(hidden, (array(net[-1].weight), array(net[-1].bias)))

    def predict(self, x):
        import torch
        import torch.nn.functional as F

        tensor = torch.from_numpy
        with torch.inference_mode():
            h = tensor(np.ascontiguousarray(x, dtype="float32"))
            for w, b, mean, var, scale, offset, eps in self.hidden:
                h = F.relu(F.linear(h, tensor(w), tensor(b)))
                h = F.batch_norm(
                    h,
                    tensor(mean),
                    tensor(var),
                    tensor(scale),
                    tensor(offset),
                    training=False,
                    eps=eps,
                )
            w, b = self.output
            return F.linear(h, tensor(w), tensor(b)).flatten().numpy()


@dataclass
class VerifiedEnsemble:
    members: list
    histories: list

    def predict(self, x):
        from .models import NeuralEnsemble

        result = np.zeros(len(x), dtype="float64")
        for member in self.members:
            if isinstance(member, UnfoldedMember):
                result += member.predict(x)
            else:
                result += NeuralEnsemble([member], []).predict(x)
        return result / len(self.members)


def verified_member(net, affine, probe):
    from .models import NeuralEnsemble
    import torch

    with torch.inference_mode():
        expected = net(torch.from_numpy(probe)).numpy().ravel()
    if not np.isfinite(expected).all():
        raise FloatingPointError("Nonfinite reference neural predictions")
    folded = NeuralEnsemble([affine], []).predict(probe)
    if np.allclose(folded, expected, rtol=2e-5, atol=2e-6):
        return affine, {}
    stored = UnfoldedMember.from_network(net)
    restored = stored.predict(probe)
    np.testing.assert_allclose(restored, expected, rtol=2e-5, atol=2e-6)
    return stored, dict(
        checkpoint_format="unfolded_batchnorm",
        folded_probe_max_abs=float(np.max(np.abs(folded - expected)))
        if np.isfinite(folded).all()
        else None,
        stored_probe_max_abs=float(np.max(np.abs(restored - expected))),
    )


def train_network(name, p, xt, yt, xv, yv, seed, profile, debug, device):
    from .models import DEBUG_BATCH_SIZE, DEBUG_EPOCHS, HIDDEN, NeuralEnsemble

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
        probe = xv[:32]
        stored, diagnostic = verified_member(net, affine, probe)
        members.append(stored)
        histories.append(
            {
                "seed": run_seed,
                "selected_epoch": best_epoch,
                "validation_mse": losses,
                **diagnostic,
            }
        )
    if any(isinstance(member, UnfoldedMember) for member in members):
        return VerifiedEnsemble(members, histories)
    return NeuralEnsemble(members, histories)
