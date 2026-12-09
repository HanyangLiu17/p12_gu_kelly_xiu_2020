"""Full ten-member ensembles with cached inputs and independent CUDA streams.

Every network retains its original tensor dimensions, initialization seed,
NumPy minibatch stream, Adam optimizer, BatchNorm buffers and early stopping.
No gradients, losses or parameters are pooled between ensemble members. The
frozen original trainer remains available as a numerical-check fallback.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import pickle
import tempfile
import time
import uuid

import numpy as np

from .annual_models import ForecastFit, ScaleState
from .artifacts import file_sha256, signature
from .direct_runs import write_immutable
from .nonlinear_models import HIDDEN, NeuralEnsemble, candidate_grid, train_network
from .slurm_submission import submission_lock, write_new


class CachedFeatures:
    """Materialize the unchanged CPU scaling once, then reuse it for every fit."""
    def __init__(self, values, directory, label, device, progress=lambda _: None):
        import torch
        self.shape = values.shape
        self.host = np.lib.format.open_memmap(Path(directory)/(label+".npy"), mode="w+",
            dtype="float32", shape=self.shape)
        for lo in range(0, self.shape[0], 32768):
            self.host[lo:lo+32768] = values[lo:lo+32768]
        self.host.flush()
        self.tensor, self.device = None, device
        byte_count = int(np.prod(self.shape))*4
        if device == "cuda":
            free, _ = torch.cuda.mem_get_info()
            # Batched row gathering, gradients and optimizer workspace need
            # headroom, particularly on the 16-GB V100 nodes.
            if byte_count <= free-2*1024**3:
                try:
                    self.tensor = torch.empty(self.shape, device=device, dtype=torch.float32)
                    for lo in range(0, self.shape[0], 32768):
                        self.tensor[lo:lo+32768].copy_(torch.from_numpy(np.asarray(self.host[lo:lo+32768])))
                except torch.cuda.OutOfMemoryError:
                    self.tensor = None
                    torch.cuda.empty_cache()
        progress({"phase": "neural_cache_ready", "sample": label, "rows": self.shape[0],
                  "GiB": byte_count/1024**3, "location": "cuda" if self.tensor is not None else "local_ssd"})

    def training_batch(self, order, lo, hi):
        import torch
        indices = np.ascontiguousarray(order[:, lo:hi])
        if self.tensor is not None:
            return self.tensor[torch.from_numpy(indices).to(self.device)]
        return torch.from_numpy(np.asarray(self.host[indices])).to(self.device)

    def shared_batch(self, lo, hi, members):
        import torch
        values = (self.tensor[lo:hi] if self.tensor is not None else
                  torch.from_numpy(np.asarray(self.host[lo:hi])).to(self.device))
        return values.unsqueeze(0).expand(members, -1, -1)

    def close(self):
        self.tensor = None
        self.host._mmap.close()


def portable_member(net, probe):
    """The original post-ReLU BatchNorm folding and independent replay check."""
    import torch
    layers, affine = list(net.children()), []
    for k in range(0, len(layers), 3):
        layer = layers[k]
        w, b = layer.weight.detach().T, layer.bias.detach()
        if k:
            bn = layers[k-1]
            scale = bn.weight.detach()/torch.sqrt(bn.running_var+bn.eps)
            shift = bn.bias.detach()-bn.running_mean*scale
            b = b+shift@w
            w = scale[:, None]*w
        affine.append((w.numpy().copy(), b.numpy().copy()))
    with torch.no_grad():
        expected = net(torch.from_numpy(np.array(probe, dtype="float32", copy=True))).numpy().ravel()
    np.testing.assert_allclose(NeuralEnsemble([affine], []).predict(probe), expected,
                               rtol=2e-5, atol=2e-6)
    return affine


def train_parallel_ensemble(name, parameters, xt, yt, xv, yv, seed, device,
                           *, progress=lambda _: None):
    """Run original-shaped independent networks on separate CUDA streams."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    import threading
    import torch
    from torch import nn
    from threadpoolctl import threadpool_limits
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested neural device is unavailable.")
    yt, yv = np.asarray(yt, dtype="float32"), np.asarray(yv, dtype="float32")
    count, batch_size = 10, min(len(yt), 10000)
    if batch_size < 2:
        raise ValueError("BatchNorm requires at least two training observations.")
    width = [xt.shape[1], *HIDDEN[:int(name[2:])]]
    models = []
    # CPU initialization is sequential: torch.manual_seed is global. Training
    # contains no random Torch operation; each member has its own NumPy stream.
    for member in range(count):
        torch.manual_seed(seed+member)
        layers = []
        for left, right in zip(width, width[1:]):
            layers.extend((nn.Linear(left, right), nn.ReLU(), nn.BatchNorm1d(right)))
        layers.append(nn.Linear(width[-1], 1))
        models.append(nn.Sequential(*layers))
    target = torch.from_numpy(yt.copy()).to(device)
    ready = None
    if device == "cuda":
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())
    workers = min(4, torch.get_num_threads()) if device == "cuda" else 1
    output_lock = threading.Lock()
    def emit(value):
        with output_lock:
            progress(value)
    def fit_member(member):
        generator = np.random.default_rng(seed+member)
        stream = torch.cuda.Stream() if device == "cuda" else None
        context = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with context:
            if stream is not None:
                stream.wait_event(ready)
            net = models[member].to(device)
            optimizer = torch.optim.Adam(net.parameters(), lr=parameters["learning_rate"])
            best, best_state, stale, best_epoch = math.inf, None, 0, None
            losses = []
            for epoch in range(1, 101):
                started = time.monotonic()
                net.train()
                order = generator.permutation(len(yt))
                starts = list(range(0, len(yt), batch_size))
                if len(starts) > 1 and len(yt)-starts[-1] == 1:
                    starts.pop()
                for lo, hi in zip(starts, starts[1:]+[len(yt)]):
                    xb = xt.training_batch(order[None, :], lo, hi)[0]
                    index = torch.from_numpy(np.ascontiguousarray(order[lo:hi])).to(device)
                    prediction = net(xb).flatten()
                    loss = (prediction-target[index]).square().mean()
                    loss += parameters["l1"]*sum(layer.weight.abs().sum() for layer in net
                                                 if isinstance(layer, nn.Linear))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                net.eval()
                val_sse = 0.0
                with torch.no_grad():
                    for lo in range(0, len(yv), batch_size):
                        xb = xv.shared_batch(lo, lo+batch_size, 1)[0]
                        err = net(xb).flatten().cpu().numpy()-yv[lo:lo+batch_size]
                        val_sse += float(err.astype(float)@err)
                losses.append(val_sse/len(yv))
                if val_sse < best:
                    best, stale = val_sse, 0
                    best_state, best_epoch = copy.deepcopy(net.state_dict()), epoch
                else:
                    stale += 1
                if epoch == 1 or epoch % 5 == 0 or stale >= 5:
                    emit({"phase": "neural_member_epoch", "model": name, "parameters": parameters,
                          "member": member, "seed": seed+member, "epoch": epoch,
                          "seconds": time.monotonic()-started, "member_finished": stale >= 5})
                if stale >= 5:
                    break
            if best_state is None:
                raise FloatingPointError("Nonfinite neural validation loss")
            net.load_state_dict(best_state)
            net.cpu().eval()
            affine = portable_member(net, np.asarray(xv.host[:32]))
            return affine, {"seed": seed+member, "selected_epoch": best_epoch, "validation_mse": losses}
    # GPU kernels overlap across independent streams; CPU validation work is
    # bounded instead of starting four BLAS teams for every member thread.
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fit_member, range(count)))
    return NeuralEnsemble([x[0] for x in results], [x[1] for x in results])


def verify_cuda_backend(progress=lambda _: None):
    """Check the actual GPU backend once per hardware/wheel/source identity.

A failed numerical equivalence check selects the original sequential trainer
with the unchanged cached float32 inputs. It never reduces the grid or changes
the stopping criterion, and its fallback is reported explicitly.
"""
    import torch
    if not torch.cuda.is_available():
        raise ValueError("The formal neural runner requires actual CUDA.")
    root = Path(__file__).resolve().parents[2]
    identity = {"gpu_name": torch.cuda.get_device_name(0), "torch": torch.__version__,
                "cuda": torch.version.cuda, "source_sha256": file_sha256(__file__)}
    directory = root/"_output/neural_backend_probes"/signature(identity)[:24]
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        guard = submission_lock(directory/"probe.lock")
        try:
            guard.__enter__()
            break
        except RuntimeError:
            progress({"phase": "neural_backend_probe_wait", **identity})
            time.sleep(5)
    try:
        complete = directory/"complete.json"
        if complete.exists():
            result = json.loads(complete.read_text())
            if result["identity"] != identity:
                raise ValueError("GPU backend probe identity changed.")
            progress({"phase": "neural_backend_probe_reused", **result})
            return result["parallel_accepted"]
        result = {"identity": identity, "synthetic_only": True, "parallel_accepted": True}
        rng = np.random.default_rng(21)
        xt, xv = rng.normal(size=(80, 4)).astype("float32"), rng.normal(size=(45, 4)).astype("float32")
        yt = (.1*xt[:, 0]+rng.normal(0, .02, len(xt))).astype("float32")
        yv = (.1*xv[:, 0]+rng.normal(0, .02, len(xv))).astype("float32")
        try:
            with tempfile.TemporaryDirectory(prefix="p12_cuda_probe_") as temp:
                train, validation = CachedFeatures(xt, temp, "train", "cuda"), CachedFeatures(xv, temp, "val", "cuda")
                try:
                    for name in ["NN1", "NN5"]:
                        parameters = {"l1": 1e-4, "learning_rate": .01}
                        actual = train_parallel_ensemble(name, parameters, train, yt, validation, yv, 42, "cuda")
                        reference = train_network(name, parameters, xt, yt, xv, yv, 42, "strict", False, "cuda")
                        np.testing.assert_allclose(actual.predict(xv), reference.predict(xv), rtol=2e-5, atol=2e-6)
                        if [h["selected_epoch"] for h in actual.histories] != [h["selected_epoch"] for h in reference.histories]:
                            raise AssertionError("Parallel CUDA early-stopping epochs differ on the numerical fixture.")
                finally:
                    train.close()
                    validation.close()
        except (RuntimeError, AssertionError, NotImplementedError) as error:
            result["parallel_accepted"] = False
            result["fallback_reason"] = f"{type(error).__name__}: {error}"
        write_new(complete, result)
        progress({"phase": "neural_backend_probe_completed", **result})
        return result["parallel_accepted"]
    finally:
        guard.__exit__(None, None, None)


def fit_cached_neural(name, xt, yt, xv, yv, protocol, *, seed, device,
                       directory, identity, progress=lambda _: None):
    import torch
    if (protocol["neural_ensemble_members"] != 10 or protocol["neural_epochs"] != 100
            or protocol["neural_batch_size"] != 10000 or protocol["neural_patience"] != 5):
        raise ValueError("Full ten-member, 100-epoch, original-batch neural protocol required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parallel = verify_cuda_backend(progress) if device == "cuda" else True
    execution = "independent_cuda_stream_members" if parallel else "original_serial_members_cached_inputs"
    scale = ScaleState.fit(xt, min(846, xt.shape[1]))
    checkpoint = Path(directory)
    checkpoint.mkdir(parents=True, exist_ok=True)
    write_immutable(checkpoint/"scope.json", identity)
    scratch = os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR")
    if scratch and not Path(scratch).is_dir():
        scratch = None
    best, best_parameters, best_mse, scores = None, None, math.inf, []
    with tempfile.TemporaryDirectory(prefix="p12_neural_", dir=scratch) as temp:
        cache_device = device if parallel else "cpu"
        train = CachedFeatures(scale.transform(xt), temp, "train", cache_device, progress)
        validation = CachedFeatures(scale.transform(xv), temp, "validation", cache_device, progress)
        try:
            for parameters in candidate_grid(name):
                key = signature({"parameters": parameters, "seed": seed, "execution": execution})[:24]
                receipts = sorted(checkpoint.glob(f"candidate_{key}_*.json"))
                if len(receipts) > 1:
                    raise ValueError("Competing completed neural candidate checkpoints require review.")
                if receipts:
                    receipt = json.loads(receipts[0].read_text())
                    filename = receipt["file"]
                    if Path(filename).name != filename or file_sha256(checkpoint/filename) != receipt["sha256"]:
                        raise ValueError("Completed neural candidate checkpoint changed.")
                    with (checkpoint/filename).open("rb") as stream:
                        estimator = pickle.load(stream)
                    progress({"phase": "neural_candidate_reused", "parameters": parameters})
                else:
                    if parallel:
                        estimator = train_parallel_ensemble(name, parameters, train, yt, validation, yv,
                            seed, device, progress=progress)
                    else:
                        estimator = train_network(name, parameters, train.host, np.asarray(yt, dtype="float32"),
                            validation.host, np.asarray(yv, dtype="float32"), seed, "strict", False, device)
                    token = uuid.uuid4().hex
                    path = checkpoint/f"ensemble_{key}_{token}.pkl"
                    with path.open("xb") as stream:
                        pickle.dump(estimator, stream, protocol=pickle.HIGHEST_PROTOCOL)
                    write_new(checkpoint/f"candidate_{key}_{token}.json", {
                        "parameters": parameters, "file": path.name, "sha256": file_sha256(path)})
                if (len(estimator.members) != 10 or len(estimator.histories) != 10
                        or [r["seed"] for r in estimator.histories] != list(range(seed, seed+10))):
                    raise ValueError("A completed neural candidate must retain all ten original seeds.")
                # Preserve the original portable CPU ensemble scoring, including
                # its float64 mean and original validation (not test) targets.
                prediction = np.concatenate([estimator.predict(validation.host[lo:lo+8192])
                                             for lo in range(0, len(yv), 8192)])
                mse = float(np.mean((prediction.astype(float)-np.asarray(yv, dtype=float))**2))
                if not np.isfinite(mse):
                    raise FloatingPointError("Nonfinite neural validation score.")
                record = {"parameters": parameters, "validation_mse": mse, "ensemble_members": 10}
                scores.append(record)
                progress({"phase": "neural_candidate_completed", "model": name, **record})
                if mse < best_mse:
                    best, best_parameters, best_mse = estimator, parameters, mse
        finally:
            train.close()
            validation.close()
    return ForecastFit(best, scale=scale), {"model": name, "selected_parameters": best_parameters,
        "validation_mse": best_mse, "candidates": scores, "train_rows": len(yt), "validation_rows": len(yv),
        "test_data_used_for_selection": False, "validation_refitted_into_training": False,
        "neural_ensemble_members": 10, "independent_seeds_and_early_stopping": True,
        "execution": execution,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU numerical fixture"}
