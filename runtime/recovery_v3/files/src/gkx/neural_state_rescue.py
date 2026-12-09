"""Unfolded neural checkpoints and bounded, reusable CUDA workspaces.

Torch is deliberately imported lazily. Completed forecasts and the serialized
NumPy state dictionaries can be inspected by the CPU-only evaluation process.
Training retains the original independent networks, seeds, minibatches, loss,
Adam optimizer and stopping rule. Batch normalization is never folded.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import pickle
import queue
import shutil
import tempfile
import threading
import time
import uuid

import numpy as np
from threadpoolctl import threadpool_limits

from .annual_models import ForecastFit, ScaleState
from .artifacts import file_sha256, signature
from .direct_runs import write_immutable
from .nonlinear_models import HIDDEN, candidate_grid
from .slurm_submission import submission_lock, write_new

GIB = 1024**3
STATE_FORMAT = "unfolded_torch_cpu_state_v1"


def gpu_cache_limit(free_bytes):
    """One combined budget for train and validation, not one budget per array."""
    return max(0, min(8*GIB, int(free_bytes)//2))


class GpuCacheBudget:
    def __init__(self, limit):
        self.limit, self.used = int(limit), 0

    def reserve(self, size):
        size = int(size)
        if size < 0 or self.used+size > self.limit:
            return False
        self.used += size
        return True

    def release(self, size):
        self.used -= int(size)
        if self.used < 0:
            raise ValueError("GPU cache accounting underflow")


def _network(name, input_features, state=None):
    import torch
    from torch import nn
    width = [input_features, *HIDDEN[:int(name[2:])]]
    layers = []
    for left, right in zip(width, width[1:]):
        layers.extend((nn.Linear(left, right), nn.ReLU(), nn.BatchNorm1d(right)))
    layers.append(nn.Linear(width[-1], 1))
    net = nn.Sequential(*layers)
    if state is not None:
        net.load_state_dict({key: torch.from_numpy(np.array(value, copy=True))
                             for key, value in state.items()}, strict=True)
    return net


@dataclass
class StateNeuralEnsemble:
    """NumPy-only serialized states; prediction replays original CPU Torch ops."""
    members: list
    histories: list
    name: str
    input_features: int

    def __getstate__(self):
        return {"members": self.members, "histories": self.histories,
                "name": self.name, "input_features": self.input_features}

    def __setstate__(self, value):
        self.__dict__.update(value)

    def _models(self):
        models = getattr(self, "_cpu_models", None)
        if models is None:
            models = [_network(self.name, self.input_features, state).eval()
                      for state in self.members]
            self._cpu_models = models
        return models

    def predict_member(self, member, values):
        import torch
        values = np.array(values, dtype="float32", copy=True, order="C")
        with torch.no_grad():
            return self._models()[member](torch.from_numpy(values)).numpy().ravel().copy()

    def predict(self, values):
        import torch
        values = np.array(values, dtype="float32", copy=True, order="C")
        if values.ndim != 2 or values.shape[1] != self.input_features or not self.members:
            raise ValueError("Invalid unfolded neural prediction design")
        result = np.zeros(len(values), dtype="float64")
        with torch.no_grad():
            tensor = torch.from_numpy(values)
            for model in self._models():
                result += model(tensor).numpy().ravel()
        return result/len(self.members)


def export_state(net, name, input_features, probe):
    """Require exact replay after serialization using the same CPU batch shape."""
    import torch
    net = net.cpu().eval()
    state = {key: value.detach().cpu().numpy().copy()
             for key, value in net.state_dict().items()}
    probe = np.array(probe, dtype="float32", copy=True, order="C")
    with torch.no_grad():
        expected = net(torch.from_numpy(probe)).numpy().ravel().copy()
    restored = pickle.loads(pickle.dumps(StateNeuralEnsemble([state], [], name, input_features),
                                        protocol=pickle.HIGHEST_PROTOCOL))
    np.testing.assert_array_equal(restored.predict_member(0, probe), expected)
    return state


class BudgetedFeatures:
    def __init__(self, values, directory, label, device, budget, progress=lambda _: None):
        import torch
        self.shape, self.device, self.budget = values.shape, device, budget
        self.tensor, self.host, self.reserved = None, None, 0
        try:
            self.host = np.lib.format.open_memmap(Path(directory)/(label+".npy"), mode="w+",
                dtype="float32", shape=self.shape)
            for lo in range(0, self.shape[0], 32768):
                self.host[lo:lo+32768] = values[lo:lo+32768]
            self.host.flush()
            size = int(np.prod(self.shape))*4
            if device == "cuda" and budget.reserve(size):
                self.reserved = size
                try:
                    self.tensor = torch.empty(self.shape, dtype=torch.float32, device=device)
                    for lo in range(0, self.shape[0], 32768):
                        self.tensor[lo:lo+32768].copy_(torch.from_numpy(np.asarray(self.host[lo:lo+32768])))
                except torch.cuda.OutOfMemoryError:
                    self.tensor = None
                    budget.release(self.reserved)
                    self.reserved = 0
                    gc.collect()
                    torch.cuda.empty_cache()
            progress({"phase": "neural_state_cache_ready", "sample": label, "rows": self.shape[0],
                      "GiB": size/GIB, "location": "cuda" if self.tensor is not None else "disk",
                      "gpu_cache_used_GiB": budget.used/GIB, "gpu_cache_limit_GiB": budget.limit/GIB})
        except BaseException:
            self.close()
            raise

    def training_batch(self, order, lo, hi):
        import torch
        indices = np.ascontiguousarray(order[:, lo:hi])
        if self.tensor is not None:
            return self.tensor[torch.from_numpy(indices).to(self.device)]
        return torch.from_numpy(np.asarray(self.host[indices])).to(self.device)

    def shared_batch(self, lo, hi):
        import torch
        if self.tensor is not None:
            return self.tensor[lo:hi]
        return torch.from_numpy(np.asarray(self.host[lo:hi])).to(self.device)

    def close(self):
        self.tensor = None
        if self.reserved:
            self.budget.release(self.reserved)
            self.reserved = 0
        if self.host is not None:
            self.host._mmap.close()
            self.host = None


class TrainingResources:
    """Reuse the same worker threads and CUDA streams across every candidate."""
    def __init__(self, device, workers=None):
        import torch
        self.device = device
        self.workers = (min(4, torch.get_num_threads()) if device == "cuda" else 1) if workers is None else workers
        if not 1 <= self.workers <= 4:
            raise ValueError("Use one to four independent member workers")
        self.streams = [torch.cuda.Stream() for _ in range(self.workers)] if device == "cuda" else []
        self.available = queue.Queue()
        for stream in self.streams:
            self.available.put(stream)
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=self.workers, initializer=self._initialize)

    def _initialize(self):
        self.local.stream = self.available.get() if self.device == "cuda" else None

    def map(self, function, members):
        return list(self.pool.map(function, members))

    def close(self):
        self.pool.shutdown(wait=True)
        for stream in self.streams:
            stream.synchronize()
        self.streams.clear()


def train_state_ensemble(name, parameters, xt, yt, xv, yv, seed, device,
                         *, resources=None, progress=lambda _: None):
    import torch
    from torch import nn
    yt, yv = np.asarray(yt, dtype="float32"), np.asarray(yv, dtype="float32")
    batch_size = min(len(yt), 10000)
    if batch_size < 2:
        raise ValueError("BatchNorm requires two training observations")
    models = []
    for member in range(10):
        torch.manual_seed(seed+member)
        models.append(_network(name, xt.shape[1]))
    target = torch.from_numpy(yt.copy()).to(device)
    ready = None
    if device == "cuda":
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())
    own_resources = resources is None
    resources = TrainingResources(device) if own_resources else resources
    output_lock = threading.Lock()

    def fit_member(member):
        stream = resources.local.stream
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if stream is not None:
                stream.wait_event(ready)
            net = models[member].to(device)
            generator = np.random.default_rng(seed+member)
            optimizer = torch.optim.Adam(net.parameters(), lr=parameters["learning_rate"])
            best, best_state, stale, selected_epoch, losses = math.inf, None, 0, None, []
            for epoch in range(1, 101):
                started = time.monotonic()
                net.train()
                order = generator.permutation(len(yt))
                starts = list(range(0, len(yt), batch_size))
                if len(starts) > 1 and len(yt)-starts[-1] == 1:
                    starts.pop()
                for lo, hi in zip(starts, starts[1:]+[len(yt)]):
                    xb = xt.training_batch(order[None, :], lo, hi)[0]
                    indices = torch.from_numpy(np.ascontiguousarray(order[lo:hi])).to(device)
                    prediction = net(xb).flatten()
                    loss = (prediction-target[indices]).square().mean()
                    loss += parameters["l1"]*sum(layer.weight.abs().sum() for layer in net
                                                 if isinstance(layer, nn.Linear))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                net.eval()
                value = 0.0
                with torch.no_grad():
                    for lo in range(0, len(yv), batch_size):
                        error = net(xv.shared_batch(lo, lo+batch_size)).flatten().cpu().numpy()-yv[lo:lo+batch_size]
                        value += float(error.astype(float)@error)
                losses.append(value/len(yv))
                if value < best:
                    best, stale, selected_epoch = value, 0, epoch
                    best_state = copy.deepcopy(net.state_dict())
                else:
                    stale += 1
                if epoch == 1 or epoch % 5 == 0 or stale >= 5:
                    with output_lock:
                        progress({"phase": "neural_state_member_epoch", "model": name,
                            "parameters": parameters, "member": member, "seed": seed+member,
                            "epoch": epoch, "seconds": time.monotonic()-started, "member_finished": stale >= 5})
                if stale >= 5:
                    break
            if best_state is None:
                raise FloatingPointError("Nonfinite neural validation loss")
            net.load_state_dict(best_state)
            state = export_state(net, name, xt.shape[1], xv.host[:32])
            return state, {"seed": seed+member, "selected_epoch": selected_epoch, "validation_mse": losses}

    try:
        with threadpool_limits(limits=1):
            records = resources.map(fit_member, range(10))
        return StateNeuralEnsemble([r[0] for r in records], [r[1] for r in records], name, xt.shape[1])
    finally:
        if own_resources:
            resources.close()


def _clear_cuda(device):
    gc.collect()
    if device == "cuda":
        import torch
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cache_root(required_bytes):
    root = Path(__file__).resolve().parents[2]
    fallback = root/"_data/neural_rescue_tmp"
    fallback.mkdir(parents=True, exist_ok=True)
    local = os.environ.get("SLURM_TMPDIR")
    choices = ([Path(local)] if local and Path(local).is_dir() else [])+[fallback]
    for path in choices:
        if shutil.disk_usage(path).free >= required_bytes+2*GIB:
            return path
    raise OSError(f"Need {required_bytes/GIB:.2f} GiB plus 2 GiB free for neural caches; no suitable scratch root")


def verify_cuda_backend(progress=lambda _: None):
    import torch
    identity = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                "cuda": torch.version.cuda, "source_sha256": file_sha256(__file__), "format": STATE_FORMAT,
                "parallel_workers": min(4, torch.get_num_threads())}
    root = Path(__file__).resolve().parents[2]/"_output/neural_state_backend_probes"/signature(identity)[:24]
    root.mkdir(parents=True, exist_ok=True)
    while True:
        guard = submission_lock(root/"probe.lock")
        try:
            guard.__enter__()
            break
        except RuntimeError:
            progress({"phase": "neural_state_backend_probe_wait", **identity})
            time.sleep(5)
    try:
        complete = root/"complete.json"
        if complete.exists():
            record = json.loads(complete.read_text())
            if record["identity"] != identity:
                raise ValueError("Neural state CUDA probe identity changed")
            progress({"phase": "neural_state_backend_probe_reused", **record})
            return record["parallel_accepted"]
        record = {"identity": identity, "synthetic_only": True, "parallel_accepted": True}
        rng = np.random.default_rng(21)
        xt, xv = rng.normal(size=(32, 920)).astype("float32"), rng.normal(size=(16, 920)).astype("float32")
        yt, yv = (.03*xt[:, 0]).astype("float32"), (.03*xv[:, 0]).astype("float32")
        train = validation = parallel_resources = serial_resources = None
        try:
            with tempfile.TemporaryDirectory(prefix="p12_state_probe_", dir=_cache_root(200000)) as temp:
                budget = GpuCacheBudget(gpu_cache_limit(torch.cuda.mem_get_info()[0]))
                try:
                    train = BudgetedFeatures(xt, temp, "train", "cuda", budget)
                    validation = BudgetedFeatures(xv, temp, "validation", "cuda", budget)
                    parallel_resources, serial_resources = TrainingResources("cuda"), TrainingResources("cuda", workers=1)
                    for name in ["NN1", "NN5"]:
                        parameters = {"l1": 1e-4, "learning_rate": .01}
                        parallel = train_state_ensemble(name, parameters, train, yt, validation, yv, 42,
                                                       "cuda", resources=parallel_resources)
                        serial = train_state_ensemble(name, parameters, train, yt, validation, yv, 42,
                                                     "cuda", resources=serial_resources)
                        for member in range(10):
                            np.testing.assert_allclose(parallel.predict_member(member, xv),
                                serial.predict_member(member, xv), rtol=2e-5, atol=2e-6)
                        np.testing.assert_allclose(parallel.predict(xv), serial.predict(xv), rtol=2e-5, atol=2e-6)
                        if [r["selected_epoch"] for r in parallel.histories] != [r["selected_epoch"] for r in serial.histories]:
                            raise AssertionError("Parallel and serial state-trainer stopping epochs differ")
                finally:
                    for resource in [parallel_resources, serial_resources]:
                        if resource is not None:
                            resource.close()
                    for cache in [train, validation]:
                        if cache is not None:
                            cache.close()
        except (RuntimeError, AssertionError, NotImplementedError) as error:
            record["parallel_accepted"] = False
            record["fallback_reason"] = f"{type(error).__name__}: {error}"
        _clear_cuda("cuda")
        write_new(complete, record)
        progress({"phase": "neural_state_backend_probe_completed", **record})
        return record["parallel_accepted"]
    finally:
        guard.__exit__(None, None, None)


def fit_state_neural(name, xt, yt, xv, yv, protocol, *, seed, device, directory,
                     identity, progress=lambda _: None):
    import torch
    required = {"neural_ensemble_members": 10, "neural_epochs": 100,
                "neural_batch_size": 10000, "neural_patience": 5}
    if any(protocol[k] != v for k, v in required.items()) or device not in {"cpu", "cuda"}:
        raise ValueError("The full original neural protocol and a supported device are required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parallel = verify_cuda_backend(progress) if device == "cuda" else True
    execution = ("unfolded_state_cpu_fixture" if device == "cpu" else
                 "unfolded_state_independent_cuda_streams" if parallel else "unfolded_state_serial_cuda")
    scale = ScaleState.fit(xt, min(846, xt.shape[1]))
    checkpoint = Path(directory)
    checkpoint.mkdir(parents=True, exist_ok=True)
    write_immutable(checkpoint/"scope.json", identity)
    needed = (len(yt)+len(yv))*xt.shape[1]*4+8192
    scratch = _cache_root(needed)
    budget = GpuCacheBudget(gpu_cache_limit(torch.cuda.mem_get_info()[0]) if device == "cuda" else 0)
    train = validation = resources = None
    scores, best, best_mse, best_parameters = [], None, math.inf, None
    with tempfile.TemporaryDirectory(prefix="p12_state_neural_", dir=scratch) as temp:
        try:
            train = BudgetedFeatures(scale.transform(xt), temp, "train", device, budget, progress)
            validation = BudgetedFeatures(scale.transform(xv), temp, "validation", device, budget, progress)
            resources = TrainingResources(device, workers=1 if not parallel else None)
            progress({"phase": "neural_state_resources_ready", "streams": len(resources.streams),
                      "workers": resources.workers, "scratch": str(scratch), "cache_GiB": needed/GIB})
            for parameters in candidate_grid(name):
                key = signature({"parameters": parameters, "seed": seed, "execution": execution,
                                 "format": STATE_FORMAT})[:24]
                receipts = sorted(checkpoint.glob(f"candidate_{key}_*.json"))
                if len(receipts) > 1:
                    raise ValueError("Competing completed state-neural candidate checkpoints")
                if receipts:
                    receipt = json.loads(receipts[0].read_text())
                    filename = receipt["file"]
                    if Path(filename).name != filename or file_sha256(checkpoint/filename) != receipt["sha256"]:
                        raise ValueError("State-neural candidate checkpoint changed")
                    with (checkpoint/filename).open("rb") as stream:
                        estimator = pickle.load(stream)
                    progress({"phase": "neural_state_candidate_reused", "parameters": parameters})
                else:
                    estimator = train_state_ensemble(name, parameters, train, yt, validation, yv,
                        seed, device, resources=resources, progress=progress)
                    token = uuid.uuid4().hex
                    path = checkpoint/f"ensemble_{key}_{token}.pkl"
                    with path.open("xb") as stream:
                        pickle.dump(estimator, stream, protocol=pickle.HIGHEST_PROTOCOL)
                    write_new(checkpoint/f"candidate_{key}_{token}.json", {
                        "parameters": parameters, "file": path.name, "sha256": file_sha256(path),
                        "format": STATE_FORMAT, "unfolded_state_replay_verified": True})
                if (not isinstance(estimator, StateNeuralEnsemble) or len(estimator.members) != 10
                        or len(estimator.histories) != 10 or [r["seed"] for r in estimator.histories] != list(range(seed, seed+10))):
                    raise ValueError("A full state-neural candidate needs all ten original members")
                prediction = np.concatenate([estimator.predict(validation.host[lo:lo+8192])
                                             for lo in range(0, len(yv), 8192)])
                mse = float(np.mean((prediction.astype(float)-np.asarray(yv, dtype=float))**2))
                if not np.isfinite(mse):
                    raise FloatingPointError("Nonfinite state-neural validation score")
                record = {"parameters": parameters, "validation_mse": mse, "ensemble_members": 10}
                scores.append(record)
                progress({"phase": "neural_state_candidate_completed", "model": name, **record})
                if mse < best_mse:
                    best, best_parameters, best_mse = estimator, parameters, mse
                _clear_cuda(device)
        finally:
            if resources is not None:
                resources.close()
            for cache in [train, validation]:
                if cache is not None:
                    cache.close()
            _clear_cuda(device)
    return ForecastFit(best, scale=scale), {"model": name, "selected_parameters": best_parameters,
        "validation_mse": best_mse, "candidates": scores, "train_rows": len(yt), "validation_rows": len(yv),
        "test_data_used_for_selection": False, "validation_refitted_into_training": False,
        "neural_ensemble_members": 10, "independent_seeds_and_early_stopping": True,
        "unfolded_state_replay_verified": True, "batchnorm_folded": False,
        "gpu_cache_limit_bytes": budget.limit, "cuda_streams_reused_across_candidates": True,
        "execution": execution, "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU numerical fixture"}
