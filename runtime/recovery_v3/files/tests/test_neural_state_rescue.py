"""Independent training, exact state replay and bounded rescue resources."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gkx import neural_state_rescue as rescue
from gkx.deadline_neural import portable_member
from gkx.nonlinear_models import candidate_grid, train_network


@pytest.fixture(autouse=True)
def one_torch_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def data():
    rng = np.random.default_rng(31)
    xt = rng.normal(size=(53, 4)).astype("float32")
    xv = rng.normal(size=(29, 4)).astype("float32")
    yt = (.05*xt[:, 0]+.01*rng.normal(size=len(xt))).astype("float32")
    yv = (.05*xv[:, 0]+.01*rng.normal(size=len(xv))).astype("float32")
    return xt, yt, xv, yv


@pytest.mark.parametrize("name", [f"NN{k}" for k in range(1, 6)])
@pytest.mark.parametrize("rate", [.001, .01])
def test_same_original_training_and_member_stops(tmp_path, name, rate):
    xt, yt, xv, yv = data()
    parameters = {"l1": 1e-4, "learning_rate": rate}
    budget = rescue.GpuCacheBudget(0)
    train = rescue.BudgetedFeatures(xt, tmp_path, "train", "cpu", budget)
    validation = rescue.BudgetedFeatures(xv, tmp_path, "val", "cpu", budget)
    try:
        actual = rescue.train_state_ensemble(name, parameters, train, yt, validation, yv, 91, "cpu")
        reference = train_network(name, parameters, xt, yt, xv, yv, 91, "strict", False, "cpu")
        assert len(actual.members) == 10
        assert [r["seed"] for r in actual.histories] == list(range(91, 101))
        for left, right in zip(actual.histories, reference.histories):
            assert left["selected_epoch"] == right["selected_epoch"]
            np.testing.assert_array_equal(left["validation_mse"], right["validation_mse"])
        np.testing.assert_allclose(actual.predict(xv), reference.predict(xv), rtol=2e-5, atol=2e-6)
        restored = pickle.loads(pickle.dumps(actual))
        np.testing.assert_array_equal(actual.predict(xv), restored.predict(xv))
        assert "_cpu_models" not in restored.__getstate__()
    finally:
        train.close()
        validation.close()


def test_unfolded_replay_survives_ill_conditioned_bn_that_fold_rejects():
    torch.manual_seed(21)
    net = rescue._network("NN5", 4).eval()
    with torch.no_grad():
        net[-4].weight.zero_()
        net[-4].bias.copy_(torch.tensor([.25, .5]))
        net[-2].running_mean.fill_(-10000.)
        net[-2].running_var.fill_(1e-8)
        net[-2].weight.fill_(1.)
        net[-2].bias.zero_()
        net[-1].weight.copy_(torch.tensor([[1., -1.]]))
        net[-1].bias.zero_()
    probe = np.random.default_rng(42).normal(size=(32, 4)).astype("float32")
    with pytest.raises(AssertionError):
        portable_member(net, probe)
    state = rescue.export_state(net, "NN5", 4, probe)
    ensemble = pickle.loads(pickle.dumps(rescue.StateNeuralEnsemble([state], [], "NN5", 4)))
    with torch.no_grad():
        expected = net(torch.from_numpy(probe)).numpy().ravel()
    np.testing.assert_array_equal(ensemble.predict_member(0, probe), expected)


def test_combined_gpu_cache_budget_is_not_per_array():
    limit = rescue.gpu_cache_limit(15*rescue.GIB)
    assert limit == 15*rescue.GIB//2
    assert rescue.gpu_cache_limit(80*rescue.GIB) == 8*rescue.GIB
    budget = rescue.GpuCacheBudget(limit)
    assert budget.reserve(4*rescue.GIB)
    assert not budget.reserve(4*rescue.GIB)
    assert budget.used == 4*rescue.GIB
    budget.release(4*rescue.GIB)
    assert budget.reserve(7*rescue.GIB)


def test_full_grid_checkpoint_reuse_and_clean_scratch(tmp_path, monkeypatch):
    xt, yt, xv, yv = data()
    monkeypatch.setattr(rescue, "_cache_root", lambda _: tmp_path)
    protocol = {"neural_ensemble_members": 10, "neural_epochs": 100,
                "neural_batch_size": 10000, "neural_patience": 5}
    directory = tmp_path/"checkpoints"
    events = []
    fitted, selection = rescue.fit_state_neural("NN2", xt, yt, xv, yv, protocol,
        seed=98, device="cpu", directory=directory, identity={"fixture": "full"}, progress=events.append)
    assert [r["parameters"] for r in selection["candidates"]] == candidate_grid("NN2")
    assert all(r["ensemble_members"] == 10 for r in selection["candidates"])
    assert selection["unfolded_state_replay_verified"] is True
    assert selection["batchnorm_folded"] is False
    assert selection["independent_seeds_and_early_stopping"] is True
    assert len(list(directory.glob("candidate_*.json"))) == 10
    assert not list(tmp_path.glob("p12_state_neural_*"))
    expected = fitted.predict(xv)
    monkeypatch.setattr(rescue, "train_state_ensemble", lambda *a, **k: pytest.fail("Completed grid was retrained"))
    events.clear()
    restored, reused = rescue.fit_state_neural("NN2", xt, yt, xv, yv, protocol,
        seed=98, device="cpu", directory=directory, identity={"fixture": "full"}, progress=events.append)
    assert sum(e["phase"] == "neural_state_candidate_reused" for e in events) == 10
    assert selection["selected_parameters"] == reused["selected_parameters"]
    np.testing.assert_array_equal(expected, restored.predict(xv))
    assert not list(tmp_path.glob("p12_state_neural_*"))


def test_second_cache_constructor_failure_closes_first(tmp_path, monkeypatch):
    xt, yt, xv, yv = data()
    monkeypatch.setattr(rescue, "_cache_root", lambda _: tmp_path)
    actual = rescue.BudgetedFeatures
    created = []
    def constructor(values, directory, label, *args):
        if label == "validation":
            raise OSError("synthetic disk full")
        cache = actual(values, directory, label, *args)
        created.append(cache)
        return cache
    monkeypatch.setattr(rescue, "BudgetedFeatures", constructor)
    protocol = {"neural_ensemble_members": 10, "neural_epochs": 100,
                "neural_batch_size": 10000, "neural_patience": 5}
    with pytest.raises(OSError, match="synthetic disk full"):
        rescue.fit_state_neural("NN1", xt, yt, xv, yv, protocol, seed=1, device="cpu",
            directory=tmp_path/"checkpoints", identity={"fixture": "cleanup"})
    assert len(created) == 1 and created[0].host is None
    assert not list(tmp_path.glob("p12_state_neural_*"))


def test_module_import_does_not_import_torch():
    result = subprocess.run([sys.executable, "-c",
        "import sys; import gkx.neural_state_rescue; assert 'torch' not in sys.modules"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
