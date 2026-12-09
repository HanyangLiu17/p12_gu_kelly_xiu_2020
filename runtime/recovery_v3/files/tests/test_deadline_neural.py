"""Optional Torch 2.5.1 numerical checks; no empirical data or CUDA required."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.annual_models import ScaleState
from gkx.deadline_neural import CachedFeatures, train_parallel_ensemble, fit_cached_neural
from gkx.deadline_lineage import validate_selection
from gkx.nonlinear_models import train_network, fit_candidates


@pytest.fixture
def observations():
    rng = np.random.default_rng(21)
    xt, xv = rng.normal(size=(80, 4)).astype("float32"), rng.normal(size=(45, 4)).astype("float32")
    yt = (.1*xt[:, 0]+rng.normal(0, .02, len(xt))).astype("float32")
    yv = (.1*xv[:, 0]+rng.normal(0, .02, len(xv))).astype("float32")
    return xt, yt, xv, yv


@pytest.mark.parametrize("name", ["NN1", "NN2", "NN3", "NN4", "NN5"])
@pytest.mark.parametrize("rate", [.001, .01])
def test_batched_members_retain_original_seeds_predictions_and_early_stopping(tmp_path, observations, name, rate):
    xt, yt, xv, yv = observations
    torch.set_num_threads(1)
    parameters = {"l1": 1e-4, "learning_rate": rate}
    with threadpool_limits(limits=1):
        train, validation = CachedFeatures(xt, tmp_path, "train", "cpu"), CachedFeatures(xv, tmp_path, "val", "cpu")
        try:
            actual = train_parallel_ensemble(name, parameters, train, yt, validation, yv, 42, "cpu")
            expected = train_network(name, parameters, xt, yt, xv, yv, 42, "strict", False, "cpu")
        finally:
            train.close()
            validation.close()
    assert len(actual.members) == len(expected.members) == 10
    assert [r["seed"] for r in actual.histories] == list(range(42, 52))
    assert [r["selected_epoch"] for r in actual.histories] == [r["selected_epoch"] for r in expected.histories]
    np.testing.assert_allclose(actual.predict(xv), expected.predict(xv), rtol=2e-5, atol=2e-6)
    for a, b in zip(actual.histories, expected.histories):
        np.testing.assert_allclose(a["validation_mse"], b["validation_mse"], rtol=2e-5, atol=2e-6)


def test_cache_preserves_float32_scaling_and_shuffled_batch_values(tmp_path, observations):
    xt, yt, xv, yv = observations
    scale = ScaleState.fit(xt, 4)
    transformed = scale.transform(xt)
    cached = CachedFeatures(transformed, tmp_path, "cache", "cpu")
    try:
        np.testing.assert_array_equal(cached.host, transformed[:])
        order = np.stack([np.random.default_rng(s).permutation(len(xt)) for s in [1, 2, 3]])
        np.testing.assert_array_equal(cached.training_batch(order, 3, 11).numpy(), transformed[order[:, 3:11]])
    finally:
        cached.close()


def test_complete_neural_grid_and_candidate_resume_match_original(tmp_path, observations):
    xt, yt, xv, yv = observations
    torch.set_num_threads(1)
    protocol = json.loads((ROOT/"config/estimation_protocol.json").read_text())
    scale = ScaleState.fit(xt, 4)
    with threadpool_limits(limits=1):
        original, parameters, scores = fit_candidates("NN1", scale.transform(xt), yt,
            scale.transform(xv), yv, seed=42, threads=1, device="cpu")
        fitted, selection = fit_cached_neural("NN1", xt, yt, xv, yv, protocol, seed=42, device="cpu",
            directory=tmp_path, identity={"synthetic_fixture": True})
        events = []
        repeated, second = fit_cached_neural("NN1", xt, yt, xv, yv, protocol, seed=42, device="cpu",
            directory=tmp_path, identity={"synthetic_fixture": True}, progress=events.append)
    validate_selection("NN1", selection, protocol)
    assert selection["selected_parameters"] == parameters
    assert len(selection["candidates"]) == 10
    assert all(r["ensemble_members"] == 10 for r in selection["candidates"])
    assert sum(e["phase"] == "neural_candidate_reused" for e in events) == 10
    assert selection == second
    np.testing.assert_allclose(fitted.predict(xv), original.predict(scale.transform(xv)), rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(fitted.predict(xv), repeated.predict(xv))
    np.testing.assert_allclose([r["validation_mse"] for r in selection["candidates"]],
                               [r["validation_mse"] for r in scores], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("rows", [10001, 10002])
def test_real_batch_boundary_retains_original_predictions_exactly(tmp_path, rows):
    rng = np.random.default_rng(314)
    xt, xv = rng.normal(size=(rows, 2)).astype("float32"), rng.normal(size=(40, 2)).astype("float32")
    yt = (.1*xt[:, 0]+rng.normal(0, .03, rows)).astype("float32")
    yv = (.1*xv[:, 0]+rng.normal(0, .03, len(xv))).astype("float32")
    torch.set_num_threads(1)
    parameters = {"l1": 1e-3, "learning_rate": .01}
    with threadpool_limits(limits=1):
        train, validation = CachedFeatures(xt, tmp_path, "train", "cpu"), CachedFeatures(xv, tmp_path, "val", "cpu")
        try:
            actual = train_parallel_ensemble("NN1", parameters, train, yt, validation, yv, 42, "cpu")
            reference = train_network("NN1", parameters, xt, yt, xv, yv, 42, "strict", False, "cpu")
        finally:
            train.close()
            validation.close()
    np.testing.assert_array_equal(actual.predict(xv), reference.predict(xv))
    assert [h["selected_epoch"] for h in actual.histories] == [h["selected_epoch"] for h in reference.histories]
