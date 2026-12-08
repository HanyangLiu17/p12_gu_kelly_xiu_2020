"""Interruption must preserve the APG path, candidate grid and original tolerance."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.fast_huber_runs import fit_huber_candidates
from gkx.glm_checkpointing import CheckpointStore, array_digest, fit_huber_resumable, training_moments
from gkx.glm_checkpoint_runs import fit_glm_candidates
from gkx.huber_cached import HuberMoments, fit_huber_cached


class InterruptedFixture(Exception):
    pass


class GlmCheckpointTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(131)
        x = rng.normal(size=(300, 8))
        x[:, 7] = x[:, 0]+.01*x[:, 1]
        y = x[:, 0]*.08+rng.normal(0, .07, len(x))
        y[:3] += 2
        directory = ROOT/"_output/verification"/("glm_checkpoint_fixture_"+uuid.uuid4().hex)
        store = CheckpointStore(directory, {"fixture_only": True, "x": array_digest(x), "y": array_digest(y)})
        options = {"lam": .001, "groups": np.repeat(np.arange(4), 2), "max_iter": 5000,
                   "tolerance": 1e-7, "checkpoint_every": 7}
        return x, y, store, options

    def test_checkpointed_steps_equal_the_frozen_optimizer(self):
        x, y, store, options = self.fixture()
        with threadpool_limits(limits=1):
            original = fit_huber_cached(HuberMoments(x, y, .2), **{k: v for k, v in options.items() if k != "checkpoint_every"})
            actual = fit_huber_resumable(training_moments(x, y, .2, store), store, **options)
        np.testing.assert_array_equal(actual.coef, original.coef)
        self.assertEqual(actual.iterations, original.iterations)
        self.assertEqual(actual.objective, original.objective)
        self.assertEqual(actual.stationarity, original.stationarity)

    def test_mid_iteration_resume_restores_momentum_and_screening_state(self):
        x, y, store, options = self.fixture()
        def progress(value):
            if value.get("phase") == "huber_checkpoint_saved" and value["iterations"] == 14:
                raise InterruptedFixture()
        with threadpool_limits(limits=1):
            original = fit_huber_cached(HuberMoments(x, y, .2), **{k: v for k, v in options.items() if k != "checkpoint_every"})
            with self.assertRaises(InterruptedFixture):
                fit_huber_resumable(training_moments(x, y, .2, store), store, progress=progress, **options)
            events = []
            resumed = fit_huber_resumable(training_moments(x, y, .2, store), store, progress=events.append, **options)
        np.testing.assert_array_equal(resumed.coef, original.coef)
        self.assertEqual(resumed.iterations, original.iterations)
        self.assertEqual(resumed.stationarity, original.stationarity)
        self.assertTrue(any(value.get("phase") == "huber_iterations_resumed" and value["iterations"] == 14 for value in events))

    def test_completed_candidate_reuse_still_checks_full_rows(self):
        x, y, store, options = self.fixture()
        with threadpool_limits(limits=1):
            fit = fit_huber_resumable(training_moments(x, y, .2, store), store, **options)
            engine = training_moments(x, y, .2, store)
            with patch.object(engine, "value_gradient", side_effect=AssertionError("candidate must not be refitted")):
                reused = fit_huber_resumable(engine, store, **options)
        np.testing.assert_array_equal(reused.coef, fit.coef)
        with patch("gkx.glm_checkpointing.huber_value_gradient", return_value=(np.nan, np.full(x.shape[1], np.nan))):
            with self.assertRaisesRegex(ValueError, "full-row convergence certificate"):
                fit_huber_resumable(training_moments(x, y, .2, store), store, **options)
        receipts = [(path, json.loads(path.read_text(encoding="utf-8")))
                    for path in store.directory.glob("candidate_*/receipt_*.json")]
        path, receipt = next((path, value) for path, value in receipts if value["complete"])
        artifact = path.parent/receipt["file"]
        with artifact.open("ab") as stream:
            stream.write(b"modified fixture")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            fit_huber_resumable(training_moments(x, y, .2, store), store, **options)

    def test_checkpointing_cannot_reset_an_exhausted_iteration_budget(self):
        x, y, store, options = self.fixture()
        options.update(max_iter=1, tolerance=1e-16)
        with threadpool_limits(limits=1):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "did not converge in 1 iterations"):
                    fit_huber_resumable(training_moments(x, y, .2, store), store, **options)

    def test_uncommitted_files_and_partial_receipts_cannot_be_resumed(self):
        _, _, store, _ = self.fixture()
        slot = store.directory/"uncommitted_fixture"
        slot.mkdir()
        (slot/"state_incomplete.npz").write_bytes(b"not a committed checkpoint")
        (slot/"receipt_partial.json").write_text("{", encoding="utf-8")
        self.assertIsNone(store.load(slot.name))

    def test_resumed_candidate_grid_matches_uninterrupted_selection_and_predictions(self):
        rng = np.random.default_rng(129)
        xt, xv = rng.normal(size=(160, 3)).astype("float32"), rng.normal(size=(90, 3)).astype("float32")
        yt, yv = .04*xt[:, 0]+rng.normal(0, .08, 160), .04*xv[:, 0]+rng.normal(0, .08, 90)
        yt[:3] += 1
        protocol = json.loads((ROOT/"config/estimation_protocol.json").read_text(encoding="utf-8"))
        root = ROOT/"_output/verification"/("glm_grid_checkpoint_fixture_"+uuid.uuid4().hex)
        store = CheckpointStore(root, {"fixture_only": True, "x": array_digest(xt), "y": array_digest(yt)})
        completed = []
        def progress(value):
            if value.get("model") == "GLM+H":
                completed.append(value)
                if len(completed) == 2:
                    raise InterruptedFixture()
        with threadpool_limits(limits=1):
            reference, expected = fit_huber_candidates("GLM+H", xt, yt, xv, yv, protocol)
            with self.assertRaises(InterruptedFixture):
                fit_glm_candidates(xt, yt, xv, yv, protocol, store, progress)
            events = []
            actual, selection = fit_glm_candidates(xt, yt, xv, yv, protocol, store, events.append)
        self.assertEqual(selection["selected_parameters"], expected["selected_parameters"])
        self.assertEqual(selection["candidates"], expected["candidates"])
        np.testing.assert_array_equal(actual.predict(xv), reference.predict(xv))
        self.assertEqual(sum(value.get("phase") == "huber_candidate_reused" for value in events), 2)


if __name__ == "__main__":
    unittest.main()
