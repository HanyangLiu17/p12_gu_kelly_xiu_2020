"""Build and load local kernels and test them on the training fold before use."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from filelock import FileLock


def ptr(array):
    return array.ctypes.data


def library(work):
    src = Path(__file__).with_name("kernels.cpp")
    compiler = shutil.which("c++")
    if not compiler:
        return None
    libpath = work / (
        "kernels-" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so"
    )
    work.mkdir(exist_ok=True, parents=True)
    with FileLock(str(libpath) + ".lock"):
        if not libpath.is_file():
            with TemporaryDirectory(dir=work) as temp:
                built = Path(temp) / "kernels.so"
                subprocess.run(
                    [
                        compiler,
                        "-O3",
                        "-ffp-contract=off",
                        "-std=c++17",
                        "-fPIC",
                        "-shared",
                        str(src),
                        "-o",
                        str(built),
                    ],
                    check=True,
                )
                os.replace(built, libpath)
    lib = ct.CDLL(str(libpath))
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    lib.spline.argtypes = [P, P, I, I, P]
    lib.spline.restype = None
    lib.splits.argtypes = [P, P, P, P, P, I, I, D, D, I, P, P]
    lib.splits.restype = None
    return lib


def spline(x, knots, baseline, lib):
    if (
        lib is None
        or x.ndim != 2
        or x.dtype != np.float32
        or knots.dtype != np.float32
        or knots.shape != (3, x.shape[1])
    ):
        return baseline(x, knots)
    x = np.ascontiguousarray(x)
    knots = np.ascontiguousarray(knots, dtype="f4")
    out = np.empty((len(x), 4 * x.shape[1]), dtype="f4")
    lib.spline(ptr(x), ptr(knots), len(x), x.shape[1], ptr(out))
    return out


def qualify_spline(x, baseline, lib):
    """Include array conversion in alternating, equal-input training-fold timings."""
    if lib is None or x.dtype != np.float32:
        return False, {}
    probe = x[:: max(1, len(x) // 1024)][:1024].copy(order="C")
    knots = np.quantile(probe, [0.25, 0.50, 0.75], axis=0).astype("f4")
    if not np.array_equal(baseline(probe, knots), spline(probe, knots, baseline, lib)):
        return False, {"identical": False}
    times = {"numpy": [], "cpp": []}
    operations = {"numpy": baseline, "cpp": lambda a, k: spline(a, k, baseline, lib)}
    for order in (("numpy", "cpp"), ("cpp", "numpy")) * 2:
        for label in order:
            start = perf_counter()
            operations[label](probe, knots)
            times[label].append(perf_counter() - start)
    elapsed = {key: median(samples) for key, samples in times.items()}
    return elapsed["cpp"] < elapsed["numpy"], {
        "identical": True,
        "median_seconds": elapsed,
    }


@contextmanager
def tree_backend(x, y, xv, seed, lib, budget, log):
    """Keep sklearn by default. A matching, faster fold pilot enables the optional C++ splitter."""
    import sklearn
    from presorted import SortedColumns
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.tree._classes import BaseDecisionTree

    if (
        lib is None
        or sklearn.__version__ != "1.5.2"
        or 2 * x.nbytes + 24 * len(x) > budget
    ):
        log("GBRT uses sklearn (version, compiler or presort budget)")
        yield "sklearn"
        return
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(x), min(4096, len(x)), replace=False))
    train, target = x[idx], y[idx]
    val = xv[np.sort(rng.choice(len(xv), min(2048, len(xv)), replace=False))]

    def context(data):
        cache = SortedColumns(data, lib)

        def fit(est, X, y, sample_weight=None, **kw):
            return cache.fit(est, X, y, sample_weight, **kw)

        return patch.object(BaseDecisionTree, "_fit", fit)

    def trial(use_native):
        begin = perf_counter()
        models = []
        with context(train) if use_native else nullcontext():
            for depth in (1, 2):
                models.append(
                    GradientBoostingRegressor(
                        loss="huber",
                        alpha=0.999,
                        random_state=seed,
                        max_depth=depth,
                        n_estimators=4,
                    ).fit(train, target)
                )
        return models, perf_counter() - begin

    reference, rt = trial(False)
    try:
        native, nt = trial(True)
    except (ValueError, MemoryError, RuntimeError, OSError) as exc:
        log(f"GBRT pilot selected sklearn: {exc}")
        yield "sklearn"
        return
    ok = all(
        np.allclose(a.predict(val), b.predict(val), rtol=1e-11, atol=1e-12)
        and all(
            np.array_equal(getattr(ta.tree_, k), getattr(tb.tree_, k))
            for ta, tb in zip(a.estimators_.ravel(), b.estimators_.ravel())
            for k in ("feature", "threshold", "children_left", "children_right")
        )
        for a, b in zip(reference, native)
    )
    log(
        f"GBRT training-fold pilot sklearn={rt:.3f}s cpp={nt:.3f}s identical_splits={ok}"
    )
    if ok and nt < rt:
        try:
            full = context(x)
        except (ValueError, MemoryError, RuntimeError, OSError) as exc:
            log(f"GBRT full presort unavailable, using sklearn: {exc}")
            yield "sklearn"
            return
        with full:
            yield "cpp-presorted"
    else:
        yield "sklearn"
