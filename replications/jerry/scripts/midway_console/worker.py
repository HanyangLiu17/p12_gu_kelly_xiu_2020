"""Run a selected candidate grid through the existing scientific pipeline on a compute node."""

import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from catalog import manifest, read, sha
from filelock import FileLock
from workspace import OPS, RELEASE, atomic, identity


class Paused(Exception):
    pass


def verify_inputs(root, spec, snap, meta):
    # Share a verified digest across workers. Any inode/size/time change forces rehashing.
    cache = root.parents[3] / "verified" / spec["snapshot"]
    cache.parent.mkdir(exist_ok=True, parents=True)

    def stamps():
        out = {}
        for name in meta["sha256"]:
            stat = (snap / name).stat()
            out[name] = [
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            ]
        return out

    with FileLock(str(cache) + ".lock"):
        before = stamps()
        if cache.is_file() and read(cache) == before:
            return
        for name, expected in meta["sha256"].items():
            if sha(snap / name) != expected:
                raise ValueError(f"Snapshot digest mismatch: {name}")
        if before != stamps():
            raise ValueError("Snapshot changed during verification.")
        atomic(cache, before)


def run(root):
    spec = read(root / "spec.json")

    def progress(message):
        print(message, flush=True)
        atomic(root / "progress.json", {"message": message, "time": time.time()})

    def pause():
        if (root / "pause").exists():
            progress("Paused; the next allocation will resume saved work")
            raise Paused

    pause()
    progress("Verifying the snapshot and frozen scientific code")
    snap, study = Path(spec["data"]), Path(spec["src"])
    if sha(snap / "manifest.json") != spec["snapshot"]:
        raise ValueError("Snapshot manifest changed after submission.")
    source = read(study / "source.json")["files"]
    if identity(source) != spec["science"] or any(
        sha(study / "src" / f) != h for f, h in source.items()
    ):
        raise ValueError("Scientific source differs from the frozen version.")
    meta = manifest(snap / "manifest.json")
    verify_inputs(root, spec, snap, meta)
    sys.path[:0] = [str(study / "src"), str(OPS)]
    import pandas as pd
    import resume_fit
    from threadpoolctl import threadpool_limits

    from gkx.models import check_candidates
    from gkx.pipeline import _signature, _years
    from gkx.pipeline.annual import completed_year, run_annual_jobs

    model, year = spec["model"], spec["year"]
    grid = {model: spec["candidates"]}
    check_candidates(model, grid[model])
    args = SimpleNamespace(
        action="train",
        data="debug" if spec["debug"] else "real",
        year=year,
        years=None,
        period="all",
        seed=spec["seed"],
        profile=spec["profile"],
        device="cpu",
        models=model,
    )
    sig = _signature(meta, (model,), args, grid)
    path = root / "results"
    final = path / "years" / str(year)
    if not completed_year(final, (model,), sig):
        write = resume_fit.store

        def save_then_check(filename, value):
            write(filename, value)
            pause()

        resume_fit.store = save_then_check
        resume_fit.events = progress
        resume_fit.enable(root / "work")
        progress(f"Loading the panel through forecast year {year}")
        columns = None
        if model == "OLS-3" and sha(study / "src/gkx/training.py") == sha(
            RELEASE / "src/gkx/training.py"
        ):
            columns = [
                "date",
                "target_date",
                "permno",
                "excess_return",
                "sic2",
                "mvel1",
                "bm",
                "mom12m",
            ]
        panel = pd.read_parquet(
            snap / "panel.parquet",
            columns=columns,
            filters=[("target_date", "<", pd.Timestamp(year + 1, 1, 1))],
        )
        _years(args, panel)
        pause()
        progress(f"Fitting {model} for {year}")
        with threadpool_limits(limits=int(os.environ.get("GKX_THREADS", "1"))):
            run_annual_jobs(panel, [year], path, sig, (model,), args, grid)
    if not completed_year(final, (model,), sig):
        raise ValueError("Incomplete model publication")
    from engine import read_slice, score_forecast

    truth = read_slice(
        snap / "panel.parquet",
        year,
        one=True,
        columns=["target_date", "permno", "excess_return"],
    ).rename(columns={"target_date": "date"})
    scores = score_forecast(truth, final / model / "predictions.csv", year, model)
    sse, zero = float(scores.sse.sum()), float(scores.zero_sse.sum())
    oos = {
        "rows": int(scores.n.sum()),
        "months": len(scores),
        "r2_percent": 100 * (1 - sse / zero) if zero > 0 else None,
    }
    fit = read(final / model / "fit.json")
    atomic(
        root / "finished.json",
        {
            "path": str(final / model),
            "signature": sig,
            "selection": fit["selected"],
            "mse": min(s["validation_mse"] for s in fit["validation_scores"]),
            "count": len(fit["validation_scores"]),
            "oos": oos,
            "time": time.time(),
        },
    )
    progress("Published predictions, importance and checkpoint")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        root = Path(sys.argv[1])
        with FileLock(str(root / "worker.lock")):
            run(root)
    except Paused:
        sys.exit(75)
