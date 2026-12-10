"""Run the real engine with the repository's synthetic data and a truncated reporting window.
Usage: GKX_REPO=/.../repo python tests/science_smoke.py /empty/temporary/directory
"""

import os
import sys
import subprocess
from pathlib import Path

kit = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1]).resolve()
os.environ.update(
    GKX_RUN=str(root),
    GKX_ROOT=str(root.parent),
    GKX_THREADS="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
sys.path.insert(0, str(kit))
import common

if len(sys.argv) == 2:
    root.mkdir(parents=True, exist_ok=True)
    common.initialize()
common.set_clock("2016-12-31")
import engine
from gkx.data import snapshot_path, prepare_data
from gkx.pipeline import _model_sources, _experiment_path, _signature

orig = engine.args
engine.args = lambda **kw: orig(**({"data": "debug"} | kw))


def context():
    snap = snapshot_path(root / "_data", True, 32800)
    meta = common.read(snap / "manifest.json")
    a = engine.args()
    return (
        snap,
        _experiment_path(a, common.NAMES, {}),
        _signature(meta, common.NAMES, a, {}),
        _model_sources(meta, common.NAMES, a, {}),
    )


engine.context = context
if len(sys.argv) > 2:
    engine.fit(2003, sys.argv[2])
    sys.exit(0)
snap = prepare_data(root / "_data", debug=True)
_, dest, sig, src = context()
common.save(
    root / "ready.json",
    {
        "snapshot": str(snap),
        "experiment": str(dest),
        "signature": sig,
        "models": {n: {"path": str(p), "signature": s} for n, (p, s) in src.items()},
        "first_year": 2003,
        "last_year": 2003,
        "train_end": "2003-12",
        "report_end": "2003-06",
    },
)
for n in common.NAMES:
    subprocess.run([sys.executable, __file__, str(root), n], check=True)
missing = __import__(
    "gkx.pipeline.model_tasks", fromlist=["missing_tasks"]
).missing_tasks
assert not list(missing([2003], dest, sig, src))
engine.reports()
result = common.read(root / "finished.json")
assert result["model_years"] == 13
import pandas as pd

assert pd.read_csv(root / "scores-monthly.csv").date.max().startswith("2003-12")
manifest = common.read(Path(result["exhibits"]) / "manifest.json")
assert manifest["last_target"].startswith("2003-06") and len(manifest["models"]) == 13
print(
    "PASS: 13 single-model jobs, annual assembly, 12 scoring months and 6 exhibit months."
)
