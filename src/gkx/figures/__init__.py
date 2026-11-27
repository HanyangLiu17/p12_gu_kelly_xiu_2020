"""Write the paper figures and coverage files from shared experiment results."""

from pathlib import Path

import matplotlib as mpl

from .coverage import _coverage
from .importance import _figure4, _figure5, importance_statistics
from .returns import _figure9, cumulative_paths
from .style import (
    _save,
    BAR_MODELS as BAR_MODELS,
    LABELS as LABELS,
    MODELS as MODELS,
    PATH_COLORS as PATH_COLORS,
    STYLE,
)


def write_figures(outdir, importance, legs, market, coverage=None):
    """Write the three complete paper figures and their machine-readable plot values."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    bars, heat = importance_statistics(importance)
    paths = cumulative_paths(legs, market)
    with mpl.rc_context(STYLE):
        bars.to_csv(outdir / "figure_04.csv", index=False)
        heat.to_csv(outdir / "figure_05.csv", index=False)
        paths.to_csv(outdir / "figure_09.csv", index=False)
        _save(_figure4(bars), outdir, "figure_04")
        _save(_figure5(heat), outdir, "figure_05")
        _save(_figure9(paths), outdir, "figure_09")
        if coverage is not None:
            _coverage(coverage, outdir)
