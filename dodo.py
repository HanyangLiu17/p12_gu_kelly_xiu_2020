"""Course pipeline. The default build is synthetic and independent of WRDS."""

import sys
from pathlib import Path

from doit import get_var

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from gkx.data import snapshot_path
from gkx.validation import require_passes
from settings import END_DATE, FIRST_OOS_YEAR, ORIGINAL_END_YEAR, create_directories, run_dirs

DATA, OUTPUT = run_dirs()
DATA_MODE = get_var("data", "debug")
PROFILE = get_var("profile", "midway")
if DATA_MODE not in {"debug", "real"} or PROFILE not in {"midway", "strict"}:
    raise ValueError("Use data=debug|real and profile=midway|strict")
DEBUG = DATA_MODE == "debug"
DEFAULT = DEBUG and PROFILE == "midway"
PERIODS = ("original", "update") if not DEBUG and END_DATE.year > ORIGINAL_END_YEAR else ()
YEARS = [2003] if DEBUG else list(range(FIRST_OOS_YEAR, END_DATE.year + 1))
SNAP = snapshot_path(DATA, DEBUG, 32800)
RUN = OUTPUT / DATA_MODE / PROFILE
EXHIBITS = RUN / "exhibits"
PDF = OUTPUT / "report.pdf" if DEFAULT else RUN / "report.pdf"
SITE = ROOT / "docs" if DEFAULT else RUN / "site"
CLI = [sys.executable, str(SRC / "run_gkx.py")]
OPTIONS = ["--data", DATA_MODE, "--profile", PROFILE]
METHODS = SRC / "gkx"
SETTINGS = str(SRC / "settings.py")
DOIT_CONFIG = {
    "backend": "sqlite3",
    "dep_file": ".doit-db.sqlite",
    "default_tasks": ["tests", "site"],
}


def task_config():
    """Create the configured local data and output directories."""
    return {"actions": [create_directories]}


def task_tests():
    """Run the research arithmetic, date, exhibit and template helper tests offline."""
    return {"actions": [[sys.executable, "-m", "pytest", "-q"]], "verbosity": 2}


def task_prepare():
    """Generate and validate the configured panel and its source manifest."""
    sources = ["data", "features", "accounting", "market_features"]
    return {
        "actions": [[*CLI, "prepare", *OPTIONS]],
        "task_dep": ["config"],
        "file_dep": [
            SETTINGS,
            str(SRC / "run_gkx.py"),
            str(METHODS / "__main__.py"),
            str(METHODS / "pipeline/__init__.py"),
            *[str(METHODS / f"{s}.py") for s in sources],
        ],
        "targets": [
            str(SNAP / n)
            for n in ("manifest.json", "panel.parquet", "monthly.parquet", "coverage.parquet")
        ],
    }


def task_train():
    """Fit all 13 models for each out-of-sample year, including annual checkpoints."""
    from gkx.models import MODEL_NAMES

    targets = [
        RUN / "years" / str(year) / model / name
        for year in YEARS
        for model in MODEL_NAMES
        for name in ("fit.json", "checkpoint.pkl", "predictions.csv", "importance.csv")
    ]
    return {
        "actions": [[*CLI, "train", *OPTIONS]],
        "task_dep": ["prepare"],
        "file_dep": [
            str(SNAP / "manifest.json"),
            SETTINGS,
            *[
                str(METHODS / name)
                for name in ("models.py", "training.py", "pipeline/__init__.py",
                             "pipeline/annual.py", "pipeline/artifacts.py")
            ],
        ],
        "targets": [
            *[str(RUN / "years" / str(year) / "complete.json") for year in YEARS],
            *map(str, targets),
        ],
    }


def task_report():
    """Score the annual forecasts and produce paper, validation and extension exhibits."""
    from gkx.publication import EXHIBITS as paper_and_extension
    from gkx.publication.site import publish_period

    filenames = [
        "manifest.json",
        "validation.csv",
        "report.tex",
        "report.pdf",
        "index.html",
        "data_tour.ipynb",
        "forecast_periods.csv",
        "cost_monthly.csv",
    ]
    filenames += [
        f"{stem}.{ext}" for stem in paper_and_extension for ext in ("csv", "png", "pdf")
    ]
    return {
        "actions": [
            [*CLI, "report", *OPTIONS],
            *[
                (publish_period, [CLI, OPTIONS, period, RUN / "periods" / period])
                for period in PERIODS
            ],
        ],
        "task_dep": ["train"],
        "file_dep": [
            *[str(RUN / "years" / str(year) / "complete.json") for year in YEARS],
            SETTINGS,
            "reports/replication.tex",
            "chartbook.toml",
            *map(str, sorted(METHODS.rglob("*.py"))),
        ],
        "targets": [
            *[str(EXHIBITS / f) for f in filenames],
            *[
                str(RUN / "periods" / period / name)
                for period in PERIODS
                for name in ("report.pdf", "validation.csv")
            ],
        ],
    }


def task_audit():
    """Fail the build if an applicable prespecified check fails."""
    checks = [
        EXHIBITS / "validation.csv",
        *[RUN / "periods" / period / "validation.csv" for period in PERIODS],
    ]
    return {
        "actions": [(require_passes, [file]) for file in checks],
        "task_dep": ["report"],
        "file_dep": list(map(str, checks)),
    }


def task_pdf():
    """Compile the group's LaTeX report from generated estimates and individual exhibits."""
    from gkx.publication.site import compile_pdf

    return {
        "actions": [(compile_pdf, [EXHIBITS, PDF])],
        "task_dep": ["report"],
        "file_dep": [str(EXHIBITS / "manifest.json"), str(METHODS / "publication/site.py")],
        "targets": [str(PDF)],
    }


def task_site():
    """Build the registered ChartBook site, with notebook and downloadable report."""
    from gkx.publication.site import build_site

    return {
        "actions": [(build_site, [ROOT, EXHIBITS, PDF, SITE])],
        "task_dep": ["pdf", "audit"],
        "file_dep": [
            "chartbook.toml",
            "README.md",
            str(PDF),
            str(EXHIBITS / "manifest.json"),
            str(METHODS / "publication/site.py"),
            *map(str, (ROOT / "docs_src/site").rglob("*.md")),
        ],
        "targets": [
            str(SITE / name)
            for name in ("index.html", "results/index.html", "results/report.pdf")
        ],
    }

def task_midway_console():
    """Open the local SSH operations console on request."""
    from doit.tools import Interactive

    return {"actions": [Interactive([sys.executable, str(ROOT / "scripts/midway_console/app.py")], shell=False)],
            "verbosity": 2}
