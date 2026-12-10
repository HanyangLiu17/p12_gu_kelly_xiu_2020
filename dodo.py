"""Run the FINM 32800 study in PyDoit with an offline default."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

from doit import get_var
from doit.tools import config_changed

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from settings import config  # noqa: E402

MODE = get_var("mode", "fixture")
if MODE not in {"fixture", "historical"}:
    raise ValueError("Use mode=fixture or mode=historical")
DATA = config("DATA_DIR")
PUBLIC = Path(get_var("public", DATA / "gkx-public"))
END = get_var("end", config("END_DATE").strftime("%Y-%m"))
DEFAULT_SNAPSHOT = "gkx-historical-2025" if END > "2016-12" else "gkx-historical"
SNAPSHOT = Path(get_var("snapshot", DATA / DEFAULT_SNAPSHOT))
PROFILE = get_var("profile", "course")
DEVICE = get_var("device", "cpu")
JOBS = get_var("jobs", "1")
COST_PUBLICATION = Path(get_var("cost_publication", ROOT / "publication/p12"))
COST_HANDOFF = get_var("cost_handoff")
COST_SOURCE_REF = get_var("cost_source_ref")
COST_AUDIT_OUTPUT = Path(
    get_var("cost_audit_output", config("OUTPUT_DIR") / "handoff_audit.json")
)
COST_BPS = get_var("cost_bps", "0,5,10,25,50")
COST_OUTPUT = Path(get_var("cost_output", config("OUTPUT_DIR") / "transaction_costs"))
RUN_LABEL = PROFILE if MODE == "historical" and PROFILE != "course" else MODE
OUTPUT = Path(get_var("output", config("OUTPUT_DIR") / f"gkx-{RUN_LABEL}"))
SITE = Path(get_var("site_dir", ROOT / "docs"))
PREPARED = get_var("prepared")
PREFIX_PREPARED = get_var("prefix_prepared")
PREFIX_OUTPUT = get_var("prefix_output")
if PREFIX_OUTPUT and not PREFIX_PREPARED:
    raise ValueError("prefix_output requires prefix_prepared")
if PREFIX_PREPARED and (MODE != "historical" or END <= "2016-12"):
    raise ValueError(
        "prefix_prepared requires a historical update ending after 2016-12"
    )
PREPARATION_INPUTS = [
    *(
        SNAPSHOT / f"{name}.parquet"
        for name in ("stocks", "annual", "quarterly", "links", "daily", "market")
    ),
    *(PUBLIC / name for name in ("manifest.json", "monthly.parquet", "cpi.parquet")),
    *(
        SRC / f"{name}.py"
        for name in (
            "gkx_prepare",
            "gkx_study",
            "gkx_panel",
            "gkx_market_features",
            "gkx_accounting_features",
            "gkx_inputs",
            "settings",
        )
    ),
    ROOT / "uv.lock",
]
PREPARED_FILES = (
    "manifest.json",
    "panel.parquet",
    "coverage.parquet",
    "filter_counts.parquet",
    "monthly.parquet",
)
if PREFIX_PREPARED:
    PREPARATION_INPUTS.extend(Path(PREFIX_PREPARED) / name for name in PREPARED_FILES)


def _default_prepared():
    sources = []
    for path in PREPARATION_INPUTS:
        stat = path.stat() if path.is_file() else None
        sources.append(
            (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
            if stat
            else (str(path.resolve()),)
        )
    key = hashlib.sha256(json.dumps([END, sources]).encode()).hexdigest()[:16]
    return DATA / "gkx-prepared" / key


PREPARED_PATH = Path(PREPARED) if PREPARED else _default_prepared()
PERIODS = ["original"]
PREPARED_MANIFEST = PREPARED_PATH / "manifest.json"
if PREPARED and PREPARED_MANIFEST.is_file():
    history = json.loads(PREPARED_MANIFEST.read_text())
    if history["committed_end_return"] > history["original_end"]:
        PERIODS.append("update")
elif MODE == "fixture" or END > "2016-12":
    PERIODS.append("update")
REPORT_INPUTS = (
    "table_01.csv",
    "table_03.csv",
    "table_04.csv",
    "table_04_chart.png",
    "table_05.csv",
    "table_07.csv",
    "table_08.csv",
    "table_costs.csv",
    "cost_sensitivity.csv",
    "table_coverage.csv",
    "coverage_yearly.csv",
    "validation.csv",
    "figure_04.png",
    "figure_04_data.csv",
    "figure_05.png",
    "figure_05_data.csv",
    "figure_09.png",
    "figure_09.csv",
    "figure_costs.png",
    "figure_coverage.png",
)
EXHIBIT_PATHS = [
    str(OUTPUT / period / filename) for period in PERIODS for filename in REPORT_INPUTS
]
DOIT_CONFIG = {
    "backend": "sqlite3",
    "dep_file": str(ROOT / f".doit-db-{MODE}.sqlite"),
    "default_tasks": ["review_site"] if get_var("mode") is None else ["reproduce"],
}


def task_tests():
    """Run the research and template helper tests offline."""
    return {"actions": [[sys.executable, "-m", "pytest", "-q"]], "verbosity": 2}


def _cost_sources():
    return [
        str(SRC / name)
        for name in (
            "gkx_transaction_costs.py",
            "gkx_costs.py",
            "gkx_cost_inputs.py",
            "gkx_average_costs.py",
            "gkx_cost_report.py",
            "gkx_cost_publication.py",
            "gkx_handoff_audit.py",
        )
    ]


def _cost_targets(destination):
    from gkx_transaction_costs import OUTPUT_FILES

    return [str(destination / name) for name in OUTPUT_FILES]


def _pinned_dependencies():
    pin = COST_PUBLICATION / "transaction_cost_inputs"
    return [
        str(pin / name)
        for name in ("manifest.json", "monthly_portfolios.csv", "handoff_audit.json")
    ] + [
        str(COST_PUBLICATION / "run_summary.json"),
        *[
            str(COST_PUBLICATION / period / name)
            for period in ("original", "update")
            for name in (
                "table_01.csv",
                "table_07.csv",
                "table_08.csv",
                "table_costs.csv",
                "validation.csv",
            )
        ],
        str(SRC / "settings.py"),
        str(ROOT / "uv.lock"),
    ]


def task_transaction_costs():
    """Recompute the unified extension from the approved aggregate input, with no fitting."""
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_transaction_costs.py"),
                "--publication",
                str(COST_PUBLICATION),
                "--out",
                str(COST_OUTPUT),
                "--cost-bps",
                COST_BPS,
            ]
        ],
        "file_dep": _pinned_dependencies() + _cost_sources(),
        "targets": _cost_targets(COST_OUTPUT),
        "uptodate": [config_changed({"fee_grid": COST_BPS})],
        "verbosity": 2,
    }


def task_cost_review_summary():
    """Produce a compact review copy from the single generated default-fee study."""
    from gkx_transaction_costs import REVIEW_FILES, review_summary

    destination = Path(
        get_var("summary_output", config("OUTPUT_DIR") / "transaction_cost_review")
    )
    return {
        "actions": [(review_summary, [COST_OUTPUT, destination])],
        "task_dep": ["transaction_costs"],
        "file_dep": _cost_targets(COST_OUTPUT),
        "targets": [str(destination / f) for f in REVIEW_FILES],
        "verbosity": 2,
    }


def task_study_costs():
    """Compute the same extension from the freshly assembled historical or fixture study."""
    inputs = [
        str(OUTPUT / period / name)
        for period in PERIODS
        for name in (
            "portfolio_monthly.csv",
            "turnover_monthly.csv",
            "table_08.csv",
            *(["forecast_counts.csv"] if MODE == "historical" else []),
        )
    ]
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_transaction_costs.py"),
                "--assembled",
                str(OUTPUT),
                "--out",
                str(OUTPUT / "transaction_costs"),
                "--cost-bps",
                COST_BPS,
                *(["--fixture"] if MODE == "fixture" else []),
            ]
        ],
        "task_dep": ["study"],
        "file_dep": [
            str(OUTPUT / "run_summary.json"),
            *inputs,
            *_cost_sources(),
            str(ROOT / "uv.lock"),
        ],
        "targets": _cost_targets(OUTPUT / "transaction_costs"),
        "uptodate": [config_changed({"fee_grid": COST_BPS})],
        "verbosity": 2,
    }


def task_verify_cost_publication():
    """Verify the pinned aggregate snapshot and replication exhibits."""
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_cost_publication.py"),
                "--publication",
                str(COST_PUBLICATION),
            ]
        ],
        "file_dep": _pinned_dependencies() + _cost_sources(),
        "verbosity": 2,
    }


def task_audit_final_handoff():
    """Independently reconcile the complete original handoff, when available locally."""
    from gkx_cost_inputs import HANDOFF_FILES

    if not COST_HANDOFF or not COST_SOURCE_REF:

        def missing():
            raise ValueError("Supply cost_handoff=PATH and cost_source_ref=RUN_ID")

        return {"actions": [missing], "verbosity": 2}
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_handoff_audit.py"),
                "--handoff",
                COST_HANDOFF,
                "--publication",
                str(COST_PUBLICATION),
                "--publication-ref",
                COST_SOURCE_REF,
                "--out",
                str(COST_AUDIT_OUTPUT),
            ]
        ],
        "file_dep": [str(Path(COST_HANDOFF) / name) for name in HANDOFF_FILES]
        + _pinned_dependencies()
        + _cost_sources(),
        "targets": [str(COST_AUDIT_OUTPUT)],
        "uptodate": [config_changed({"source_ref": COST_SOURCE_REF})],
        "verbosity": 2,
    }


def task_public_inputs():
    """Fetch the public monthly inputs and save source coverage and checksums."""
    return {
        "actions": [[sys.executable, str(SRC / "gkx_inputs.py"), str(PUBLIC)]],
        "file_dep": [str(SRC / "gkx_inputs.py")],
        "targets": [
            str(PUBLIC / name)
            for name in ("manifest.json", "monthly.parquet", "cpi.parquet")
        ],
        "verbosity": 2,
    }


def task_prepare():
    """Prepare a reusable, ranked panel from local licensed and public inputs."""
    if MODE == "historical" and not PREPARED:
        prefix_args = ["--prefix", PREFIX_PREPARED] if PREFIX_PREPARED else []
        yield {
            "name": "historical",
            "actions": [
                [
                    sys.executable,
                    str(SRC / "gkx_prepare.py"),
                    "--snapshot",
                    str(SNAPSHOT),
                    "--public",
                    str(PUBLIC),
                    "--output",
                    str(PREPARED_PATH),
                    "--end",
                    END,
                    "--feature-jobs",
                    JOBS,
                    *prefix_args,
                ]
            ],
            "file_dep": [str(path) for path in PREPARATION_INPUTS],
            "targets": [str(PREPARED_PATH / name) for name in PREPARED_FILES],
            "verbosity": 2,
        }


def task_study():
    """Build the panel, annual forecasts, paper exhibits, and validation."""
    commands = [[sys.executable, str(SRC / "gkx_study.py"), "--output", str(OUTPUT)]]
    task_dependencies = []
    dependencies = [
        str(path)
        for path in sorted(SRC.glob("gkx_*.py"))
        if path.stem
        not in {
            "gkx_report",
            "gkx_site_publication",
            "gkx_wrds_export",
            "gkx_average_costs",
            "gkx_cost_inputs",
            "gkx_cost_fixture",
            "gkx_handoff_audit",
            "gkx_cost_publication",
            "gkx_cost_report",
            "gkx_transaction_costs",
            "gkx_review",
        }
    ]
    dependencies += [
        str(SRC / "settings.py"),
        str(ROOT / "uv.lock"),
        str(ROOT / "data_manual" / "gkx" / "published_cells.csv"),
    ]
    if MODE == "historical":
        training = [
            sys.executable,
            str(SRC / "gkx_training.py"),
            "--prepared",
            str(PREPARED_PATH),
            "--output",
            str(OUTPUT),
            "--profile",
            PROFILE,
        ]
        commands = [
            [*training, "train", "--device", DEVICE, "--jobs", JOBS],
            [*training, "assemble"],
        ]
        if PREFIX_OUTPUT:
            commands.insert(
                0,
                [
                    *training,
                    "inherit",
                    "--prefix-prepared",
                    PREFIX_PREPARED,
                    "--prefix-output",
                    PREFIX_OUTPUT,
                ],
            )
        dependencies += [str(PREPARED_PATH / name) for name in PREPARED_FILES]
        if not PREPARED:
            task_dependencies.append("prepare:historical")
    return {
        "actions": commands,
        "task_dep": task_dependencies,
        "file_dep": dependencies,
        "targets": [
            str(OUTPUT / "run_summary.json"),
            *EXHIBIT_PATHS,
            *[
                str(OUTPUT / period / name)
                for period in PERIODS
                for name in (
                    "portfolio_monthly.csv",
                    "turnover_monthly.csv",
                    *(["forecast_counts.csv"] if MODE == "historical" else []),
                )
            ],
        ],
        "uptodate": [
            config_changed(
                {
                    "profile": PROFILE,
                    "device": DEVICE,
                    "jobs": JOBS,
                    "prefix_output": PREFIX_OUTPUT,
                }
            )
        ],
        "verbosity": 2,
    }


def task_pdf():
    """Compile one LaTeX report covering the original sample and update."""
    return {
        "actions": [[sys.executable, str(SRC / "gkx_report.py"), "pdf", str(OUTPUT)]],
        "task_dep": ["study_costs"],
        "file_dep": [
            *_cost_targets(OUTPUT / "transaction_costs"),
            str(OUTPUT / "run_summary.json"),
            str(SRC / "gkx_report.py"),
            *EXHIBIT_PATHS,
            *(
                str(OUTPUT / name)
                for name in (
                    "component_grid_sensitivity.csv",
                    "nn_ensemble_sensitivity.csv",
                )
                if (OUTPUT / name).is_file()
            ),
        ],
        "targets": [str(OUTPUT / "report.pdf")],
        "verbosity": 2,
    }


def task_site():
    """Render the ChartBook catalog and executed notebook for each sample."""
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_report.py"),
                "site",
                str(OUTPUT),
                "--manifest",
                str(ROOT / "chartbook.toml"),
                "--site-dir",
                str(SITE),
            ]
        ],
        "task_dep": ["pdf"],
        "file_dep": [str(ROOT / "chartbook.toml"), str(OUTPUT / "report.pdf")],
        "targets": [str(SITE / "index.html")],
        "uptodate": [False],
        "verbosity": 2,
    }


def task_refit_reviewed():
    """Independently refit the two-period historical appendix and compare with the release."""
    from gkx_reference import refit_reference

    output = Path(
        get_var("reference_output", config("OUTPUT_DIR") / "gkx-reference-refit")
    )
    return {
        "actions": [
            (
                refit_reference,
                [
                    COST_PUBLICATION,
                    output,
                    SNAPSHOT,
                    PUBLIC,
                    PREPARED,
                    DEVICE,
                    JOBS,
                    COST_BPS,
                ],
            )
        ],
        "uptodate": [False],
        "verbosity": 2,
        "io": {"capture": False},
    }


def task_review_tables():
    """Rebuild the v4 workbook, portfolio audits and cost tables from committed inputs."""
    destination = Path(get_var("review_output", config("OUTPUT_DIR") / "gkx-reviewed"))
    from gkx_review import build_review_tables
    from gkx_cost_inputs import HANDOFF_FILES
    from gkx_release import publication_files

    exhibits = publication_files()

    return {
        "actions": [
            (build_review_tables, [COST_PUBLICATION, destination], {"cost_bps": COST_BPS})
        ],
        "file_dep": _pinned_dependencies()
        + _cost_sources()
        + [
            str(SRC / "gkx_review.py"),
            str(SRC / "gkx_release.py"),
            str(SRC / "gkx_reference.py"),
            str(SRC / "gkx_diagnostics.py"),
            str(SRC / "gkx_panel.py"),
            str(ROOT / "data_manual/gkx/published_cells.csv"),
            str(SRC / "gkx_report.py"),
            str(SRC / "gkx_site_publication.py"),
            str(COST_PUBLICATION / "handoff/release.json"),
            str(COST_PUBLICATION / "handoff/monthly_inputs.zip"),
            *(str(COST_PUBLICATION / name) for name in exhibits),
        ],
        "targets": [
            str(destination / "validation_audit.json"),
            str(destination / "handoff_audit.json"),
            str(destination / "replication_tables.xlsx"),
            *(str(destination / name) for name in exhibits),
            *(str(destination / "handoff" / name) for name in HANDOFF_FILES),
            *_cost_targets(destination / "transaction_costs"),
        ],
        "uptodate": [config_changed({"fee_grid": COST_BPS})],
        "verbosity": 2,
    }


def task_review_report():
    """Compile the graded historical PDF from the checked tables and economic results."""
    from gkx_release import publication_files
    from gkx_report import write_report

    destination = Path(get_var("review_output", config("OUTPUT_DIR") / "gkx-reviewed"))
    return {
        "actions": [(write_report, [destination])],
        "task_dep": ["review_tables"],
        "file_dep": [
            str(SRC / "gkx_report.py"),
            str(destination / "handoff_audit.json"),
            *(str(destination / name) for name in publication_files()),
            *_cost_targets(destination / "transaction_costs"),
        ],
        "targets": [str(destination / "report.pdf")],
        "verbosity": 2,
    }


def task_review_site():
    """Build the reviewed historical ChartBook locally, with no deployment."""
    destination = Path(get_var("review_output", config("OUTPUT_DIR") / "gkx-reviewed"))
    site = Path(get_var("review_site_dir", config("OUTPUT_DIR") / "reviewed-site"))
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_report.py"),
                "site",
                str(destination),
                "--manifest",
                str(ROOT / "chartbook.toml"),
                "--site-dir",
                str(site),
            ]
        ],
        "task_dep": ["review_report"],
        "file_dep": [
            str(ROOT / "chartbook.toml"),
            str(SRC / "gkx_report.py"),
            str(destination / "report.pdf"),
            str(destination / "replication_tables.xlsx"),
            str(destination / "handoff_audit.json"),
            str(destination / "validation_audit.json"),
            *_cost_targets(destination / "transaction_costs"),
        ],
        "targets": [
            str(site / name) for name in (
                "index.html", "report.pdf", "replication_tables.xlsx", "handoff_audit.json",
                "validation_audit.json", "original/index.html", "update/index.html",
                "transaction_costs/index.html", "original/data_tour.zip",
                "update/data_tour.zip", "transaction_costs/cost_tour.zip",
            )
        ],
        "verbosity": 2,
    }


def task_verify_replication():
    """Check the original historical exhibits against the prespecified tolerances."""
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_diagnostics.py"),
                str(OUTPUT / "original" / "validation.csv"),
            ]
        ],
        "task_dep": ["study"],
        "verbosity": 2,
    }


# Each engine runs in a separate process so its settings and serialized model names resolve independently.
JERRY = ROOT / "replications" / "jerry"
TEAM = ROOT / "scripts" / "team"
TEAM_OUT = Path(
    get_var("team_output", config("OUTPUT_DIR") / ("team-" + MODE))
).resolve()
JERRY_WORK = Path(
    get_var("jerry_work", config("OUTPUT_DIR") / "jerry-fixture-run")
).resolve()
JERRY_RUN = get_var("jerry_run")
JERRY_REPAIR = get_var("jerry_repair")
JERRY_FINAL = Path(
    get_var("jerry_final", config("OUTPUT_DIR") / "jerry-final")
).resolve()
JERRY_TABLES = get_var("jerry_tables")
IVONNE_RESULTS = Path(get_var("ivonne_results", ROOT / "publication/p12")).resolve()


def jerry_python():
    """Use the course lock and add only Jerry's pinned PDF and WRDS drivers."""
    if all(importlib.util.find_spec(n) for n in ("pypdf", "psycopg")):
        return [sys.executable]
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError(
            "Install scripts/team/jerry-requirements.txt or run this project with uv."
        )
    return [
        uv,
        "run",
        "--locked",
        "--project",
        str(ROOT),
        "--with-requirements",
        str(TEAM / "jerry-requirements.txt"),
        "python",
    ]


def task_jerry_tests():
    """Run Jerry's research and Midway scheduler tests with his own import paths."""

    def run_tests():
        subprocess.run([*jerry_python(), "-m", "pytest", "-q"], cwd=JERRY, check=True)

    return {"actions": [run_tests], "verbosity": 2}


def task_jerry_study():
    """Fit the Jerry fixture or render verified original and update campaign results."""
    if MODE == "fixture":

        def run_fixture():
            subprocess.run(
                [
                    *jerry_python(),
                    str(JERRY / "src/run_gkx.py"),
                    "run",
                    "--data",
                    "debug",
                    "--root",
                    str(JERRY_WORK),
                ],
                check=True,
            )

            subprocess.run(
                [*jerry_python(), str(TEAM / "fixture_replay.py"), str(JERRY_WORK)],
                check=True,
            )

        action = run_fixture
    elif JERRY_RUN and JERRY_REPAIR:

        def assemble():
            python = (Path(JERRY_RUN) / "python.path").read_text().strip()
            subprocess.run(
                [
                    python,
                    str(TEAM / "verify_fit.py"),
                    JERRY_RUN,
                    JERRY_REPAIR,
                    "--repair",
                    JERRY_REPAIR,
                    "--fresh",
                ],
                check=True,
            )
            subprocess.run(
                [
                    python,
                    str(TEAM / "finalize_jerry.py"),
                    JERRY_RUN,
                    JERRY_REPAIR,
                    str(JERRY_FINAL),
                ],
                check=True,
            )

        action = assemble
    else:
        return {"actions": [(require_jerry_inputs,)], "verbosity": 2}
    # The scientific runners reuse their signed inputs and checkpoints.
    return {"actions": [action], "verbosity": 2}


def require_jerry_inputs():
    raise ValueError(
        "Set jerry_run=... and jerry_repair=... to assemble the reviewed Midway campaign. See replications/jerry/README.md for submission and replay."
    )


def task_team_study():
    """Run both independent studies and collect their separate exhibits under team_output."""
    source = (
        JERRY_WORK / "_output/debug/midway/exhibits"
        if MODE == "fixture"
        else JERRY_FINAL
    )
    return {
        "task_dep": ["study_costs", "jerry_study"],
        "actions": [
            [
                sys.executable,
                str(TEAM / "collect.py"),
                "--ivonne",
                str(OUTPUT),
                "--jerry",
                str(source),
                "--costs",
                str(OUTPUT / "transaction_costs"),
                "--output",
                str(TEAM_OUT),
            ]
        ],
        "verbosity": 2,
    }


def task_team_collect():
    """Collect the staged historical results and a Jerry tables.zip without retraining."""

    def collect_review():
        if not JERRY_TABLES:
            raise ValueError(
                "Supply jerry_tables=/path/to/tables.zip or a final Jerry result directory"
            )
        import subprocess

        args = [
            sys.executable,
            str(TEAM / "collect.py"),
            "--ivonne",
            str(IVONNE_RESULTS),
            "--jerry",
            JERRY_TABLES,
            "--costs",
            str(COST_OUTPUT.resolve()),
            "--output",
            str(
                Path(
                    get_var("team_output", config("OUTPUT_DIR") / "team-review")
                ).resolve()
            ),
        ]
        for flag, name in [("--handoff", "handoff"), ("--status", "jerry_status")]:
            if get_var(name):
                args.extend([flag, get_var(name)])
        subprocess.run(args, check=True)

    return {
        "actions": [collect_review],
        "task_dep": ["transaction_costs"],
        "verbosity": 2,
    }


def task_team_report():
    """Build one historical LaTeX paper with the extension and the independent comparison."""

    def build():
        sys.path.insert(0, str(TEAM))
        from report import render

        team = Path(
            get_var("team_output", config("OUTPUT_DIR") / "team-review")
        ).resolve()
        dest = Path(
            get_var("team_report_dir", config("OUTPUT_DIR") / "team-report")
        ).resolve()
        render(team, IVONNE_RESULTS, dest, COST_BPS)

    return {"task_dep": ["team_collect"], "actions": [build], "verbosity": 2}


def task_jerry_ridge():
    """Compare two ridge specifications on one Jerry holdout, outside the paper's model grid."""

    def compare_models():
        script = ROOT / "extension/jerry_ridge/compare.py"
        destination = Path(
            get_var("ridge_output", config("OUTPUT_DIR") / "jerry-ridge")
        ).resolve()
        if MODE == "fixture":
            cmd = [*jerry_python(), str(script), "--fixture-root", str(JERRY_WORK)]
        else:
            year = get_var("ridge_year")
            if not JERRY_RUN or not year:
                raise ValueError(
                    "Set jerry_run and ridge_year for this historical extension"
                )
            python = (Path(JERRY_RUN) / "python.path").read_text().strip()
            cmd = [python, str(script), "--run", JERRY_RUN, "--year", str(year)]
            if JERRY_REPAIR:
                cmd.extend(["--repair", JERRY_REPAIR])
        subprocess.run([*cmd, "--output", str(destination)], check=True)

    return {
        "task_dep": ["jerry_study"] if MODE == "fixture" else [],
        "actions": [compare_models],
        "verbosity": 2,
    }


def task_team_site():
    """Execute the combined data tour and render the historical ChartBook locally."""

    def render():
        team = Path(
            get_var("team_output", config("OUTPUT_DIR") / "team-review")
        ).resolve()
        site = Path(
            get_var("team_site_dir", config("OUTPUT_DIR") / "team-site")
        ).resolve()
        subprocess.run(
            [sys.executable, str(TEAM / "catalogue.py"), "data_tour.ipynb"],
            cwd=team,
            check=True,
        )
        subprocess.run(
            [
                "chartbook",
                "docs",
                "build",
                "--strict",
                "-f",
                "--project-dir",
                str(team),
                str(site),
            ],
            check=True,
        )

    return {"task_dep": ["team_collect"], "actions": [render], "verbosity": 2}


def _unified_command(step):
    """Translate PyDoit variables into a portable local or Slurm run."""
    work = Path(
        get_var("unified_output", config("OUTPUT_DIR") / f"unified-{MODE}")
    ).resolve()
    args = [
        sys.executable,
        "-u",
        str(SRC / "gkx_unified.py"),
        step,
        "--output",
        str(work),
        "--snapshot",
        str(SNAPSHOT),
        "--public",
        str(PUBLIC),
        "--end",
        END,
        "--profile",
        get_var("profile", "appendix"),
        "--device",
        DEVICE,
        "--jobs",
        JOBS,
        "--policy",
        get_var("policy", "paper"),
        "--action",
        get_var("action", "train"),
        "--backend",
        get_var("backend", "local"),
        "--timeout",
        get_var("worker_timeout", "0"),
        "--parallel",
        get_var("parallel", "1"),
        "--cost-bps",
        COST_BPS,
    ]
    if MODE == "fixture":
        args.append("--fixture")
    for k in (
        "prepared",
        "jerry_source",
        "ivonne_source",
        "annual_targets",
        "slurm_account",
        "slurm_partition",
        "walltime",
        "slurm_memory",
        "slurm_gres",
    ):
        machine_setting = {"slurm_account": "MIDWAY_ACCOUNT", "slurm_partition": "MIDWAY_PARTITION"}.get(k)
        val = get_var(k) or (config(machine_setting) if machine_setting and get_var("backend") == "slurm" else None)
        if val:
            args.extend(["--" + k.replace("_", "-"), str(val)])
    # The plan path includes user parameters so simultaneous choices never overwrite one another.
    plan_key = hashlib.sha256(json.dumps(args[4:]).encode()).hexdigest()[:18]
    return [*args, "--plan-record", str(work / "requests" / (plan_key + ".json"))]


def task_unified_data():
    """Pull or reuse one canonical panel, verify its checksums and register the run."""
    return {"actions": [_unified_command("data")], "uptodate": [False], "verbosity": 2, "io": {"capture": False}}


def task_unified_fit():
    """Fit both candidates on the common panel or accept transported checkpoints."""
    return {
        "actions": [_unified_command("fit")],
        "task_dep": ["unified_data"],
        "uptodate": [False],
        "verbosity": 2,
    }


def task_reproduce():
    """Build the graded release, or run the two-engine experiment for an explicit mode."""
    if get_var("mode") is None:
        return {"actions": None, "task_dep": ["review_site"]}
    return {
        "actions": [_unified_command("publish")],
        "task_dep": ["unified_fit"],
        "uptodate": [False],
        "verbosity": 2,
    }


def task_stage_selected_publication():
    """Stage the complete historical aggregate report inputs for optional Pages review."""
    source_dir = Path(
        get_var("unified_output", config("OUTPUT_DIR") / "unified-historical")
    )
    target = Path(
        get_var("publication_output", config("OUTPUT_DIR") / "selected-publication")
    )

    def stage():
        from tempfile import TemporaryDirectory
        from gkx_transaction_costs import OUTPUT_FILES
        from gkx_unified_data import digest, load

        source = Path(load(source_dir / "current.json")["results"])
        meta = load(source / "run_summary.json")
        if (
            not meta.get("historical", True)
            or "update" not in meta["periods"]
            or "selection_policy" not in meta
        ):
            raise ValueError(
                "This Pages target requires a complete selected historical study and update"
            )
        verified = load(source / "complete.json")
        required = [
            "run_summary.json",
            "model_year_selection.csv",
            "candidates.csv",
            "comparison_to_paper.csv",
            "stock_history_benchmark.csv",
        ]
        required.extend(
            f"{period}/{name}" for period in meta["periods"] for name in REPORT_INPUTS
        )
        required.extend("transaction_costs/" + n for n in OUTPUT_FILES)
        # Build a new staging directory so an incomplete export cannot become a release.
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if all(
                (target / n).is_file() and digest(target / n) == digest(source / n)
                for n in required
            ):
                print(f"Reused {target}")
                return
            raise FileExistsError(f"Choose a new publication_output or review {target}")
        with TemporaryDirectory(dir=target.parent) as tmp:
            ready = Path(tmp) / "publication"
            ready.mkdir()
            for name in required:
                item = source / name
                if name in verified and digest(item) != verified[name]:
                    raise ValueError(f"Selected output checksum mismatch: {name}")
                (ready / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, ready / name)
            ready.rename(target)
        print(target)

    return {"actions": [stage], "verbosity": 2, "uptodate": [False]}
