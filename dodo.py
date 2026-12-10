"""Run the FINM 32800 study in PyDoit with an offline default."""

import hashlib
import json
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
    "default_tasks": ["tests", "study"],
}


def task_tests():
    """Run the research and template helper tests offline."""
    return {"actions": [[sys.executable, "-m", "pytest", "-q"]], "verbosity": 2}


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
        if path.stem not in {"gkx_report", "gkx_site_publication", "gkx_wrds_export"}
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
        "targets": [str(OUTPUT / "run_summary.json"), *EXHIBIT_PATHS],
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
        "task_dep": ["study"],
        "file_dep": [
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


def task_jerry_tests():
    """Run Jerry's research and Midway scheduler tests with his own import paths."""
    import subprocess

    def run_tests():
        subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=JERRY, check=True)

    return {"actions": [run_tests], "verbosity": 2}


def task_jerry_study():
    """Fit the Jerry fixture or render verified original and update campaign results."""
    if MODE == "fixture":
        action = [
            sys.executable,
            str(JERRY / "src/run_gkx.py"),
            "run",
            "--data",
            "debug",
            "--root",
            str(JERRY_WORK),
        ]
    elif JERRY_RUN and JERRY_REPAIR:
        action = [
            sys.executable,
            str(TEAM / "finalize_jerry.py"),
            JERRY_RUN,
            JERRY_REPAIR,
            str(JERRY_FINAL),
        ]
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
        "task_dep": ["study", "jerry_study"],
        "actions": [
            [
                sys.executable,
                str(TEAM / "collect.py"),
                "--ivonne",
                str(OUTPUT),
                "--jerry",
                str(source),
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

    return {"actions": [collect_review], "verbosity": 2}
