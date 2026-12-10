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
COST_HANDOFF = get_var("cost_handoff")
COST_TURNOVER_UNITS = get_var("turnover_units")
COST_SOURCE_REF = get_var("cost_source_ref")
COST_PREVIEW = get_var("cost_preview", "0")
COST_PUBLICATION = Path(get_var("cost_publication", ROOT / "publication/p12"))
COST_AUDIT_OUTPUT = Path(
    get_var("cost_audit_output", config("OUTPUT_DIR") / "v3_handoff_audit.json")
)
COST_OUTPUT = Path(get_var("cost_output", config("OUTPUT_DIR") / "monthly_costs"))
COST_FIXTURE = config("OUTPUT_DIR") / "monthly_cost_fixture"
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


def task_monthly_costs_demo():
    """Exercise the extension on labeled synthetic data without WRDS or training."""
    from gkx_cost_inputs import HANDOFF_FILES
    from gkx_monthly_costs import RESULT_FILES

    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_cost_fixture.py"),
                "--out",
                str(COST_FIXTURE),
            ]
        ],
        "file_dep": [
            str(SRC / name)
            for name in (
                "gkx_cost_fixture.py",
                "gkx_cost_inputs.py",
                "gkx_monthly_costs.py",
                "gkx_monthly_cost_report.py",
                "gkx_average_costs.py",
            )
        ],
        "targets": [str(COST_FIXTURE / "results" / name) for name in RESULT_FILES]
        + [str(COST_FIXTURE / "handoff" / name) for name in HANDOFF_FILES],
        "verbosity": 2,
    }


def task_monthly_costs():
    """Use the completed replication handoff, independently of the training tasks."""
    from gkx_cost_inputs import HANDOFF_FILES
    from gkx_monthly_costs import RESULT_FILES

    if not COST_HANDOFF or not COST_SOURCE_REF or not COST_TURNOVER_UNITS:
        # Keep discovery and the default offline workflow functional before the
        # team supplies the handoff. An explicit incomplete request fails clearly.
        return {
            "actions": [(_require_cost_handoff,)],
            "verbosity": 2,
        }
    if COST_PREVIEW not in {"0", "1"}:
        raise ValueError("cost_preview must be 0 or 1")
    preview_notice = Path(COST_HANDOFF) / "README_PREVIEW_NOTICE.txt"
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_monthly_costs.py"),
                "--handoff",
                COST_HANDOFF,
                "--out",
                str(COST_OUTPUT),
                "--turnover-units",
                COST_TURNOVER_UNITS,
                "--source-ref",
                COST_SOURCE_REF,
                *(["--preview"] if COST_PREVIEW == "1" else []),
            ]
        ],
        "file_dep": [str(Path(COST_HANDOFF) / name) for name in HANDOFF_FILES]
        + ([str(preview_notice)] if preview_notice.is_file() else [])
        + [
            str(SRC / name)
            for name in (
                "gkx_cost_inputs.py",
                "gkx_monthly_costs.py",
                "gkx_monthly_cost_report.py",
                "gkx_average_costs.py",
            )
        ],
        "targets": [str(COST_OUTPUT / name) for name in RESULT_FILES],
        "uptodate": [
            config_changed(
                {
                    "turnover_units": COST_TURNOVER_UNITS,
                    "source_ref": COST_SOURCE_REF,
                    "preview": COST_PREVIEW,
                }
            )
        ],
        "verbosity": 2,
    }


def task_audit_final_handoff():
    """Verify the complete final v3 aggregate handoff against the staged tables."""
    from gkx_cost_inputs import HANDOFF_FILES

    if not COST_HANDOFF or not COST_SOURCE_REF:
        return {"actions": [(_require_cost_handoff,)], "verbosity": 2}
    public_inputs = ["run_summary.json"] + [
        f"{period}/{name}"
        for period in ("original", "update")
        for name in (
            "table_01.csv",
            "table_07.csv",
            "table_08.csv",
            "table_costs.csv",
            "validation.csv",
        )
    ]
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
        + [str(COST_PUBLICATION / name) for name in public_inputs]
        + [str(SRC / "gkx_handoff_audit.py"), str(SRC / "gkx_cost_inputs.py")],
        "targets": [str(COST_AUDIT_OUTPUT)],
        "uptodate": [config_changed({"source_ref": COST_SOURCE_REF})],
        "verbosity": 2,
    }


def task_average_costs_v3():
    """Regenerate Sally's native-average cost comparison from staged v3 Table 8."""
    from gkx_cost_publication import AVERAGE_FILES

    destination = Path(
        get_var("average_cost_output", config("OUTPUT_DIR") / "average_costs_v3")
    )
    source = get_var("cost_source_ref", "0256d3f74c2dbc5b945556d3f758e75fdcffe826")
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_average_costs.py"),
                "--publication",
                str(COST_PUBLICATION),
                "--out",
                str(destination),
                "--turnover-units",
                "one-way",
                "--source-ref",
                source,
            ]
        ],
        "file_dep": [
            str(COST_PUBLICATION / "run_summary.json"),
            *[
                str(COST_PUBLICATION / period / "table_08.csv")
                for period in ("original", "update")
            ],
            str(SRC / "gkx_average_costs.py"),
        ],
        "targets": [str(destination / name) for name in AVERAGE_FILES],
        "uptodate": [config_changed({"source": source})],
        "verbosity": 2,
    }


def task_verify_cost_publication():
    """Check the committed v3 cost results against the current aggregate tables."""
    return {
        "actions": [
            [
                sys.executable,
                str(SRC / "gkx_cost_publication.py"),
                "--publication",
                str(COST_PUBLICATION),
            ]
        ],
        "verbosity": 2,
    }


def _require_cost_handoff():
    raise ValueError(
        "Supply cost_handoff=PATH, turnover_units=one-way or buys-plus-sells, and cost_source_ref=RUN_ID; see extension/monthly_costs/README.md"
    )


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
            "gkx_monthly_costs",
            "gkx_monthly_cost_report",
            "gkx_handoff_audit",
            "gkx_cost_publication",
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
