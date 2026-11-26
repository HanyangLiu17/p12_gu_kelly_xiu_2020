"""Build the course report and ChartBook site from public aggregate artifacts."""

import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib


def compile_pdf(exhibits, destination):
    engine = shutil.which("pdflatex")
    if engine is None:
        raise RuntimeError(
            "Install TinyTeX, MiKTeX or TeX Live and put pdflatex on PATH. "
            "The direct report and synthetic previews are also available inside exhibits/."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        result = subprocess.run(
            [
                engine,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory=" + scratch,
                "report.tex",
            ],
            cwd=exhibits,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if result.returncode:
            raise RuntimeError("LaTeX failed:\n" + "\n".join(result.stdout.splitlines()[-32:]))
        Path(scratch, "report.pdf").replace(destination)


def publish_period(cli, options, period, destination):
    """Score one historical period from existing fits, and retain its own report and checks."""
    output = subprocess.check_output(
        [*cli, "report", *options, "--period", period],
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    exhibits = Path(json.loads(output)["exhibits"])
    compile_pdf(exhibits, destination / "report.pdf")
    shutil.copy2(exhibits / "validation.csv", destination / "validation.csv")


def build_site(root, exhibits, compiled, destination):
    """Stage only allowlisted public files; support an OUTPUT_DIR outside the checkout."""
    from settings import ORIGINAL_END_YEAR
    from .publication import EXHIBITS

    root_registry = (root / "chartbook.toml").read_text(encoding="utf-8")
    metadata = json.loads((exhibits / "manifest.json").read_text(encoding="utf-8"))
    canonical = metadata["fixture"] and metadata["profile"] == "midway"
    registry = root_registry
    prefix = Path("_output/debug/midway/exhibits") if canonical else Path(".")
    if not canonical:
        local = (exhibits / "chartbook.toml").read_text(encoding="utf-8")
        registry = (
            root_registry.split("[dataframes.", 1)[0]
            + "[dataframes."
            + local.split("[dataframes.", 1)[1]
        )
        registry = registry.replace(
            "Default build uses seeded synthetic data.",
            "This catalog uses the run-specific sources and evaluation months.",
        )
    manifest = tomllib.loads(registry)
    with TemporaryDirectory(prefix="gkx-site-", dir=compiled.parent) as temp:
        stage = Path(temp)
        shutil.copy2(root / "README.md", stage / "README.md")
        (stage / "chartbook.toml").write_text(registry, encoding="utf-8")
        shutil.copytree(root / "docs_src/site", stage / "docs_src/site")
        for section in ("dataframes", "charts", "notebooks"):
            for entry in manifest[section].values():
                path = Path(entry["path"])
                relative = path.relative_to(prefix)
                (stage / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(exhibits / relative, stage / path)
        # An optional interpreter path supports environments with a separate documentation environment.
        python = os.getenv("CHARTBOOK_PYTHON", sys.executable)
        subprocess.run(
            [python, "-m", "chartbook.cli", "docs", "build", "--strict", "site"],
            cwd=stage,
            check=True,
        )
        site = stage / "site"
        if not (site / "index.html").is_file():
            raise FileNotFoundError(site / "index.html")
        public = site / "results"
        public.mkdir()
        attachments = [
            "index.html",
            "report.tex",
            "data_tour.ipynb",
            "model_summary.csv",
            "forecast_periods.csv",
            "validation.csv",
            "cost_monthly.csv",
        ]
        attachments.extend(f"{stem}.{fmt}" for stem in EXHIBITS for fmt in ("csv", "pdf"))
        for name in attachments:
            shutil.copy2(exhibits / name, public / name)
        shutil.copy2(compiled, public / "report.pdf")
        if not metadata["fixture"] and min(metadata["years"]) <= ORIGINAL_END_YEAR < max(
            metadata["years"]
        ):
            links = []
            for period in ("original", "update"):
                source = exhibits.parent / "periods" / period
                (public / period).mkdir()
                for name in ("report.pdf", "validation.csv"):
                    shutil.copy2(source / name, public / period / name)
                links.append(
                    f'<a href="{period}/report.pdf">{period.capitalize()} period report</a>'
                )
            entry = public / "index.html"
            entry.write_text(
                entry.read_text(encoding="utf-8").replace(
                    "</main>", "<p>" + " · ".join(links) + "</p></main>"
                ),
                encoding="utf-8",
            )
        # Fit checkpoints, stock-level rows, source caches and credentials never enter the site.
        shutil.copytree(site, destination, dirs_exist_ok=True)
