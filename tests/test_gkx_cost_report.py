"""Test the published cost report's data lineage and portable report inputs."""

import json
import re
import shutil
import tomllib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from gkx_costs import analyze_costs
from gkx_cost_report import (
    CHARTS,
    OUTPUT_FILES,
    _findings_takeaways,
    _research_text,
    write_extension_results,
)
from gkx_report import (
    COST_DATAFRAMES,
    COST_TOUR_INPUTS,
    DATAFRAMES,
    FIGURES,
    _catalog_manifest,
    _cost_notebook,
    write_site,
)

ROOT = Path(__file__).resolve().parents[1]


def test_historical_findings_keep_flat_signal_as_a_limitation():
    """Interpret the reviewed aggregate without hiding zero-dispersion forecasts."""
    directory = ROOT / "extension" / "transaction_costs"
    names = (
        "cost_summary", "turnover_performance", "turnover_return_association",
        "benchmark_comparison", "period_decomposition", "flat_signal_performance",
    )
    tables = {name: pd.read_csv(directory / f"{name}.csv") for name in names}
    metadata = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
    takeaways = _findings_takeaways(tables, metadata, 25, 50)
    assert set(takeaways) == {"turnover", "stress", "incremental", "changes", "risk"}
    assert "stability of forecast rankings" in takeaways["turnover"][0]
    assert "weaker gross returns rather than higher turnover" in takeaways["changes"][0]
    prose = _research_text(tables, metadata, 25, 50)
    assert any("48 flat months" in p and "60 nonflat months" in p for p in prose["limitations"])
    assert any("PERMNO" in p for p in prose["limitations"])
    assert any("ranking warrants caution" in p for p in prose["stress"])
    assert not any("flat months" in p for p in prose["risk"])
    assert _findings_takeaways(tables, {"fixture": True}, 25, 50) == {}


def _fixture():
    """Build deterministic, two-period aggregate data, not a trained model."""
    records = []
    for period, start in [("original", "2015-01"), ("update", "2017-01")]:
        for i, date in enumerate(pd.date_range(start, periods=6, freq="ME")):
            for weighting in ("VW", "EW"):
                for k, model in enumerate(("OLS-3", "ENet", "GLM", "NN3", "NN4")):
                    gross = 0.002 * k + 0.002 * ((i % 3) - 1)
                    full = 0.50 + 0.20 * k + i * 0.01
                    records.append(
                        {
                            "period": period,
                            "target_date": date,
                            "weighting": weighting,
                            "model": model,
                            "gross_return": gross,
                            "traded_fraction": full,
                            "flat_signal": model == "GLM" and i < 2,
                            "paired": True,
                            "comparable": True,
                        }
                    )
    baseline = pd.DataFrame(records)
    tables = analyze_costs(baseline, cost_grid=(0, 10, 30, 60))
    summary = tables["cost_summary"]
    tables["average_cost_reconciliation"] = summary[
        ["period", "model", "weighting", "cost_bps"]
    ].assign(passed=True, difference_pp=0.0)
    return baseline, tables


def test_catalog_manifest_splits_replication_and_extension(tmp_path):
    """Every registered parent and chart dataframe exists in its own catalog."""
    ext_path = tmp_path / "extension.toml"
    rep_path = tmp_path / "replication.toml"
    _catalog_manifest(ROOT / "chartbook.toml", ext_path, extension=True)
    _catalog_manifest(ROOT / "chartbook.toml", rep_path, unified=True)
    ext = tomllib.loads(ext_path.read_text(encoding="utf-8"))
    rep = tomllib.loads(rep_path.read_text(encoding="utf-8"))
    assert set(ext["dataframes"]) == set(COST_DATAFRAMES)
    assert set(ext["charts"]) == {f"extension_{name}" for name in CHARTS}
    assert set(ext["notebooks"]) == {"cost_tour"}
    for name, item in ext["dataframes"].items():
        assert item["path"] == name + ".csv"
        if name != "cost_baseline":
            assert set(item["sources"]).issubset(ext["dataframes"])
    for key, item in ext["charts"].items():
        slug = key.removeprefix("extension_")
        assert item["path"] == slug + ".html"
        assert item["dataframe"] == CHARTS[slug][0]
    assert set(rep["dataframes"]).isdisjoint(ext["dataframes"])
    assert set(rep["charts"]).isdisjoint(ext["charts"])
    assert "transaction_costs" not in rep["dataframes"]
    assert "figure_costs" not in rep["charts"]
    assert set(rep["notebooks"]) == {"data_tour"}


def test_render_custom_fee_grid_and_notebook_bundle(tmp_path, monkeypatch):
    """Build every generated page, follow links, and execute tour cells locally.

    This tests notebook source against the bundle itself rather than requiring
    an external kernel process during a fast unit test.
    """
    baseline, tables = _fixture()
    baseline.to_csv(tmp_path / "cost_baseline.csv", index=False)
    metadata = {"sample": "Synthetic", "fixture": True}
    (tmp_path / "run_summary.json").write_text(json.dumps(metadata))
    for key, frame in tables.items():
        frame.to_csv(tmp_path / f"{key}.csv", index=False)
    write_extension_results(tmp_path, tables, metadata)
    assert all((tmp_path / f).is_file() for f in OUTPUT_FILES)
    findings = (tmp_path / "FINDINGS.md").read_text(encoding="utf-8")
    latex = (tmp_path / "extension_section.tex").read_text(encoding="utf-8")
    assert "0, 10, 30, 60 basis points" in findings
    assert "0, 10, 30, 60 basis points" in latex
    assert "at 30 bps" in findings
    assert "at 60 bps" in findings
    assert "Synthetic pipeline validation only" in findings
    html = (tmp_path / "RESULTS.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:href|src)="([^"]+)"', html)
    assert refs and all((tmp_path / name).is_file() for name in refs)

    class InProcessClient:
        def __init__(self, notebook, **kwargs):
            self.notebook = notebook

        def execute(self):
            state = {}
            for cell in self.notebook.cells:
                if cell.cell_type == "code":
                    exec(cell.source, state)
            assert state["highest"] == 60
            assert state["fee_bps"] == 25  # arbitrary portable sensitivity case

    monkeypatch.setattr("gkx_report.NotebookClient", InProcessClient)
    monkeypatch.chdir(tmp_path)
    path = _cost_notebook(tmp_path)
    assert path.is_file()


def test_site_stages_registered_outputs_without_old_cost_catalog(tmp_path, monkeypatch):
    """Inspect actual staging and public links without the full Sphinx build."""
    baseline, tables = _fixture()
    aggregate = tmp_path / "aggregate"
    aggregate.mkdir()
    summary = {
        "sample": "Synthetic",
        "profile": "smoke",
        "periods": {
            "original": {
                "first_return": "2015-01",
                "last_return": "2015-06",
                "forecast_months": 6,
                "r2_oos_pct": {},
                "validation": {},
            }
        },
    }
    (aggregate / "run_summary.json").write_text(json.dumps(summary))
    (aggregate / "report.pdf").write_bytes(b"%PDF-test")
    replication = aggregate / "original"
    replication.mkdir()
    # Rendering is isolated from actual model/portfolio estimates in this
    # wiring test; each placeholder satisfies the registered file contract.
    for file, *_ in DATAFRAMES.values():
        pd.DataFrame({"variable": ["macro_dp"], "figure": [0.1]}).to_csv(
            replication / file, index=False
        )
    for name in FIGURES:
        (replication / f"{name}.png").write_bytes(b"test")
    extension = aggregate / "transaction_costs"
    extension.mkdir()
    baseline.to_csv(extension / "cost_baseline.csv", index=False)
    for key, frame in tables.items():
        frame.to_csv(extension / f"{key}.csv", index=False)
    (extension / "run_summary.json").write_text(json.dumps(summary))
    for name in OUTPUT_FILES:
        (extension / name).write_text("test")
    catalogs = []

    def mock_macro(csv, image, **kwargs):
        image.write_bytes(b"test")

    def mock_notebook(staging, *args, **kwargs):
        name = (
            "cost_tour.ipynb"
            if (staging / "cost_baseline.csv").is_file()
            else "data_tour.ipynb"
        )
        path = staging / name
        path.write_text("{}")
        return path

    def mock_chartbook(staging, destination, command, *, reviewed=False):
        assert not reviewed
        catalog = tomllib.loads((staging / "chartbook.toml").read_text())
        catalogs.append(catalog)
        for section in ("dataframes", "charts", "notebooks"):
            for item in catalog[section].values():
                assert (staging / item["path"]).is_file()
        destination.mkdir(parents=True)
        (destination / "index.html").write_text("test")

    monkeypatch.setattr("gkx_report.write_macro_importance_chart", mock_macro)
    monkeypatch.setattr("gkx_report._notebook", mock_notebook)
    monkeypatch.setattr("gkx_report._cost_notebook", mock_notebook)
    monkeypatch.setattr("gkx_report._chartbook_build", mock_chartbook)
    site = tmp_path / "site"
    write_site(aggregate, ROOT / "chartbook.toml", site)
    assert len(catalogs) == 2 and "transaction_costs" not in catalogs[0]["dataframes"]
    assert set(catalogs[1]["dataframes"]) == set(COST_DATAFRAMES)
    index = (site / "index.html").read_text()
    refs = re.findall(r'href="([^"]+)"', index)
    assert refs and all((site / name).is_file() for name in refs)
    with ZipFile(site / "transaction_costs" / "cost_tour.zip") as bundle:
        assert set(bundle.namelist()) == {"cost_tour.ipynb", *COST_TOUR_INPUTS}
    assert not (site / "cost_review").exists()
