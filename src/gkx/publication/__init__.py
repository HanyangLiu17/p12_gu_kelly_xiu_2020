"""Publish the exhibit catalog, captions, manuscript, notebook and offline results page."""

import base64
import json
import tomllib
from html import escape
from pathlib import Path

import pandas as pd

from .manuscript import _report
from .notebook import (
    _data_tour,
    show_accuracy as show_accuracy,
    show_coverage as show_coverage,
    show_portfolio as show_portfolio,
)


EXHIBITS = {
    "table_01": (
        "Table 1 · Individual-stock forecasting",
        "Pooled out-of-sample R-squared, in percent, for three size universes.",
    ),
    "table_03": (
        "Table 3 · Forecast comparison",
        "Paired Diebold-Mariano statistics from monthly cross-sectional loss differences.",
    ),
    "figure_04": (
        "Figure 4 · Importance by model",
        "Training-sample loss reductions, annual averages and within-model shares.",
    ),
    "figure_05": (
        "Figure 5 · Characteristic importance",
        "Average training-year ranks of 94 characteristics and the two-digit SIC block.",
    ),
    "table_04": (
        "Table 4 · Macroeconomic predictors",
        "Relative contributions within the eight macro-interaction blocks, in percent.",
    ),
    "table_05": (
        "Table 5 · Benchmark portfolios",
        "Portfolio-level predictive R-squared, in percent, for 30 predefined portfolios.",
    ),
    "table_07": (
        "Table 7 · Forecast-sorted portfolios",
        "Predicted and realized value-weighted decile returns, volatility and annualized Sharpe ratios.",
    ),
    "table_08": (
        "Table 8 · Long-short performance",
        "Drawdown, turnover, return and six-factor risk statistics under two weighting schemes.",
    ),
    "figure_09": (
        "Figure 9 · Cumulative returns",
        "Value-weighted upper and lower decile paths, S&P 500 excess return and recession dates.",
    ),
    "cost_summary": (
        "Extension table — Net returns and break-even costs",
        "Monthly gross and net means, annualized Sharpe ratios, peak-to-trough drawdown, dollar turnover and break-even cost on common months.",
    ),
    "cost_complexity": (
        "Extension figure — Model families and trading",
        "Average monthly gross return against purchases plus sales; neural-network labels give hidden-layer count.",
    ),
    "cost_sensitivity": (
        "Extension figure — Cost sensitivity",
        "Monthly mean return after deducting proportional costs from the same portfolio weights for each cost scenario.",
    ),
    "cost_paths": (
        "Extension figure — Cumulative net wealth",
        "NN3 portfolio wealth at each cost; the accompanying CSV contains every Table 8 strategy under both weighting schemes.",
    ),
    "table_coverage": (
        "Coverage by decade",
        "Eligible stock-months, unique stocks and observed shares before imputation.",
    ),
    "figure_coverage": (
        "Coverage by year",
        "Observed stock-month shares for each of 94 characteristics by formation year.",
    ),
}


CHART_UNITS = {
    "figure_04": "Within-model share",
    "figure_05": "Average rank",
    "figure_09": "Cumulative log excess return",
    "figure_coverage": "Share observed",
    "cost_complexity": "Percent per month",
    "cost_sensitivity": "Percent per month",
    "cost_paths": "Dollars per initial dollar",
}


def run_captions(folder, summary, coverage):
    """Describe what the current run actually shows, including missing observations."""
    notes = {}

    def cell(stem, index, row, column):
        return pd.read_csv(folder / f"{stem}.csv", index_col=index).at[row, column]

    def measured(stem, x, wording):
        if pd.notna(x):
            notes[stem] = wording.format(x)

    scores = summary.r2_oos_percent.dropna()
    if len(scores):
        notes["table_01"] = (
            f"{scores.idxmax()} has the highest pooled score ({scores.max():.3f}%)."
        )
    measured(
        "table_03",
        cell("table_03", 0, "OLS-3", "NN3"),
        "The OLS-3 versus NN3 statistic is {:.2f}; positive values favor NN3.",
    )
    measured(
        "table_05", cell("table_05", 0, "S&P 500", "NN3"), "The NN3 S&P 500 score is {:.2f}%."
    )
    measured(
        "table_07",
        cell("table_07", [0, 1], ("NN4", "H-L"), "SR"),
        "The NN4 high-minus-low annualized Sharpe ratio is {:.2f}.",
    )
    measured(
        "table_08",
        cell("table_08", [0, 1], ("VW", "Turnover(%)"), "NN3"),
        "The NN3 value-weighted strategy trades {:.2f}% of its capital per monthly rebalance on average.",
    )
    macro = pd.read_csv(folder / "table_04.csv", index_col=0)["NN3"].dropna()
    if len(macro):
        notes["table_04"] = (
            f"The largest NN3 macro share is {macro.idxmax()} ({macro.max():.1f}%)."
        )
    ranks = pd.read_csv(folder / "figure_05.csv").dropna(subset=["mean_annual_rank"])
    if len(ranks):
        first = ranks.sort_values("overall_order").iloc[0].variable
        notes["figure_05"] = (
            f"{first} is the first displayed characteristic in the cross-model ordering."
        )
    importance = (
        pd.read_csv(folder / "figure_04.csv")
        .query("model == 'NN3'")
        .dropna(subset=["importance_share"])
    )
    if len(importance):
        top = importance.loc[importance.importance_share.idxmax(), "variable"]
        notes["figure_04"] = f"{top} is the highest-share input for NN3."
    curve = (
        pd.read_csv(folder / "figure_09.csv")
        .query("model == 'NN4' and series == 'long'")
        .sort_values("date")
    )
    if len(curve):
        measured(
            "figure_09",
            curve.iloc[-1].cumulative_log_return,
            "The NN4 high-decile curve ends at {:.3f} cumulative log-return units.",
        )
    coverage_rate = coverage[["annual", "quarterly", "monthly"]].mean(axis=1).dropna()
    if len(coverage_rate):
        row = coverage_rate.idxmin()
        notes["table_coverage"] = (
            f"The lowest group-average coverage is {coverage_rate[row]:.1%} in the {int(coverage.loc[row,'decade'])}s; the remaining cells require imputation."
        )
    yearly = pd.read_csv(folder / "figure_coverage.csv", index_col=0).mean(axis=1).dropna()
    if len(yearly):
        notes["figure_coverage"] = (
            f"The least-covered formation year is {int(yearly.idxmin())}, with {yearly.min():.1%} of characteristic cells observed."
        )
    return {
        stem: (name, " ".join(filter(None, [description, notes.get(stem)])))
        for stem, (name, description) in EXHIBITS.items()
    }


def write_publication(outdir, metadata, summary):
    """Publish only aggregated CSVs and pages. Run after a complete exhibit render."""
    outdir = Path(outdir)
    debug = bool(metadata["fixture"])
    status = (
        "Synthetic data - pipeline demonstration"
        if debug
        else "Historical data - replication estimates"
    )
    first = pd.Timestamp(metadata["first_target"]).strftime("%Y-%m")
    last = pd.Timestamp(metadata["last_target"]).strftime("%Y-%m")
    subtitle = (
        f"{metadata['profile'].capitalize()} training profile | Return months {first} to {last}"
    )
    notes = [
        "Gu, Kelly and Xiu (2020), The Review of Financial Studies 33, 2223-2273. DOI 10.1093/rfs/hhaa009.",
        (
            "A seeded random stock panel and simulated market series exercise the entire workflow. "
            "These values cannot establish empirical forecasting or investment performance."
            if debug
            else "Stock and accounting observations come from WRDS. The data snapshot records the exact files and dates "
            "for the stock characteristics, aggregate market series and benchmark portfolios used in this run."
        ),
        (
            "Models fit expanding calendar-year training samples, select parameters on later validation months "
            "and predict the next out-of-sample calendar year. Portfolio weights use information at formation."
        ),
        (
            "Table 1 evaluates pooled stock forecast errors against a zero excess-return forecast. "
            "Annualized Sharpe ratios use monthly excess returns. The underlying CSVs retain unrounded values."
        ),
    ]
    scores = summary["r2_oos_percent"].dropna()
    if not scores.empty:
        best = scores.idxmax()
        notes.append(
            f"Across {len(summary)} models, the largest pooled stock-level R-squared in this run "
            f"is {scores[best]:.3f}% ({best}), using {int(summary.loc[best, 'n']):,} held-out stock-months."
        )
    coverage = pd.read_csv(outdir / "table_coverage.csv")
    checks = pd.read_csv(outdir / "validation.csv")
    passed = checks.status.eq("pass").sum()
    failed = checks.status.eq("outside tolerance").sum()
    notes.append(
        f"Coverage spans {len(coverage)} decade row(s). Of {len(checks)} checks, {passed} passed and "
        f"{failed} fell outside their prespecified tolerances. See validation.csv for denominators and scope."
    )
    metrics = coverage[["annual", "quarterly", "monthly"]]
    observed = metrics.mean(axis=1)
    if observed.notna().any():
        low = int(coverage.loc[observed.idxmin(), "decade"])
        notes.append(
            f"The lowest decade-average observed input share is {observed.min():.1%} "
            f"({low}s, equal weight on annual, quarterly and monthly feature groups). "
            "These missing cells enter the model at the cross-sectional median."
        )
    exhibits = run_captions(outdir, summary, coverage)
    _report(outdir, status, subtitle, notes, exhibits)
    _data_tour(outdir, status, subtitle)

    banner = f"<p><strong>{escape(status)}</strong> &middot; {escape(subtitle)}</p>"
    catalog = [
        f"<li><b>{escape(label)}</b> &nbsp; <a href='{stem}.pdf'>PDF</a> "
        f"&middot; <a href='{stem}.csv'>CSV</a><p>{escape(desc)}</p></li>"
        for stem, (label, desc) in exhibits.items()
    ]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>FINM 32800 · GKX exhibits</title><style>body{{font:1rem/1.5 system-ui,sans-serif;margin:auto;max-width:52rem;padding:2rem}}
a{{color:#15547c}}li{{margin:.9rem 0}}li p{{margin:.1rem 0}}h1{{font-family:Georgia,serif}}</style>
<main><h1>FINM 32800 · GKX replication</h1>{banner}<p><a href="report.pdf">Complete report (PDF)</a> &middot;
<a href="report.tex">LaTeX source</a> &middot; <a href="model_summary.csv">Model summary</a> &middot;
<a href="validation.csv">Validation against prespecified tolerances</a> &middot;\n<a href="cost_monthly.csv">Monthly trading-cost arithmetic</a> &middot;\n<a href="forecast_periods.csv">Forecast accuracy by sample period</a> &middot;
<a href="data_tour.ipynb">Executed data tour</a></p>
<ol>{"".join(catalog)}</ol></main></html>"""
    (outdir / "index.html").write_text(html, encoding="utf-8")
    (outdir / "README.md").write_text(
        f"# FINM 32800 Project 12\n\n**{status}**\n\n{subtitle}\n\n"
        + "\n\n".join(notes)
        + "\n\nRun `chartbook docs build site` in this directory to build the catalog. Open `index.html` "
        "for offline browsing or `report.pdf` for the complete report.\n",
        encoding="utf-8",
    )
    project = f"gkx_{metadata['data']}_{metadata['profile']}"
    manifest = [
        "[project]",
        f"id = {json.dumps(project)}",
        f"name = {json.dumps('GKX - ' + status)}",
        f"description = {json.dumps(subtitle)}",
        'requires_chartbook = "==0.5.1"',
    ]
    charts = outdir / "chart_views"
    charts.mkdir(exist_ok=True)
    registry = tomllib.loads(
        (Path(__file__).resolve().parents[3] / "chartbook.toml").read_text(encoding="utf-8")
    )
    for stem, (label, desc) in exhibits.items():
        manifest += [
            "",
            f"[dataframes.{stem}]",
            f"name = {json.dumps(label, ensure_ascii=False)}",
            f'path = "./{stem}.csv"',
            'format = "csv"',
            f"sources = {json.dumps(registry['dataframes'][stem]['sources'][1:] if not debug else ['Seeded synthetic stock and market panel'])}",
            f"docs = {json.dumps(desc)}",
        ]
        if stem in CHART_UNITS:
            # ChartBook copies each iframe to its site; embed its local PNG so that
            # the same view also opens after relocation or a completely offline build.
            png = base64.b64encode((outdir / f"{stem}.png").read_bytes()).decode("ascii")
            (charts / f"{stem}.html").write_text(
                f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(label)}</title>'
                f'<body style="font:14px system-ui;margin:8px">{banner}'
                f'<img style="max-width:100%;height:auto" alt="{escape(label)}" '
                f'src="data:image/png;base64,{png}"></body></html>',
                encoding="utf-8",
            )
            manifest += [
                "",
                f"[charts.{stem}]",
                f"name = {json.dumps(label, ensure_ascii=False)}",
                f'path = "./chart_views/{stem}.html"',
                f'dataframe = "{stem}"',
                f'units = "{CHART_UNITS[stem]}"',
                f"frequency = {json.dumps(registry['charts'][stem]['frequency'])}",
                f'observation_period = "{first} to {last} (forecast period)"',
                f"docs = {json.dumps(desc)}",
            ]
    for stem in sorted(registry["dataframes"].keys() - EXHIBITS.keys()):
        entry = registry["dataframes"][stem]
        sources = ["Seeded synthetic data"] if debug else entry["sources"][1:]
        manifest += [
            "",
            f"[dataframes.{stem}]",
            f"name = {json.dumps(entry['name'])}",
            f'path = "./{stem}.csv"',
            'format = "csv"',
            f"sources = {json.dumps(sources)}",
            f"docs = {json.dumps(entry['name'])}",
        ]
    manifest += [
        "",
        "[notebooks.data_tour]",
        'name = "Cleaned data and forecast evaluation"',
        'description = "Reproduce coverage, forecast accuracy and an NN4 portfolio month from aggregate outputs."',
        'path = "./data_tour.ipynb"',
    ]
    (outdir / "chartbook.toml").write_text("\n".join(manifest) + "\n", encoding="utf-8")
