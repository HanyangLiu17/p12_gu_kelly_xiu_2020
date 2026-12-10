"""Build the P12 LaTeX report and ChartBook catalog from aggregate outputs."""

import argparse
import base64
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from textwrap import dedent

import nbformat
import pandas as pd
from nbclient import NotebookClient

from gkx_cost_report import CHARTS as COST_CHARTS
from gkx_diagnostics import MACRO_MODEL_LABELS, write_macro_importance_chart
from gkx_exhibits import MODEL_ORDER, _expected_portfolios
from gkx_panel import MACRO_PREDICTORS
from gkx_release import V4_EPOCH, write_stable_zip

TABLES = {
    "table_01": (
        "Table 1. Individual-stock forecast accuracy",
        "Compare each model against a zero excess-return forecast. Values are percentage points.",
    ),
    "table_03": (
        "Table 3. Diebold--Mariano statistics",
        "Positive statistics favor the column model on overlapping stock-months.",
    ),
    "table_04": (
        "Table 4. Macro predictor importance",
        "Each column reports shares of the combined macro ablation effect in percent. "
        "The grouped bars show the same shares in percent.",
    ),
    "table_05": (
        "Table 5. Bottom-up portfolio forecast accuracy",
        "Scores use an expanding mean of portfolio returns observed before each month. "
        "The paper leaves the benchmark estimation window unspecified. "
        "The CSV includes zero-benchmark scores for comparison.",
    ),
    "table_07": (
        "Table 7. Forecast-sorted value-weighted portfolios",
        "The high-minus-low row measures the return spread between the top and bottom deciles.",
    ),
    "table_08": (
        "Table 8. Long-short portfolio performance",
        "Drawdown reports both simple percentage wealth loss (Simple DD) and cumulative "
        "log-return drawdown (Log DD, GKX p. 2267, used for published Table 8 validation; "
        "Log DD can exceed 100 percent when cumulative log wealth declines by more than 1.0). "
        "Turnover reports both one-way (Table 8 replication convention) and full two-way "
        "traded dollars per dollar of strategy capital using prior holdings with at least "
        "95 percent of each leg's weight observed.",
    ),
    "table_costs": (
        "Extension Table. Transaction-cost adjusted performance (10 bps)",
        "Net returns deduct proportional trading costs per dollar of full two-way turnover "
        "on the common monthly calendar across models, alongside break-even cost in bps.",
    ),
    "table_coverage": (
        "Characteristic coverage by decade",
        "Shares use observed cells before imputation, with denominators reported by frequency.",
    ),
    "validation": (
        "Validation against prespecified targets",
        "The historical checks compare estimates with published values and independent return series.",
    ),
}
FIGURES = {
    "figure_04": "Figure 4. The largest ablation effects show which signals each model relies on.",
    "figure_05": "Figure 5. Darker cells indicate higher average annual importance ranks.",
    "figure_09": (
        "Figure 9. Cumulative log excess returns for the highest and lowest "
        "value-weighted forecast deciles and the S&P 500 benchmark."
    ),
    "figure_costs": (
        "Extension Figure. Net annualized Sharpe ratios across proportional trading cost "
        "scenarios (0 to 50 bps) and break-even costs by model."
    ),
    "figure_coverage": "Annual pre-imputation coverage by reporting frequency reveals gaps in source history.",
}
DATAFRAMES = {
    "forecast_accuracy": (
        "table_01.csv",
        "Stock forecast accuracy",
        "CRSP returns and monthly GKX forecasts",
    ),
    "forecast_comparisons": (
        "table_03.csv",
        "Forecast comparison tests",
        "CRSP returns and monthly GKX forecasts",
    ),
    "macro_importance": (
        "table_04.csv",
        "Macro predictor importance",
        "Welch–Goyal predictors and annual-model ablations",
    ),
    "portfolio_accuracy": (
        "table_05.csv",
        "Portfolio forecast accuracy",
        "CRSP, Compustat and Kenneth French",
    ),
    "decile_performance": (
        "table_07.csv",
        "Prediction-sorted portfolio returns",
        "CRSP returns and monthly GKX forecasts",
    ),
    "portfolio_risk": (
        "table_08.csv",
        "Portfolio risk and turnover",
        "CRSP returns and Kenneth French factor series",
    ),
    "transaction_costs": (
        "table_costs.csv",
        "Transaction-cost adjusted performance",
        "CRSP returns, monthly GKX forecasts, and full two-way turnover",
    ),
    "characteristic_importance": (
        "figure_04_data.csv",
        "Characteristic ablation shares",
        "CRSP/Compustat panel and annual model fits",
    ),
    "characteristic_ranks": (
        "figure_05_data.csv",
        "Characteristic importance ranks",
        "CRSP/Compustat panel and annual model fits",
    ),
    "cumulative_returns": (
        "figure_09.csv",
        "Cumulative returns",
        "CRSP, Welch–Goyal and FRED",
    ),
    "annual_coverage": (
        "coverage_yearly.csv",
        "Pre-imputation feature coverage",
        "CRSP and Compustat feature observations",
    ),
    "decade_coverage": (
        "table_coverage.csv",
        "Pre-imputation feature coverage by decade",
        "CRSP and Compustat feature observations",
    ),
    "validation": (
        "validation.csv",
        "Validation outcomes",
        "GKX published benchmarks and Kenneth French and Welch–Goyal references",
    ),
}
CHART_DATA = {
    "figure_04": "characteristic_importance",
    "figure_05": "characteristic_ranks",
    "table_04_chart": "macro_importance",
    "figure_09": "cumulative_returns",
    "figure_costs": "transaction_costs",
    "figure_coverage": "annual_coverage",
}
# Keep short display labels while preserving the full column names in exported data.
DISPLAY = {
    "r2_oos_pct": "OOS R2 (%)",
    "stock_months": "Stock-months",
    "reference_correlation": "Reference corr.",
    "adjusted_p_value": "Adj. p",
    "max_drawdown_pct": "Simple DD (%)",
    "max_log_drawdown_pct": "Log DD (%)",
    "max_one_month_loss_pct": "Max 1M loss (%)",
    "mean_ret_pct": "Mean (%)",
    "alpha_pct": "Alpha (%)",
    "alpha_t": "Alpha t",
    "r2_pct": "R2 (%)",
    "ir": "IR",
    "turnover_pct": "Turn. 1W (%)",
    "full_turnover_pct": "Turn. 2W (%)",
    "turnover_months": "Turn. mo.",
    "gross_mean_pct": "Gross (%)",
    "net_mean_pct": "Net (%)",
    "gross_sharpe": "Gross SR",
    "net_sharpe": "Net SR",
    "break_even_bps": "BE (bps)",
    "sharpe_rank": "Rank",
}
TOUR_INPUTS = (
    "coverage_yearly.csv",
    "table_01.csv",
    "table_05.csv",
    "table_08.csv",
    "table_costs.csv",
    "validation.csv",
)
SELECTION_DATAFRAMES = {
    "model_year_selection": (
        "model_year_selection.csv",
        "Source chosen for each model-year",
    ),
    "forecast_candidates": (
        "candidates.csv",
        "Both candidate fits and their quality checks",
    ),
    "comparison_to_paper": (
        "comparison_to_paper.csv",
        "Both estimates, selected forecasts and paper references",
    ),
    "stock_history_benchmark": (
        "stock_history_benchmark.csv",
        "Stock forecasts against prior historical means",
    ),
}

COST_TOUR_INPUTS = (
    "cost_baseline.csv",
    "cost_summary.csv",
    "benchmark_comparison.csv",
    "period_decomposition.csv",
    "flat_signal_diagnostic.csv",
    "robustness_model_status.csv",
    "robustness_summary.csv",
    "robustness_conditional.csv",
    "robustness_calendar.csv",
    "average_cost_reconciliation.csv",
    "run_summary.json",
)
COST_DATAFRAMES = (
    "cost_baseline",
    "cost_monthly",
    "cost_summary",
    "cost_paths",
    "turnover_performance",
    "turnover_return_association",
    "benchmark_comparison",
    "period_decomposition",
    "flat_signal_diagnostic",
    "flat_signal_performance",
    "robustness_model_status",
    "robustness_summary",
    "robustness_conditional",
    "robustness_calendar",
    "average_cost_reconciliation",
)


def _latex(text):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "–": "--",
        "−": "-",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def _table_for_report(key, frame):
    if key == "table_01":
        piv = frame.pivot(index="universe", columns="model", values="r2_oos_pct")
        row_order = [
            u for u in ("all", "top_1000", "bottom_1000") if u in piv.index
        ] + [u for u in piv.index if u not in {"all", "top_1000", "bottom_1000"}]
        col_order = [m for m in MODEL_ORDER if m in piv.columns] + [
            m for m in piv.columns if m not in MODEL_ORDER
        ]
        frame = piv.reindex(index=row_order, columns=col_order).reset_index()
    elif key == "table_03":
        piv = frame.pivot(index="row_model", columns="column_model", values="dm")
        row_order = [m for m in MODEL_ORDER if m in piv.index] + [
            m for m in piv.index if m not in MODEL_ORDER
        ]
        col_order = [m for m in MODEL_ORDER if m in piv.columns] + [
            m for m in piv.columns if m not in MODEL_ORDER
        ]
        frame = piv.reindex(index=row_order, columns=col_order).reset_index()
    elif key == "table_04":
        frame = frame.set_index("variable").reindex(MACRO_PREDICTORS).reset_index()
        frame["variable"] = frame["variable"].str.removeprefix("macro_")
        numeric = frame.select_dtypes(include="number").columns
        frame[numeric] = frame[numeric].where(frame[numeric].abs() >= 5e-4, 0.0)
        frame = frame.rename(columns=MACRO_MODEL_LABELS)
    elif key == "table_05":
        val_col = "prior_mean_r2_pct" if "prior_mean_r2_pct" in frame else "r2_oos_pct"
        piv = frame.pivot(index="portfolio", columns="model", values=val_col)
        expected = _expected_portfolios()
        row_order = [p for p in expected if p in piv.index] + [
            p for p in piv.index if p not in expected
        ]
        col_order = [m for m in MODEL_ORDER[1:] if m in piv.columns] + [
            m for m in piv.columns if m not in MODEL_ORDER[1:]
        ]
        frame = piv.reindex(index=row_order, columns=col_order).reset_index()
    elif key == "table_08":
        frame = frame.drop(
            columns=[
                "missing_months",
                "turnover_adjusted_months",
                "factor_months",
                "adjusted_months",
                "turnover_missing_months",
            ],
            errors="ignore",
        )
    elif key == "table_07":
        frame = frame.drop(
            columns=["min_leg_weight_coverage", "paired_pred_pct", "forecast_months"],
            errors="ignore",
        )
    elif key == "table_costs":
        levels = sorted(frame["cost_bps"].dropna().unique())
        shown = (
            10.0 if 10.0 in levels else (levels[1] if len(levels) > 1 else levels[0])
        )
        frame = frame.loc[
            frame["cost_bps"].eq(shown),
            [
                "weighting",
                "model",
                "months",
                "full_turnover_pct",
                "gross_mean_pct",
                "net_mean_pct",
                "gross_sharpe",
                "net_sharpe",
                "max_drawdown_pct",
                "break_even_bps",
                "sharpe_rank",
            ],
        ].copy()
        frame["sharpe_rank"] = frame["sharpe_rank"].map(
            lambda value: str(int(round(value))) if pd.notna(value) else "--"
        )
    return frame.rename(
        columns=lambda col: DISPLAY.get(
            col, col.replace("_", " ").title() if col.islower() else col
        )
    )


def _period_text(summary):
    values = {
        name: value
        for name, value in summary["r2_oos_pct"].items()
        if value is not None
    }
    if not values:
        return "Forecast scores were unavailable."
    best = max(values, key=values.get)
    return f"{best} had the highest pooled stock-level out-of-sample R2 ({values[best]:.2f} percentage points)."


def _update_text(manifest):
    """Compare the best tree and neural forecasts with the additive models."""
    periods = manifest["periods"]
    if "update" not in periods:
        return ""
    if manifest["profile"] not in {"course", "appendix"}:
        return (
            "Assessing whether the paper's forecasting advantage persisted "
            "requires full-window historical fits."
        )

    interaction = ("RF", "GBRT", "NN1", "NN2", "NN3", "NN4", "NN5")
    additive = ("OLS", "OLS-3", "PLS", "PCR", "ENet", "GLM")
    comparisons = {}
    for period in ("original", "update"):
        scores = periods[period]["r2_oos_pct"]
        if any(scores.get(model) is None for model in (*interaction, *additive)):
            return (
                "The comparison requires stock-level scores for all 13 models "
                "in both periods."
            )
        best_interaction = max(interaction, key=scores.__getitem__)
        best_additive = max(additive, key=scores.__getitem__)
        comparisons[period] = (best_interaction, best_additive, scores)

    first, first_base, original = comparisons["original"]
    last, last_base, updated = comparisons["update"]
    first_gap = original[first] - original[first_base]
    last_gap = updated[last] - updated[last_base]
    if first_gap > 0 and last_gap > 0:
        outcome = "The paper's ranking held in both periods on this forecast metric."
    elif first_gap > 0:
        outcome = (
            "The paper's ranking held in the original sample and disappeared "
            "in the update."
        )
    elif last_gap > 0:
        outcome = "The paper's ranking appeared in the update alone."
    else:
        outcome = (
            "An additive model matched or led the trees and neural networks "
            "in both periods."
        )
    return (
        f"{outcome} Across all stocks, the best tree or neural net scored "
        f"{original[first]:.3f}% ({first}) versus {original[first_base]:.3f}% "
        f"({first_base}) for the best additive model in the original sample. "
        f"The update scores were {updated[last]:.3f}% ({last}) and "
        f"{updated[last_base]:.3f}% ({last_base}), a gap of {last_gap:+.3f} "
        "percentage points. "
        "These are descriptive rankings by realized out-of-sample R2."
    )


def _component_grid_text(output):
    """Summarize the full-window comparison when its aggregate results exist."""
    path = output / "component_grid_sensitivity.csv"
    if not path.is_file():
        return ""
    comparison = pd.read_csv(path)
    year = int(comparison.first_test_year.unique().item())
    scored = int(comparison.scored_returns.unique().item())
    scores = comparison.pivot(index="model", columns="grid", values="oos_r2_pct")
    difference = scores.course - scores.appendix
    return (
        f"Using identical full training and validation windows for the {year} forecast, "
        f"the six-setting grid changed stock-level out-of-sample R2 by "
        f"{difference['PLS']:+.4f} percentage points for PLS and "
        f"{difference['PCR']:+.4f} percentage points for PCR, relative to the "
        f"100-setting grid ({scored:,} scored stock-months). "
        "This comparison covers the first forecast year and two component models."
    )


def _nn_ensemble_text(output):
    """Summarize the controlled ensemble comparison if it completed."""
    path = output / "nn_ensemble_sensitivity.csv"
    if not path.is_file():
        return "The effect of reducing the neural ensemble size remains unmeasured."
    comparison = pd.read_csv(path).set_index("ensemble_members")
    course, appendix = comparison.loc[3], comparison.loc[10]
    return (
        f"For the {int(course.first_test_year)} NN4 forecast, three members scored "
        f"{course.oos_r2_pct:.4f}% and ten scored {appendix.oos_r2_pct:.4f}% "
        f"over {int(course.scored_returns):,} stock-months. Adding seven members "
        f"changed out-of-sample R2 by {appendix.oos_r2_change_pp:+.4f} percentage "
        "points. Both fits use the same windows and selected course hyperparameters, "
        "and the larger ensemble includes the same first three members."
    )


def write_report(output, appendix=None):
    """Compile the single report using pipeline-produced tables and figures."""
    output = Path(output).resolve()
    manifest = json.loads((output / "run_summary.json").read_text())
    sample = manifest["sample"]
    periods = manifest["periods"]
    extension = output / "transaction_costs" / "extension_section.tex"
    unified = extension.is_file()
    body = [
        r"\documentclass[letterpaper]{article}",
        r"\usepackage[margin=0.85in]{geometry}",
        r"\usepackage{graphicx,booktabs,longtable,pdflscape}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\title{Empirical Asset Pricing via Machine Learning}",
        r"\author{FINM 32800 Project 12}",
        r"\date{" + _latex(sample) + "}",
        r"\begin{document}",
        r"\maketitle",
        "Gu, Kelly, and Xiu (2020) forecast next-month U.S. stock excess returns. "
        "The workflow builds a point-in-time panel, selects model settings chronologically, "
        "and aggregates stock forecasts to portfolios.",
        _latex(
            "The historical design uses CRSP, Compustat, Welch–Goyal, Kenneth French and FRED. "
            f"This run used the {sample.lower()} with the {manifest['profile']} model configuration."
        ),
        _latex(
            "Portfolio returns and paired forecasts are computed when each signed leg "
            "has observed outcomes for at least 95% of its formation weight. "
            "Observed positions are rescaled within each leg. Monthly evidence records "
            "coverage, formation forecasts and dropped months."
        ),
        _latex(_update_text(manifest)),
    ]
    graded_release = (output / "handoff_audit.json").is_file()
    if graded_release:
        # pdfTeX can otherwise derive its trailer ID from the working directory.
        body.insert(1, r"\ifdefined\pdftrailerid\pdftrailerid{}\fi")
        body.append(_latex(
            "The submission uses Ivonne Li's v4 estimates for both periods. "
            "The aggregate rebuild checks the released tables and reconstructs decile "
            "statistics, drawdowns, turnover and trading costs from the monthly handoff. "
            "The independent historical refit starts with the licensed stock-month panel."
        ))
    if "selection_policy" in manifest:
        selection = manifest["selection_policy"]
        body.extend(
            [
                r"\section*{Model-year selection}",
                _latex(selection["label"]),
                _latex(selection["description"]),
            ]
        )
        if (output / "model_year_selection.csv").is_file():
            recorded = pd.read_csv(output / "model_year_selection.csv")
            recorded["period"] = recorded.year.le(
                int(manifest["original_end"][:4])
            ).map({True: "Original", False: "Update"})
            counts = (
                recorded.groupby(["period", "source", "rule"])
                .size()
                .rename("model-years")
                .reset_index()
            )
            body.append(counts.to_latex(index=False, escape=True))
    if "snapshot_manifest" in manifest:
        body.insert(
            -1,
            _latex(
                "When a monthly outcome is missing for a delisting security, a complete "
                "daily return series through a CRSP CIZ terminal record (zero price or "
                "null volume and shares on the final delisting row) supplies the "
                "realized outcome. Other missing outcomes remain unobserved."
            ),
        )
    if manifest["profile"] == "diagnostic":
        body.insert(
            -1,
            _latex(
                "Diagnostic run. Each annual fit and validation uses at most 12,000 "
                "seeded stock-months, smaller grids, and one neural network per depth. "
                "All eligible held-out stocks were forecast. The comparisons "
                "show agreement with the paper under this configuration."
            ),
        )
    elif manifest["profile"] in {"course", "appendix"}:
        binary_mode = manifest.get("binary_mode", "zero_one")
        if manifest["profile"] == "appendix":
            profile_detail = (
                "Full training and validation windows under the GKX Table A.5 appendix "
                "hyperparameter specification: PLS and PCR dimensions 0 to 100, ENet "
                "(20 penalties) and standardized-spline GLM (15 penalties) with KKT "
                "stationarity checks, 300-tree random forests across depths 1 to 6 and "
                "feature counts 3, 5, 10, 20, 30 and 50, GBRT across 1 to 1,000 trees "
                "(255 histogram bins), and 10-member neural ensembles up to 100 epochs "
                "over 5 L1 penalties and 2 learning rates."
            )
        else:
            profile_detail = (
                "Full training and validation windows under the course configuration: "
                "PLS and PCR dimensions 0 to 100, ENet (12 penalties) and standardized-"
                "spline GLM (10 penalties) with KKT stationarity checks, 100-tree random "
                "forests across depths 2, 4 and 6 and feature counts 5, 15, 30 and 50, "
                "GBRT across 1 to 1,000 trees (255 histogram bins), and 5-member neural "
                "ensembles up to 60 epochs over 3 L1 penalties and 2 learning rates."
            )
        binary_note = (
            "binary indicators encoded in {0, 1}"
            if binary_mode == "zero_one"
            else f"binary indicator mode {binary_mode}"
        )
        body.insert(
            -1,
            _latex(
                f"{profile_detail} Feature preprocessing uses {binary_note}. "
                "Table 8 reports simple peak-to-trough wealth drawdown and both one-way "
                "and full two-way turnover. The extension specifies a separate cost "
                "grid applied per traded dollar."
            ),
        )
        if "selection_policy" in manifest:
            body.append(_latex("The appendix grid describes Ivonne’s candidates. Jerry’s candidates use his Midway configuration. The selection ledger records which supplied each annual forecast."))
        if grid_note := _component_grid_text(output):
            body.insert(-1, _latex(grid_note))
        if (
            manifest["profile"] == "course"
            or (output / "nn_ensemble_sensitivity.csv").is_file()
        ):
            body.insert(-1, _latex(_nn_ensemble_text(output)))
    for period, info in periods.items():
        folder = output / period
        section_header = [
            r"\section{" + _latex(period.title() + " period") + "}",
            r"\noindent "
            + _latex(
                f"Sample: {info['first_return']} through {info['last_return']} "
                f"({info['forecast_months']} months). {_period_text(info)}"
            ),
            r"\medskip",
        ]
        for table_index, (key, (title, caption)) in enumerate(TABLES.items()):
            if unified and key == "table_costs":
                continue
            raw = pd.read_csv(folder / f"{key}.csv")
            if key == "validation" and len(raw) > 40:
                raw["exhibit"] = raw.check.str.split(" / ", n=1).str[0]
                raw = raw.groupby(["exhibit", "status"]).size().unstack(fill_value=0)
                raw = raw.reset_index()
                caption += " The CSV contains every checked value and difference."
            frame = _table_for_report(key, raw)
            caption_text = _latex(caption)
            if key == "table_coverage":
                weakest = frame.loc[frame["Coverage Pct"].idxmin()]
                caption_text += " " + _latex(
                    f"The least-observed group was {weakest['Frequency']} in the "
                    f"{int(weakest['Decade'])}s ({weakest['Coverage Pct']:.1f}%)."
                )
            if key == "validation":
                caption_text += " " + _latex(matching_summary(info["validation"]))
            if key == "table_08" and "turnover_adjusted_months" in raw:
                caption_text += " " + _latex(
                    f"The median strategy has {raw.turnover_months.median():.0f} "
                    f"scored months and {raw.turnover_adjusted_months.median():.0f} "
                    "months with rescaled prior holdings."
                )
            latex = frame.to_latex(
                index=False,
                longtable=True,
                escape=True,
                na_rep="--",
                float_format="%.3f",
            )
            body += [
                r"\begin{landscape}",
                *(section_header if table_index == 0 else ()),
                r"\small",
                r"\subsection*{" + title + "}",
            ]
            if key != "table_04":
                body.append(r"\noindent " + caption_text)
            body.append(latex)
            if key == "table_04":
                write_macro_importance_chart(
                    folder / "table_04.csv",
                    folder / "table_04_chart.png",
                    label=f"{manifest['sample']} - {period}",
                )
                body += [
                    r"\begin{center}",
                    rf"\includegraphics[width=\linewidth,height=0.47\textheight,keepaspectratio]{{{period}/table_04_chart.png}}",
                    r"\end{center}",
                    r"\noindent " + caption_text,
                ]
            body.append(r"\end{landscape}")
        for key, caption in FIGURES.items():
            if unified and key == "figure_costs":
                continue
            if key == "figure_coverage":
                observed = pd.read_csv(folder / "coverage_yearly.csv")
                by_year = observed.groupby(["year", "frequency"])[
                    ["observed", "stock_months"]
                ].sum()
                rates = by_year.observed.div(by_year.stock_months).mul(100).unstack()
                if "quarterly" in rates:
                    start, end = rates.quarterly.iloc[[0, -1]]
                    caption += (
                        f" Quarterly coverage was {start:.1f}% in {rates.index[0]} "
                        f"and {end:.1f}% in {rates.index[-1]}. "
                        "Models rely more on imputed quarterly inputs in years "
                        "with lower coverage."
                    )
            body += [
                r"\begin{figure}[p]",
                r"\centering",
                rf"\includegraphics[width=\linewidth,height=0.82\textheight,keepaspectratio]{{{period}/{key}.png}}",
                r"\par\smallskip\small " + _latex(caption),
                r"\end{figure}",
            ]
    if unified:
        body += [r"\clearpage", r"\input{transaction_costs/extension_section.tex}"]
    if appendix:
        body.extend([r"\clearpage", appendix])
    body.append(r"\end{document}")
    report = output / "report.tex"
    report.write_text("\n\n".join(body) + "\n")
    latex_log = output / "latexmk.log"
    latexmk = shutil.which("latexmk")
    tex_env = os.environ.copy()
    if graded_release:
        tex_env.update(SOURCE_DATE_EPOCH=str(V4_EPOCH), FORCE_SOURCE_DATE="1", TZ="UTC")
    missing_format = False
    if latexmk:
        with latex_log.open("w") as log:
            result = subprocess.run(
                [
                    latexmk,
                    "-pdf",
                    "-g",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    report.name,
                ],
                cwd=output,
                env=tex_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode == 0 and (output / "report.pdf").is_file():
            return
        missing_format = "format file `pdflatex.fmt'" in latex_log.read_text(
            errors="replace"
        )
    tectonic = shutil.which("tectonic")
    if (not latexmk or missing_format) and tectonic:
        with latex_log.open("a") as log:
            result = subprocess.run(
                [tectonic, "-X", "compile", "--keep-logs", report.name],
                cwd=output,
                env=tex_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode == 0 and (output / "report.pdf").is_file():
            return
    raise RuntimeError(
        f"LaTeX compilation failed. Install a working TeX Live or Tectonic; see {latex_log}"
    )


def matching_summary(checks):
    """Summarize the validation result in sample context."""
    return (
        ", ".join(f"{count} {status}" for status, count in sorted(checks.items())) + "."
    )


def _execute_tour(notebook, staging, filename):
    """Run every cell with the locked interpreter, including on nodes without local TCP."""
    path = staging / filename
    for index, cell in enumerate(notebook.cells):
        cell.id = f"cell-{index:03}"
    nbformat.write(notebook, path)
    runner = Path(__file__).resolve().parents[1] / "scripts/team/catalogue.py"
    def run_without_socket():
        subprocess.run([sys.executable, str(runner), filename], cwd=staging, check=True)
    try:
        if hasattr(socket,"if_nameindex"):
            socket.if_nameindex()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1",0))
    except PermissionError:
        run_without_socket()
        return path
    try:
        NotebookClient(
            notebook, timeout=45, kernel_name="python3", record_timing=False,
            resources={"metadata": {"path": str(staging)}},
        ).execute()
    except (PermissionError, RuntimeError) as exc:
        if not isinstance(exc, PermissionError) and "before replying to kernel_info" not in str(exc):
            raise
        run_without_socket()
    else:
        nbformat.write(notebook, path)
    return path


def _notebook(staging, manifest, period, *, unified=False):
    """Build and execute the period's walkthrough from the catalog's aggregate data."""
    info = manifest["periods"][period]
    markdown = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    profile_notes = {
        "smoke": "The fixture uses synthetic data to exercise the pipeline.",
        "diagnostic": (
            "Annual training and validation each use up to 12,000 stock-months. "
            "Scores describe the diagnostic configuration."
        ),
        "course": (
            "Annual fits use the full training and validation panels and "
            "the reduced course hyperparameter grid."
        ),
        "appendix": (
            "Annual fits use the full training and validation panels and "
            "the GKX Table A.5 appendix hyperparameter grid with 10-seed neural ensembles."
        ),
    }
    notebook = nbformat.v4.new_notebook(
        cells=[
            markdown(
                "# P12 cleaned data and forecast tour\n\n"
                f"**{period.title()} period · {manifest['sample']}**\n\n"
                f"Return months span **{info['first_return']} to {info['last_return']}** "
                f"({info['forecast_months']} months). {_period_text(info)} "
                f"{profile_notes.get(manifest['profile'], '')}\n\n"
                "The examples follow characteristic coverage, stock forecasts, "
                "portfolio returns, and reference checks. "
                "[Gu, Kelly, and Xiu (2020)](https://doi.org/10.1093/rfs/hhaa009)"
            ),
            markdown(
                "## Set up the walkthrough\n\n"
                "Extract the notebook bundle and run it with the project's Python "
                "environment. The CSV files contain aggregate pipeline outputs "
                "for this period. The data directory can also point to the period "
                "folder under a local pipeline output."
            ),
            code(
                "import io\n"
                "from pathlib import Path\n\n"
                "from IPython.display import Image, display\n"
                "import matplotlib.pyplot as plt\n"
                "import pandas as pd\n\n"
                "data_dir = Path('.')\n\n"
                "def show_figure(fig):\n"
                "    buf = io.BytesIO()\n"
                "    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')\n"
                "    plt.close(fig)\n"
                "    display(Image(data=buf.getvalue()))"
            ),
            markdown(
                "## Check characteristic coverage\n\n"
                "Each panel row describes a security at month-end and its next-month "
                "return. CRSP supplies stock and market observations. Compustat "
                "fundamentals are joined using date-valid CCM links and filing lags. "
                "The model uses within-month ranks and fills missing ranks with the "
                "cross-sectional median. Coverage counts finite characteristic values "
                "before ranking and imputation.\n\n"
                "The file has one row per formation year and characteristic. "
                "Sum observed and possible feature cells before taking their ratio."
            ),
            code(
                dedent("""\
                coverage = pd.read_csv(data_dir / 'coverage_yearly.csv')
                assert not coverage.duplicated(['year', 'characteristic']).any()
                assert coverage['observed'].between(0, coverage['stock_months']).all()
                coverage_counts = coverage.groupby(['year', 'frequency'])[
                    ['observed', 'stock_months']
                ].sum()
                coverage_pct = 100 * coverage_counts['observed'].div(
                    coverage_counts['stock_months']
                ).unstack('frequency')
                coverage_pct.tail().round(1)
                """)
            ),
            code(
                dedent("""\
                fig, ax = plt.subplots(figsize=(8, 3))
                coverage_pct.plot(ax=ax, grid=True)
                ax.set(title='Coverage before imputation', xlabel='Formation year',
                       ylabel='Observed feature cells (%)', ylim=(0, 105))
                fig.tight_layout()
                show_figure(fig)
                """)
            ),
            markdown(
                "## Compare out-of-sample forecasts\n\n"
                "Models fit on earlier periods and are tested on later returns. "
                "Table 1 scores matched stock-months using "
                "$R^2_{\\mathrm{OOS}} = 1 - \\sum (r - \\hat{r})^2 / \\sum r^2$, "
                "where $r$ is the realized excess return. A negative value means the "
                "model's squared error exceeds that of forecasting zero. "
                "Large and small refer to the highest and lowest market caps at formation."
            ),
            code(
                dedent("""\
                scores = pd.read_csv(data_dir / 'table_01.csv')
                pooled = scores.loc[scores['universe'].eq('all')].set_index('model')
                scores_by_size = scores.pivot(
                    index='model', columns='universe', values='r2_oos_pct'
                ).sort_values('all', ascending=False)
                scores_by_size['All minus OLS-3 (pp)'] = (
                    scores_by_size['all'] - pooled.at['OLS-3', 'r2_oos_pct']
                )
                scores_by_size.round(3)
                """)
            ),
            code(
                dedent("""\
                fig, ax = plt.subplots(figsize=(8, 4))
                forecast_gap = scores_by_size['All minus OLS-3 (pp)'].sort_values()
                forecast_gap.plot.barh(ax=ax, color='#37649b')
                ax.set_xscale('symlog', linthresh=1)
                ax.axvline(0, color='#303030', linewidth=0.9)
                ax.set(title='Pooled stock forecast accuracy relative to OLS-3',
                       xlabel='Difference in out-of-sample R² (percentage points, symmetric log scale)',
                       ylabel='')
                ax.grid(axis='x', alpha=0.3)
                fig.tight_layout()
                show_figure(fig)
                """)
            ),
            markdown(
                "## Trace stock forecasts into portfolios\n\n"
                "Table 5 aggregates stock forecasts using portfolio weights and "
                "evaluates against an expanding mean computed from prior portfolio "
                "returns (`prior_mean_r2_pct`). Zero-benchmark scores are in "
                "`r2_oos_pct`. Table 8 sorts on forecasts and evaluates "
                "the highest-minus-lowest decile spread. A portfolio month requires "
                "observed outcomes for at least 95% of each leg's formation weight. "
                "Months with incomplete turnover coverage reduce the denominator "
                "for the turnover estimate."
            ),
            code(
                dedent("""\
                portfolios = pd.read_csv(data_dir / 'table_05.csv')
                references = ['S&P 500', 'SMB', 'HML', 'RMW', 'CMA', 'UMD']
                portfolios.loc[
                    portfolios['portfolio'].isin(references) & portfolios['model'].eq('OLS-3'),
                    ['portfolio', 'prior_mean_r2_pct', 'r2_oos_pct', 'months',
                     'reference_correlation'],
                ].round(3)
                """)
            ),
            code(
                dedent("""\
                risk = pd.read_csv(data_dir / 'table_08.csv')
                risk.loc[
                    risk['model'].isin(['OLS-3', 'RF', 'GBRT', 'NN3']) & risk['weighting'].eq('VW'),
                    ['model', 'mean_ret_pct', 'max_drawdown_pct', 'max_log_drawdown_pct',
                     'turnover_pct', 'full_turnover_pct', 'months', 'turnover_months'],
                ].round(2)
                """)
            ),
            markdown(
                "## Transaction-cost extension\n\n"
                "Each long-short strategy incurs proportional fees against full two-way "
                "traded dollars per dollar of capital ($r_{\\text{net},t} = r_{\\text{gross},t} "
                "- c \\cdot \\text{FullTurnover}_t$). Below are the 10 bps value-weighted "
                "results and break-even costs."
            ),
            code(
                dedent("""\
                costs = pd.read_csv(data_dir / 'table_costs.csv')
                costs.loc[
                    costs['weighting'].eq('VW') & costs['cost_bps'].eq(10.0),
                    ['model', 'full_turnover_pct', 'gross_mean_pct', 'net_mean_pct',
                     'gross_sharpe', 'net_sharpe', 'break_even_bps', 'sharpe_rank'],
                ].sort_values('sharpe_rank').round(2)
                """)
            ),
            markdown(
                "## Read the validation checks\n\n"
                "Each row compares an observed result with a reference using the "
                "stated rule and tolerance. Panel, calendar, and independent return "
                "checks assess the inputs. Published-exhibit checks apply to the "
                "original historical period. Read the model comparison together "
                "with the profile and any failed or missing checks."
            ),
            code(
                dedent("""\
                validation = pd.read_csv(data_dir / 'validation.csv')
                check_group = validation['check'].str.split(' / ', n=1).str[0]
                check_group = check_group.where(
                    check_group.str.match(r'(?i)^(table|figure)'), 'Data and coverage'
                )
                check_summary = pd.crosstab(check_group.rename('Check group'), validation['status'])
                check_summary
                """)
            ),
            code(
                dedent("""\
                unresolved = validation.loc[
                    validation['status'].ne('pass'),
                    ['check', 'observed', 'reference', 'tolerance', 'status'],
                ]
                print(f'{len(unresolved):,} checks outside tolerance or missing.')
                unresolved.head(10)
                """)
            ),
            markdown(
                "The complete lists are in `validation.csv` and the ChartBook catalog. "
                "The catalog also links the model comparisons, predictor importance, "
                "return paths, and the PDF report."
            ),
        ]
    )
    if unified:
        # The third catalog's notebook owns all cost analysis. The replication
        # notebook ends at portfolio construction and the paper checks.
        start = next(
            i
            for i, cell in enumerate(notebook.cells)
            if cell.cell_type == "markdown"
            and cell.source.startswith("## Transaction-cost extension")
        )
        notebook.cells[start : start + 2] = [
            markdown(
                "## Implementation costs\n\n"
                "The separate transaction-cost catalog starts from these same "
                "forecast-sorted portfolios. Its notebook walks through the "
                "full-turnover input and the common-calendar net-return engine."
            )
        ]
    return _execute_tour(notebook, staging, "data_tour.ipynb")


def _cost_notebook(staging):
    """Execute a portable walkthrough of the common, frozen portfolio-level input."""
    markdown = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    notebook = nbformat.v4.new_notebook(
        cells=[
            markdown(
                "# Transaction costs: cleaned aggregates and economic value\n\n"
                "The CSV bundle contains aggregate monthly forecast-sorted strategy "
                "returns and drift-adjusted full turnover from the same replication "
                "run. No stock-level data or model training are required for this tour. "
                "The official results are generated by the shared transaction-cost "
                "engine; this notebook illustrates the arithmetic and its implications."
            ),
            code(
                dedent("""\
            import pandas as pd
            import numpy as np
            from pathlib import Path
            from IPython.display import display
            data = Path(".")
            monthly = pd.read_csv(data / "cost_baseline.csv", parse_dates=["target_date"])
            keys = ["period", "weighting", "model", "target_date"]
            assert not monthly.duplicated(keys).any()
            assert monthly.traded_fraction.dropna().ge(0).all()
            monthly.groupby(["period", "weighting"]).agg(
                models=("model", "nunique"), months=("target_date", "nunique"),
                rows=("model", "size"), observed_turnover=("traded_fraction", "count")
            )
        """)
            ),
            markdown(
                "## A configurable proportional fee\n\n"
                "Full turnover counts both purchases and sales relative to reference "
                "capital. Use only the common months across all strategies and "
                "weighting schemes in a period. A 25 bps fee is 0.0025 per dollar "
                "traded; change the parameter below to see how mean return changes. "
                "An arbitrary fee is illustrative and does not overwrite the pipeline."
            ),
            code(
                dedent("""\
            fee_bps = 25
            matched = monthly.loc[monthly["comparable"]].copy()
            matched["fee"] = fee_bps / 10_000 * matched.traded_fraction
            matched["net"] = matched.gross_return - matched.fee
            means = matched.groupby(["period", "weighting", "model"])[
                ["gross_return", "traded_fraction", "fee", "net"]
            ].mean()
            assert np.allclose(means.net, means.gross_return - fee_bps/10_000*means.traded_fraction)
            (100*means).loc[(slice(None), "VW", slice(None)), :].round(3)
        """)
            ),
            markdown(
                "Check the result with the independently aggregated mean formula. "
                "This is a numerical consistency check using identical dates, not "
                "a competing analysis or a claim of exact replication."
            ),
            code(
                dedent("""\
            reconciliation = pd.read_csv(data / "average_cost_reconciliation.csv")
            assert reconciliation.passed.all()
            reconciliation.groupby("period").agg(
                checks=("passed", "count"),
                maximum_abs_error_pp=("difference_pp", lambda a: a.abs().max()),
            )
        """)
            ),
            markdown(
                "## Compare the fee scenarios and a simple benchmark\n\n"
                "The official summary also measures Sharpe and both drawdown "
                "conventions from monthly paths. Relative economic value must "
                "subtract OLS-3's net return under the same cost assumption. "
                "It can be positive even when both strategies lose money."
            ),
            code(
                dedent("""\
            summary = pd.read_csv(data / "cost_summary.csv")
            highest = summary.cost_bps.max()
            scores = summary.loc[summary.weighting.eq("VW") & summary.cost_bps.eq(highest),
                ["period","model","mean_net","net_sharpe","break_even_bps"]].copy()
            scores["mean_net"] *= 100
            display(scores.sort_values(["period", "net_sharpe"], ascending=[True,False]).round(3))
            compare = pd.read_csv(data / "benchmark_comparison.csv")
            cols = ["period","model","gross_premium","extra_turnover",
                    "net_premium","ci_lower","ci_upper","relative_break_even_bps","relative_status"]
            shown = compare.loc[compare.weighting.eq("VW") & compare.cost_bps.eq(highest), cols].copy()
            fields = ["gross_premium","extra_turnover","net_premium","ci_lower","ci_upper"]
            shown[fields] *= 100
            shown.round(3)
        """)
            ),
            markdown(
                "## Forecast ties and the limits of interpretation\n\n"
                "Flat-signal months remain in the fixed portfolio strategy. A "
                "deterministic tie-break does not demonstrate useful stock ranking, "
                "and a low measured turnover rate can be misleading. These scenario "
                "comparisons cannot measure heterogeneous spreads, market impact, "
                "financing, borrow fees or implementation capacity. The PDF report "
                "develops the original/update gross-return and cost-savings decomposition."
            ),
            code(
                dedent("""\
            flags = pd.read_csv(data / "flat_signal_diagnostic.csv")
            display(flags.loc[flags.weighting.eq("VW")])
            change = pd.read_csv(data / "period_decomposition.csv")
            change.loc[change.weighting.eq("VW") & change.cost_bps.eq(highest),
                       ["model","gross_change","cost_savings","net_change"]].assign(
                           gross_change=lambda a:100*a.gross_change,
                           cost_savings=lambda a:100*a.cost_savings,
                           net_change=lambda a:100*a.net_change
                       ).round(3)
        """)
            ),
            markdown(
                "## Robustness to flat forecast signals\n\n"
                "Keep all model forecasts as the primary analysis. The fixed subset "
                "of models with complete flags and no flat month anywhere in either "
                "period is a diagnostic on the original common calendar. The "
                "conditional checks evaluate each affected model against OLS-3 on its "
                "own selected dates and retain its actual trades. Their results do "
                "not constitute a new strategy or compare models on a common calendar."
            ),
            code(
                dedent("""\
            status = pd.read_csv(data / "robustness_model_status.csv")
            display(status)
            rob = pd.read_csv(data / "robustness_summary.csv")
            selected = rob.loc[rob.weighting.eq("VW") & rob.cost_bps.eq(highest),
                ["scope","period","models","common_months","positive_net_models",
                 "pearson_turnover_mean_return","spearman_turnover_mean_return"]]
            display(selected.round(3))
            attrition = pd.read_csv(data / "robustness_calendar.csv")
            display(attrition)
            cond = pd.read_csv(data / "robustness_conditional.csv")
            fields = ["period","model","condition","months","mean_traded_fraction",
                      "mean_net","net_premium","net_sharpe"]
            shown = cond.loc[cond.weighting.eq("VW") & cond.cost_bps.eq(highest), fields].copy()
            shown[["mean_traded_fraction","mean_net","net_premium"]] *= 100
            shown.round(3)
        """)
            ),
        ]
    )
    return _execute_tour(notebook, staging, "cost_tour.ipynb")


def _catalog_manifest(
    source, destination, *, extension=False, unified=False, selected=False
):
    """Retain a self-contained manifest subset for each site catalog.

    The root manifest is the registration source of truth. Generate a
    functional subset rather than pointing one period at unavailable tables.
    """
    text = source.read_text(encoding="utf-8")
    chunks = re.split(r"(?m)(?=^\[)", text)
    result = []
    for chunk in chunks:
        match = re.match(r"^\[([^\]]+)\]", chunk)
        key = match.group(1) if match else ""
        is_extension = (
            key == "notebooks.cost_tour"
            or key.startswith("charts.extension_")
            or key.startswith("dataframes.")
            and key.split(".")[-1] in COST_DATAFRAMES
        )
        old_cost = key in {"dataframes.transaction_costs", "charts.figure_costs"}
        if extension:
            keep = is_extension or key in {"", "project", "scripts"}
        else:
            keep = not is_extension and (not unified or not old_cost)
        if key.removeprefix("dataframes.") in SELECTION_DATAFRAMES:
            keep = selected and not extension
        if keep:
            result.append(chunk)
    destination.write_text("".join(result), encoding="utf-8")


def _chartbook_build(staging, output, command, *, reviewed=False):
    """Build a catalog and retain the source edition date in a reviewed release."""
    env = {**os.environ, "CHARTBOOK_TRUST": "all"}
    if reviewed:
        env.update(SOURCE_DATE_EPOCH=str(V4_EPOCH), TZ="UTC")
        # ChartBook derives asset freshness from the staged input file times.
        for path in staging.iterdir():
            os.utime(path, (V4_EPOCH, V4_EPOCH))
    subprocess.run(
        [
            command,
            "docs",
            "build",
            "--project-dir",
            str(staging),
            "--force-write",
            str(output),
        ],
        env=env,
        check=True,
    )
    if reviewed:
        index_file = output / "index.json"
        index = json.loads(index_file.read_bytes())
        index["generated_at"] = datetime.fromtimestamp(V4_EPOCH, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        index_file.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # This local Sphinx cache key records the temporary build directory.
        (output / ".buildinfo").unlink(missing_ok=True)


def _chart_html(staging, chart, image_path, caption):
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    (staging / f"{chart}.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>Research figure</title>"
        f'<img alt="{escape(caption)}" style="max-width:100%" '
        f'src="data:image/png;base64,{encoded}">',
        encoding="utf-8",
    )


def write_site(output, manifest_path, destination):
    """Build one catalog per replication period plus the shared cost study."""
    output = Path(output).resolve()
    destination = Path(destination).resolve()
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads((output / "run_summary.json").read_text())
    profile = manifest["profile"]
    extension = output / "transaction_costs"
    unified = (extension / "extension_section.tex").is_file()
    reviewed = (output / "handoff_audit.json").is_file()
    chartbook = Path(sys.executable).with_name(
        "chartbook.exe" if os.name == "nt" else "chartbook"
    )
    chartbook_command = str(chartbook) if chartbook.is_file() else "chartbook"
    destination.mkdir(parents=True, exist_ok=True)
    links = []
    selected = (
        "selection_policy" in manifest
        and (output / "model_year_selection.csv").is_file()
    )
    audit_files = dict(SELECTION_DATAFRAMES.values()) if selected else {}
    for filename, title in audit_files.items():
        shutil.copyfile(output / filename, destination / filename)
        links.append(f'<li><a href="{filename}">{escape(title)}</a></li>')
    for period in manifest["periods"]:
        with tempfile.TemporaryDirectory(prefix="gkx-chartbook-") as path:
            staging = Path(path) / f"gkx_{period}"
            staging.mkdir()
            for file, *_ in DATAFRAMES.values():
                if unified and file == "table_costs.csv":
                    continue
                shutil.copyfile(output / period / file, staging / file)
            for filename in audit_files:
                records = pd.read_csv(output / filename)
                if "period" in records:
                    include = records.period.eq(period)
                else:
                    info = manifest["periods"][period]
                    include = records.year.between(
                        int(info["first_return"][:4]), int(info["last_return"][:4])
                    )
                records.loc[include].to_csv(staging / filename, index=False)
            macro_csv = staging / "table_04.csv"
            macro = pd.read_csv(
                macro_csv, index_col="variable", dtype=str, keep_default_na=False
            )
            macro.reindex(MACRO_PREDICTORS).to_csv(macro_csv)
            macro_image = staging / "table_04_chart.png"
            write_macro_importance_chart(
                macro_csv, macro_image, label=f"{manifest['sample']} - {period}"
            )
            charts = {
                **{
                    chart: (output / period / f"{chart}.png", caption)
                    for chart, caption in FIGURES.items()
                    if not unified or chart != "figure_costs"
                },
                "table_04_chart": (macro_image, TABLES["table_04"][0]),
            }
            for chart, (image_path, caption) in charts.items():
                _chart_html(staging, chart, image_path, caption)
            _catalog_manifest(
                manifest_path,
                staging / "chartbook.toml",
                unified=unified,
                selected=selected,
            )
            (staging / "README.md").write_text(
                f"# {period.title()} period\n\n{manifest['sample']} "
                f"using the `{profile}` profile.\n",
                encoding="utf-8",
            )
            notebook = _notebook(staging, manifest, period, unified=unified)
            _chartbook_build(staging, destination / period, chartbook_command, reviewed=reviewed)
            names = [
                name for name in (*TOUR_INPUTS, *audit_files)
                if not (unified and name == "table_costs.csv")
            ]
            write_stable_zip(
                destination / period / "data_tour.zip",
                ((name, (staging / name).read_bytes()) for name in [notebook.name, *names]),
            )
        links.append(
            f'<li><a href="{period}/index.html">{period.title()} period</a> '
            f'· <a href="{period}/data_tour.zip">Download notebook and inputs</a></li>'
        )
    study_link = ""
    if unified:
        # One combined catalog keeps the original/update comparison and
        # its data lineage intact without duplicating tables across catalogs.
        with tempfile.TemporaryDirectory(prefix="gkx-cost-chartbook-") as path:
            staging = Path(path) / "gkx_costs"
            staging.mkdir()
            for key in COST_DATAFRAMES:
                shutil.copyfile(extension / f"{key}.csv", staging / f"{key}.csv")
            shutil.copyfile(
                extension / "run_summary.json", staging / "run_summary.json"
            )
            for chart, (_, caption) in COST_CHARTS.items():
                _chart_html(staging, chart, extension / f"{chart}.png", caption)
            _catalog_manifest(manifest_path, staging / "chartbook.toml", extension=True)
            (staging / "README.md").write_text(
                "# Transaction costs and the economic value of machine learning\n\n"
                f"{manifest['sample']}, {profile} profile. Browse the registered "
                "aggregate inputs, cost scenarios, derived summaries and graphics. "
                "The data-tour notebook is runnable without proprietary raw data. "
                "See the project PDF for economic interpretation.",
                encoding="utf-8",
            )
            notebook = _cost_notebook(staging)
            cost_dest = destination / "transaction_costs"
            _chartbook_build(staging, cost_dest, chartbook_command, reviewed=reviewed)
            for name in [
                "run_summary.json",
                "FINDINGS.md",
                "RESULTS.html",
                *(f"{chart}.png" for chart in COST_CHARTS),
                *(f"{key}.csv" for key in COST_DATAFRAMES),
            ]:
                # Keep a plain, stable download path for the generated narrative,
                # figures, and provenance outside ChartBook's rendered pages.
                shutil.copyfile(extension / name, cost_dest / name)
            write_stable_zip(
                cost_dest / "cost_tour.zip",
                ((name, (staging / name).read_bytes()) for name in (notebook.name, *COST_TOUR_INPUTS)),
            )
        study_link = (
            '<li><a href="transaction_costs/index.html">Transaction costs and economic value</a> '
            '· <a href="transaction_costs/RESULTS.html">Read economic findings</a> '
            '· <a href="transaction_costs/run_summary.json">Data lineage receipt</a> '
            '· <a href="transaction_costs/cost_tour.zip">Download notebook and inputs</a></li>'
        )
    shutil.copyfile(output / "report.pdf", destination / "report.pdf")
    shutil.copyfile(output / "run_summary.json", destination / "run_summary.json")
    label = f"{manifest['sample']} · {profile} profile"
    release_files = {}
    if (output / "handoff_audit.json").is_file():
        label = "Ivonne Li · v4 historical replication and update"
        release_files = {
            "replication_tables.xlsx": "Final replication tables (Excel, both periods)",
            "handoff_audit.json": "Monthly portfolio reconciliation",
            "validation_audit.json": "Validation against the paper and data checks",
        }
        for filename, title in release_files.items():
            shutil.copyfile(output / filename, destination / filename)
            links.append(f'<li><a href="{filename}">{title}</a></li>')
    finding = _update_text(manifest)
    if selected:
        finding = manifest["selection_policy"]["description"] + " " + finding
    (destination / "llms.txt").write_text(
        "# Empirical Asset Pricing via Machine Learning\n\n"
        f"> {label}\n\n"
        + "".join(
            f"- [{period.title()} period]({period}/index.html)\n"
            for period in manifest["periods"]
        )
        + "- [LaTeX report](report.pdf)\n"
        + "".join(f"- [{title}]({filename})\n" for filename, title in release_files.items())
        + "- [Sources and methods](run_summary.json)\n"
        + (
            "- [Transaction costs and economic value](transaction_costs/index.html)\n"
            if study_link
            else ""
        ),
        encoding="utf-8",
    )
    (destination / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>FINM 32800 Project 12</title>'
        f"<main><h1>Empirical Asset Pricing via Machine Learning</h1><p>{escape(label)}</p>"
        + (f"<p>{escape(finding)}</p>" if finding else "")
        + '<p><a href="report.pdf">LaTeX report (PDF)</a> | '
        '<a href="run_summary.json">Sources and methods</a></p><ul>'
        + "".join(links)
        + study_link
        + "</ul></main>"
    )


def main():
    """Render the requested aggregate deliverable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pdf", "site"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("chartbook.toml"))
    parser.add_argument("--site-dir", type=Path)
    args = parser.parse_args()
    if args.action == "pdf":
        write_report(args.output)
    else:
        if args.site_dir is None:
            parser.error("site requires --site-dir")
        write_site(args.output, args.manifest, args.site_dir)


if __name__ == "__main__":
    main()
