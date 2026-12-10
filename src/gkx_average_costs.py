"""Estimate average trading costs using the published Table 8 aggregates."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

COST_GRID = (0, 5, 10, 25, 50)
PERIODS = {"original": "1987–2016", "update": "2017–2025"}
WEIGHTS = {"VW": "Value weighted", "EW": "Equal weighted"}
WEIGHTING_NOTE = "All returns are monthly percentages. Drag is in percentage points."
MODEL_LABELS = {
    "OLS-3": "OLS-3+H",
    "ENet": "ENet+H",
    "GLM": "GLM+H",
    "GBRT": "GBRT+H",
}
PROJECT = "https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020"
V1_REF = "f0224ef3da8fc581cb3bc2e322bc1a4413322fd8"
FIELDS = [
    "model",
    "weighting",
    "mean_ret_pct",
    "turnover_pct",
    "months",
    "turnover_months",
]
TABLE_COLUMNS = {
    "model": "Model",
    "mean_gross_pct": "Gross %",
    "total_traded_pct": "Traded %",
    **{f"net_{bps}_bps_pct": f"Net @ {bps} bps %" for bps in COST_GRID[1:]},
    "break_even_bps": "Break-even bps",
    "gross_rank": "Gross rank",
    "rank_50_bps": "Rank @ 50 bps",
    "return_months": "Return months",
    "turnover_months": "Turnover months",
}


def estimate(table, turnover_units):
    """Apply a proportional charge to each strategy's reported average turnover."""
    has_full = "full_turnover_pct" in table.columns
    table = table[FIELDS + (["full_turnover_pct"] if has_full else [])].copy()
    if table.duplicated(["model", "weighting"]).any():
        raise ValueError("Table 8 contains duplicate model and weighting pairs")
    if not table.weighting.isin(WEIGHTS).all():
        raise ValueError("Expected VW and EW weighting labels")
    if turnover_units not in ("one-way", "buys-plus-sells"):
        raise ValueError("Unknown turnover convention")
    columns = ["mean_ret_pct", "turnover_pct", "months", "turnover_months"] + (
        ["full_turnover_pct"] if has_full else []
    )
    for name in columns:
        table[name] = pd.to_numeric(table[name], errors="raise")
    if not np.isfinite(table[columns]).all().all():
        raise ValueError(
            "Average returns, turnover and observation counts must be finite"
        )
    if (
        table.turnover_pct.lt(0).any()
        or table[["months", "turnover_months"]].le(0).any().any()
        or table[["months", "turnover_months"]].mod(1).ne(0).any().any()
    ):
        raise ValueError(
            "Expected nonnegative turnover and positive observation counts"
        )
    table = table.rename(
        columns={"mean_ret_pct": "mean_gross_pct", "months": "return_months"}
    )
    table.model = table.model.replace(MODEL_LABELS)
    converted = table.turnover_pct * (2 if turnover_units == "one-way" else 1)
    if has_full:
        if table.full_turnover_pct.lt(0).any() or not np.allclose(
            table.full_turnover_pct, converted, rtol=0, atol=1e-8
        ):
            raise ValueError(
                "full_turnover_pct disagrees with the declared turnover convention"
            )
        table["total_traded_pct"] = table.full_turnover_pct
    else:
        table["total_traded_pct"] = converted
    # Turnover is in percent of capital and returns are in percent per month.
    table["break_even_bps"] = 10_000 * table.mean_gross_pct.div(
        table.total_traded_pct.where(
            table.total_traded_pct.gt(0) & table.mean_gross_pct.ge(0)
        )
    )
    result = table.merge(pd.DataFrame({"cost_bps": COST_GRID}), how="cross")
    result["est_cost_drag_pp"] = result.total_traded_pct * result.cost_bps / 10_000
    result["est_mean_net_pct"] = result.mean_gross_pct - result.est_cost_drag_pp
    result["mean_return_rank"] = (
        result.groupby(["weighting", "cost_bps"])["est_mean_net_pct"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    return result


def comparison_table(scenarios):
    summary = scenarios.loc[scenarios.cost_bps.eq(0)].copy()
    summary = summary.rename(columns={"mean_return_rank": "gross_rank"})
    summary = summary[
        [
            "period",
            "weighting",
            "model",
            "mean_gross_pct",
            "total_traded_pct",
            "break_even_bps",
            "gross_rank",
            "return_months",
            "turnover_months",
        ]
    ]
    keys = ["period", "weighting", "model"]
    for bps in COST_GRID[1:]:
        sample = scenarios.loc[scenarios.cost_bps.eq(bps)]
        values = sample[keys + ["est_mean_net_pct", "mean_return_rank"]].rename(
            columns={
                "est_mean_net_pct": f"net_{bps}_bps_pct",
                "mean_return_rank": f"rank_{bps}_bps",
            }
        )
        summary = summary.merge(values, on=keys, validate="one_to_one")
    return summary.sort_values(
        ["period", "weighting", "rank_50_bps", "model"], ignore_index=True
    )


def write_figure(scenarios, target, profile=None):
    from matplotlib import colormaps

    figure = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, sharex=True)
    models = sorted(scenarios.model.unique())
    colors = dict(zip(models, colormaps["tab20"].colors, strict=False))
    for i, (period, years) in enumerate(PERIODS.items()):
        for j, (weighting, label) in enumerate(WEIGHTS.items()):
            ax = axes[i, j]
            sample = scenarios.loc[
                scenarios.period.eq(period) & scenarios.weighting.eq(weighting)
            ]
            for model, series in sample.groupby("model"):
                ax.plot(
                    series.cost_bps,
                    series.est_mean_net_pct,
                    color=colors[model],
                    label=model,
                    marker="o",
                    markersize=2.5,
                    linewidth=1.5,
                )
            ax.axhline(0, color="0.6", linewidth=0.7, zorder=0)
            ax.set_xticks(COST_GRID)
            ax.set_title(f"{years} · {label}")
            ax.set_ylabel("Estimated net return (% per month)")
            ax.grid(axis="y", alpha=0.2)
            if i == 1:
                ax.set_xlabel("Cost per dollar traded (bps)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False)
    figure.suptitle(
        "Average sensitivity to trading costs"
        + (f" | Historical {profile}" if profile else "")
    )
    figure.savefig(target, dpi=170)


def render_report(
    summary,
    source_ref,
    input_digests,
    units,
    path,
    *,
    profile=None,
    explicit_full=False,
):
    source = f"{PROJECT}/tree/{escape(source_ref, quote=True)}/publication/p12"
    convention = (
        "Reported turnover is treated as purchases plus sales."
        if units == "buys-plus-sells"
        else "Reported one-way turnover is doubled to obtain purchases plus sales."
    )
    if explicit_full:
        convention = (
            "The explicit full turnover is checked and used as purchases plus sales."
        )
    turnover_note = (
        f"<p>The bundled v1 tables use the pre-v2 convention inferred from "
        f'<a href="{PROJECT}/pull/3">the replication pull request</a>, which lists '
        "the one-way correction as a v2 change.</p>"
        if units == "buys-plus-sells" and source_ref == V1_REF
        else ""
    )
    if explicit_full:
        turnover_note += "<p>The v3 full_turnover_pct column supplies total trading directly; the code verifies its agreement with the declared convention before calculating fees.</p>"
    vintage = (
        f"Historical {escape(profile)} profile. "
        if profile
        else "Historical replication. "
    )
    sections = []
    for period, years in PERIODS.items():
        for weighting, label in WEIGHTS.items():
            data = summary.loc[
                summary.period.eq(period) & summary.weighting.eq(weighting)
            ]
            best_gross = data.loc[data.gross_rank.eq(1), "model"].str.cat(sep=", ")
            best_net = data.loc[data.rank_50_bps.eq(1), "model"].str.cat(sep=", ")
            positive_zero = int(data.mean_gross_pct.gt(0).sum())
            positive_fifty = int(data.net_50_bps_pct.gt(0).sum())
            intro = (
                f"{positive_fifty} of {len(data)} strategies have positive "
                f"mean net returns at 50 bps, versus {positive_zero} before costs. "
                f"{escape(best_gross)} leads before costs, and "
                f"{escape(best_net)} leads at 50 bps."
            )
            display = data[list(TABLE_COLUMNS)].rename(columns=TABLE_COLUMNS)
            grid = display.to_html(
                index=False, border=0, float_format="%.3f", na_rep="—"
            )
            sections.append(
                f"<section><h2>{years} · {label}</h2><p>{intro}</p>"
                f'<div class="scroll">{grid}</div></section>'
            )
    all_sections = "\n".join(sections)
    hashes = "".join(
        f"<li>{escape(period)}/table_08.csv <code>{digest}</code></li>"
        for period, digest in input_digests.items()
    )
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GKX · Average transaction costs</title>
<style>
  body{{font:16px/1.55 system-ui,sans-serif;color:#202937;margin:32px auto;
        max-width:1240px;padding:0 24px}}
  h1{{line-height:1.15;margin:0 0 16px}} h2{{margin:32px 0 8px}}
  a{{color:#24577a}} section{{margin-bottom:28px}} .scroll{{overflow-x:auto}}
  table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}
  td,th{{padding:6px 9px;text-align:right;border-bottom:1px solid #dce3e9}}
  th{{background:#eff4f7}} th:first-child,td:first-child{{text-align:left}}
  figure{{margin:25px 0}} img{{width:100%;height:auto}} code{{overflow-wrap:anywhere}}
</style>
<h1>Average transaction costs across GKX portfolios</h1>
<p>{vintage} This report uses
<a href="{source}">the published Table 8 aggregates</a>.
{WEIGHTING_NOTE}</p>
<p>Estimated net return equals mean gross return minus reported monthly traded
capital multiplied by the proportional cost rate. {convention}
Break-even is the cost rate that reduces the estimated mean return to zero.
A dash indicates that the strategy was already unprofitable at zero cost,
or that no positive turnover was observed.</p>
{turnover_note}
<p>Return and turnover averages can cover different months. The deductions
and rankings are aggregate estimates. Full-feature OLS is absent from Table 8.
Monthly cost-adjusted Sharpe, drawdown, and wealth paths require monthly inputs.</p>
<figure><img src="cost_sensitivity.png"
 alt="Estimated average net returns at five trading cost levels in both samples">
 <figcaption>Estimated mean net returns under 0, 5, 10, 25 and 50 bps.</figcaption>
</figure>
<p><a href="average_cost_summary.csv">Summary CSV</a> ·
<a href="average_cost_scenarios.csv">All scenarios CSV</a></p>
{all_sections}
<details><summary>Input SHA-256 checksums</summary><ul>{hashes}</ul></details>
</html>
"""
    path.write_text(html, encoding="utf-8")


def write_markdown(
    summary,
    source_ref,
    units,
    path,
    *,
    profile=None,
    explicit_full=False,
    input_digests=None,
):
    convention = (
        "The published turnover column is treated as buys plus sells."
        if units == "buys-plus-sells"
        else "The reported one-way turnover is doubled to calculate buys plus sells."
    )
    if explicit_full:
        convention = (
            "Use the explicit full turnover, reconciled with the specified convention."
        )
    lines = [
        "# Average transaction cost estimates",
        "",
        "This aggregate extension applies 0, 5, 10, 25, and 50 bps of",
        "proportional costs to the 12 portfolios in the",
        f"[published Table 8 aggregates]({PROJECT}/tree/{source_ref}/publication/p12).",
        "It covers both samples and weighting schemes using existing results.",
        (
            f"Source profile: `{profile}`."
            if profile
            else "Source is identified by the commit above."
        ),
        "",
        "| Sample | Weighting | Positive gross | Positive at 50 bps | 50 bps leader |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for period, years in PERIODS.items():
        for weight, label in WEIGHTS.items():
            group = summary.loc[
                summary.period.eq(period) & summary.weighting.eq(weight)
            ]
            best = group.loc[group.rank_50_bps.eq(1), "model"].str.cat(sep=", ")
            net = group.net_50_bps_pct.max()
            gross_count = int(group.mean_gross_pct.gt(0).sum())
            net_count = int(group.net_50_bps_pct.gt(0).sum())
            lines.append(
                f"| {years} | {label} | {gross_count}/{len(group)} | "
                f"{net_count}/{len(group)} | {best} ({net:.2f}% per month) |"
            )
    lines.extend(
        [
            "",
            "![Average net return across cost scenarios](cost_sensitivity.png)",
            "",
            "[Portfolio summary](average_cost_summary.csv) · "
            "[All cost scenarios](average_cost_scenarios.csv)",
            "",
            "Estimated net return is mean gross return less the proportional cost",
            "rate times mean monthly traded capital. Break-even cost is the rate",
            "that reduces the estimated mean net return to zero.",
            convention,
        ]
    )
    if source_ref == V1_REF and units == "buys-plus-sells":
        lines.extend(
            [
                f"[PR #3]({PROJECT}/pull/3) lists one-way turnover as a v2 correction,",
                "so these v1 estimates use the reported turnover as total trading.",
            ]
        )
    if explicit_full:
        lines.extend(
            [
                "The verified `full_turnover_pct` field supplies total trading directly.",
                "Both turnover definitions are checked for agreement before calculating fees.",
            ]
        )
    lines.extend(
        [
            "",
            "The gross return and turnover averages can cover different months.",
            "The CSVs record both month counts. These estimates cover mean returns",
            "and mean-return rankings. Monthly net Sharpe, drawdown, and wealth",
            "paths require monthly portfolio returns and turnover.",
            "The matched-month monthly extension is the source for exact net-performance statistics.",
            "",
            "To regenerate, run from the repository root:",
            "",
            "```bash",
            "python src/gkx_average_costs.py --publication publication/p12 \\",
            f"  --out _output/average_costs --turnover-units {units} \\",
            f"  --source-ref {source_ref}",
            "```",
            "",
        ]
    )
    if profile == "appendix" and explicit_full:
        lines.extend(
            [
                "In v3, the original mean-return window includes January 1987; turnover begins in February.",
                "This is a refresh of the earlier v1 aggregate result, not an additional model fit.",
                "",
            ]
        )
    if input_digests:
        lines += [
            "## Input SHA-256",
            "",
            *[
                f"- `{period}/table_08.csv`: `{digest}`"
                for period, digest in input_digests.items()
            ],
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--turnover-units", choices=("one-way", "buys-plus-sells"), required=True
    )
    parser.add_argument(
        "--source-ref", required=True, help="Commit of the published tables"
    )
    args = parser.parse_args()
    if (
        args.out.resolve() == args.publication.resolve()
        or args.publication.resolve() in args.out.resolve().parents
        or args.out.resolve() in args.publication.resolve().parents
    ):
        raise ValueError("Keep derived average costs separate from source publication")
    manifest_path = args.publication / "run_summary.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    profile = manifest.get("profile")
    if manifest and manifest.get("sample") != "Historical sample":
        raise ValueError(
            "Average historical results require an identified historical run"
        )
    estimates, digests = [], {}
    for period in PERIODS:
        path = args.publication / period / "table_08.csv"
        digests[period] = hashlib.sha256(path.read_bytes()).hexdigest()
        estimates.append(
            estimate(pd.read_csv(path), args.turnover_units).assign(period=period)
        )
    explicit_full = all("full_turnover_pct" in data for data in estimates)
    all_scenarios = pd.concat(estimates, ignore_index=True)
    summary = comparison_table(all_scenarios)
    receipt = {
        "profile": profile,
        "source_ref": args.source_ref,
        "turnover_units": args.turnover_units,
        "explicit_full_turnover": explicit_full,
        "table8_sha256": digests,
        "cost_bps": list(COST_GRID),
        "scenarios": len(all_scenarios),
        "calendar": "native Table 8 averages; may differ from matched-month calendar",
    }
    old_receipt = args.out / "average_cost_receipt.json"
    if args.out.is_dir() and any(args.out.iterdir()):
        if (
            not old_receipt.is_file()
            or json.loads(old_receipt.read_text(encoding="utf-8")) != receipt
        ):
            raise ValueError(
                "Use a new output directory to preserve earlier average-cost results"
            )
    args.out.mkdir(parents=True, exist_ok=True)
    all_scenarios.to_csv(args.out / "average_cost_scenarios.csv", index=False)
    summary.to_csv(args.out / "average_cost_summary.csv", index=False)
    write_figure(all_scenarios, args.out / "cost_sensitivity.png", profile)
    render_report(
        summary,
        args.source_ref,
        digests,
        args.turnover_units,
        args.out / "RESULTS.html",
        profile=profile,
        explicit_full=explicit_full,
    )
    write_markdown(
        summary,
        args.source_ref,
        args.turnover_units,
        args.out / "RESULTS.md",
        profile=profile,
        explicit_full=explicit_full,
        input_digests=digests,
    )
    old_receipt.write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Generated {len(summary)} portfolio-period rows "
        f"and {len(all_scenarios)} scenarios"
    )
    print(args.out.resolve() / "RESULTS.html")


if __name__ == "__main__":
    main()
