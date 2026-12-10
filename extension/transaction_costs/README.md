# Transaction-cost stress testing

Does the investment value of machine-learning return forecasts survive their
trading costs? This extension compares all twelve prediction-sorted portfolios
in GKX Tables 7–8 in both the original and updated samples, using a single
monthly analysis. The unrestricted OLS benchmark has no decile portfolios.

## Reproduce the study

```bash
uv sync --locked --python 3.12
uv run --locked python -m doit verify_cost_publication transaction_costs
uv run --locked python -m doit review_report review_site
```

This route only uses the reviewed portfolio-level snapshot. It does not load
licensed stock-level data or fit the historical models again. The output is
generated under `_output/transaction_costs/` and the reviewed report/site
under `_output/gkx-reviewed/` and `_output/reviewed-site/`. The full historical
pipeline in the root README builds the same extension from newly assembled
forecasts. Use a new output directory for an alternative scenario:

```bash
uv run --locked python -m doit transaction_costs cost_bps=0,10,30,60 cost_output=_output/cost_alternative
```

A [compact research summary](FINDINGS.md) with the default scenarios is staged
here for review. Regenerate it using `uv run --locked python -m doit cost_review_summary`
(the generated copy is in `_output/transaction_cost_review/`). Larger monthly
scenario and path tables are produced by the pipeline rather than committed twice.

## Input and provenance

[`publication/p12/transaction_cost_inputs/`](../../publication/p12/transaction_cost_inputs)
contains monthly long-short portfolio aggregates, not stock-level observations:
`monthly_portfolios.csv`, `manifest.json`, and `handoff_audit.json`. The manifest
identifies the source run, data/schema units, date ranges, forecast coverage and
hashes of the source files and published tables. The handoff audit reconstructs
the original aggregate exhibits from the complete unrounded handoff. The full
team handoff and raw licensed data stay outside Git. Validating aggregates does
not independently verify individual security holdings or training checkpoints.

One strategy invests +1 and -1 dollar in the two legs per reference capital
dollar. The input full-trading amount includes purchases and sales, after drift:

`net_return = gross_return - cost_bps / 10000 * traded_fraction`.

Returns and trading fractions in CSVs are decimal fractions. Fee rates are bps,
and display tables use monthly percent or percentage points as indicated. The
common calendar requires finite gross return and turnover for every strategy
and both weightings. Zero cost recovers the gross series even outside that
calendar. Unknown inception turnover is not a zero trade. No fee feeds back
into a subsequent portfolio weight. No short borrow, financing, market impact,
security-specific costs or cost-aware portfolio optimization is estimated.

## Generated data and exhibits

| File | Interpretation |
| --- | --- |
| `cost_baseline.csv` | Validated portfolio-level monthly inputs, coverage and matching flags |
| `cost_monthly.csv` | Gross, fee and net monthly returns per scenario |
| `cost_summary.csv` | Means, annualized volatility/Sharpe, ranks, drawdowns, cumulative returns, arithmetic absolute break-even |
| `cost_paths.csv` | Continuous unit-capital illustrative wealth and ordinary drawdown; invalid paths remain missing |
| `turnover_performance.csv`, `turnover_return_association.csv` | Model-family and within-NN comparisons; correlations across model averages |
| `benchmark_comparison.csv` | Net premiums vs same-fee OLS-3, gross premiums, extra trade and cost, relative crossings and classifications, paired HAC intervals |
| `period_decomposition.csv` | Update minus original mean gross, cost savings and net change on the same fee grid |
| `flat_signal_diagnostic.csv`, `flat_signal_performance.csv` | Flag prevalence and conditional summaries, without changing strategy or holdings |
| `average_cost_reconciliation.csv` | Independent average identity on exactly the same matched dates |
| `run_summary.json` | Source identity, scenario configuration and verification counts |
| `FINDINGS.md`, `extension_section.tex` | Findings and generated research chapter |

The six charts and corresponding registered tables are included in the executed
ChartBook cost data tour and LaTeX report. The relative threshold is the fee where
mean net returns of two strategies are equal; it may be unavailable, a crossing
from a negative to positive premium, or outside the tested range. It is not
an absolute profitability threshold. HAC uses three monthly lags where estimable;
the intervals are pointwise descriptions, not selection or causal tests. Keep
flat-signal months and document their deterministic ranking rule. Correlations
among model means are descriptive and cannot establish causality.

The original average-cost contribution and the monthly extension share one
numerical engine. The separate average formula is retained as a validation
check; version history documents development and authorship.
