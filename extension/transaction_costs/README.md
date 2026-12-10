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
the original aggregate exhibits from the complete unrounded handoff. The aggregate handoff is packaged in `publication/p12/handoff/monthly_inputs.zip`.
The `review_tables` task restores its nine files, verifies each original v4 digest,
and recomputes the monthly portfolio statistics. Stock-level holdings and
training checkpoints require the licensed run.

The current pin uses Ivonne's final **v4** handoff (publication commit
`e5b1873fe26cdc06226003912b3afcdbb645f784`). All eight portfolio, turnover,
forecast-count and Table 8 CSVs across the two periods match v3 byte for byte.
The v4 source summary includes the full OLS correction and revised log-drawdown
validation (910 of 1,295 original-sample checks). Full OLS is not one of our
twelve portfolio strategies, so the Extension's numerical results are unchanged.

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

## Robustness to flat forecasts

All twelve portfolios remain in the primary analysis. A flat forecast assigns
the same prediction to every eligible stock; deterministic tie-breaking can
then produce long-short holdings without a cross-sectional ranking signal.

We use three complementary diagnostics, without changing holdings, historical
trades or the proportional cost assumption:

1. Classify each model over both periods using the observed monthly flat-signal
   flag. For the main robustness check, retain the fixed model set with complete
   flags and no observed flat forecast anywhere in either period. Reuse each
   period's full primary common calendar and calculate the same turnover/return
   associations, scenario success counts, net-return changes and NN4-versus-OLS-3
   comparisons. Unknown flags cannot qualify a model for this subset.
2. For affected models only, compare full, nonflat and nonflat-with-nonflat-prior
   months. The prior flag refers to the preceding calendar month across the
   original/update boundary. Benchmark each conditional model against OLS-3
   on exactly the same selected dates. These selected-date returns and fees are
   unchanged realized trades rather than a hypothetical cash position or a
   reoptimized strategy. Conditional samples differ across models.
3. Count the common months that remain if every model is required to be nonflat,
   including the stricter current-and-prior condition. This calendar check
   quantifies how deleting dates can select a different market regime; the
   date-trimmed sample is not used in the primary or fixed-subset results.

The model subset is a retrospective diagnostic of dependence on flat forecasts,
not an ex-ante model selection rule or a test of the upstream training process.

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
| `robustness_model_status.csv` | Flat-forecast status for every model across both periods, including unknown flags |
| `robustness_summary.csv` | Primary vs fixed never-flat model comparison for both weighting schemes and all fees, on the same dates |
| `robustness_conditional.csv` | Affected-model sensitivity across three conditions, with date-matched OLS-3 premiums |
| `robustness_calendar.csv` | Common-calendar attrition if all flat or transition months were omitted |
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
