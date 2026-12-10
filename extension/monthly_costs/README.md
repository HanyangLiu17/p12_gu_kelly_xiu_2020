# Monthly transaction costs: final v3 analysis and reproduction

**Final handoff received and independently reconciled to the v3 `appendix`
publication in [PR #5](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/5).**
See [results](RESULTS.md), [handoff audit](HANDOFF_AUDIT.md), and the
machine-readable outputs. The original preview remains local and is not used
for any final v3 estimate.
This is a follow-up to [Sally's average-cost estimates](../average_costs/RESULTS.md).
The original estimates use v1 Table 8 aggregates; the
[v3 refresh](../average_costs/v3/RESULTS.md) uses the new Table 8. This module uses monthly
returns and trades, so it can evaluate changes in volatility, Sharpe, drawdown
and cumulative performance as well as the arithmetic mean.

## Research design

Fix the four methods using the original published 1987–2016 Table 7 decile-spread
Sharpe rankings: NN4 and NN3 are the strongest value-weighted portfolios; ENet+H
and OLS-3+H are the weakest. These are `NN4`, `NN3`, `ENet` and `OLS-3` in the
replication outputs. Evaluate the original sample (1987-01–2016-12) and the
update (2017-01–2025-12), separately for value weighting (`VW`) and equal
weighting (`EW`). The primary interpretation is value-weighted. Use the same
source run for all models and both periods. Model selection is based on the
published paper rather than on our observed cost-adjusted results.

The pre-specified scenarios are 0, 5, 10, 25 and 50 basis points per dollar
traded, as in the team's existing extension proposal. For month `t`, the fee
and net return are

```text
traded_fraction[t] = sum(abs(target_weight - drifted_previous_weight))
fee[t] = (cost_bps / 10_000) * traded_fraction[t]
net_return[t] = gross_return[t] - fee[t]
```

Here each long-short spread has one dollar long and one dollar short per dollar
of reference strategy capital. `traded_fraction` covers purchases and sales on
both legs, measured relative to that capital. Upstream turnover already accounts
for return-induced weight drift. The v2 upstream function reports one-way
turnover (one-half of that absolute-weight-change sum), so multiply by two. For
v1 exports confirmed to report buys plus sells, the multiplier is one. The
operator must explicitly supply the verified convention; the program does not
guess it from the numbers. The v3 exports additionally provide explicit
`full_turnover` and `full_turnover_pct`; the code checks their agreement with the
declared convention and uses those values directly without doubling again.
This is a fixed-trade proportional cost experiment:
the fee does not alter future forecasts or holdings, and the analysis excludes
borrow fees, financing, spread estimation, market impact and taxes.

## Required input files

All nine files must come from one *combined historical run*, not from different
profiles or from the public v1 aggregates mixed with newer monthly files. The
replication team should supply the unrounded direct exports and the exact
code/run identifier and turnover convention. The four chosen models and both
weightings must be present. Extra models and deciles in the original exports
are accepted and do not enter this analysis.

```text
_data/monthly_cost_handoff/
    run_summary.json
    original/
        portfolio_monthly.csv
        turnover_monthly.csv
        forecast_counts.csv
        table_08.csv
    update/
        portfolio_monthly.csv
        turnover_monthly.csv
        forecast_counts.csv
        table_08.csv
```

| Input | Required columns or fields |
| --- | --- |
| `run_summary.json` | `sample`, `profile`, `committed_end_return`, `periods.{original,update}.{first_return,last_return,forecast_months}` |
| `portfolio_monthly.csv` | `target_date`, `model`, `weighting`, `decile`, `excess_return`, `weight_coverage`, `min_leg_weight_coverage`, `n_stocks`, `n_stocks_observed` |
| `turnover_monthly.csv` | `target_date`, `model`, `weighting`, `turnover`, `lagged_weight_coverage`; final v3 also requires `full_turnover` |
| `forecast_counts.csv` | `target_date`, `model`, `forecast_rows`, `finite_forecasts`, `realized_returns`, `eligible`, `realized` |
| `table_08.csv` | `model`, `weighting`, `mean_ret_pct`, `turnover_pct`, `months`, `turnover_months`; final v3 also requires `full_turnover_pct` |

Dates are return-month ends. The input `excess_return` (for `decile == H-L`),
`turnover` and all coverage variables are decimals. Table 8 is in percentage
units. Counts are integers. A source value that is genuinely missing remains
missing: particularly the original first rebalancing date, for which no prior
positions may exist. January 2017 uses prior December holdings when the
replication supplied them.

The adapter rejects duplicate keys, incorrect calendars, incomplete forecasts,
inconsistent counts, unsupported coverage, negative turnover and Table 8
discrepancies. It reconciles the native monthly means and counts separately
before restricting all comparisons to a common calendar (absolute tolerance
`1e-8` percentage points for unrounded aggregate means, exact integer counts).
It saves the SHA-256 of each consumed input. Counts and hashes validate this
handoff's integrity and consistency; they cannot prove the exact individual
stock membership or identify the generating turnover formula. Confirm those
properties from the provider's pinned source and run provenance.

## Run today without historical data

Use the repository's normal Python 3.12 environment. No new packages are required.

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q tests/test_gkx_monthly_costs.py
uv run --locked python -m doit monthly_costs_demo
```

Open `_output/monthly_cost_fixture/results/RESULTS.html`. The fixture has six
months in each sample, all four models and both weightings, and a missing
original inception turnover. Its files and charts explicitly say synthetic.
It is only a calculation/integration check and is not a replication result.

## Reproduce the final historical analysis

Keep the nine files from `gkx_handoff_final_v3.zip` locally (not in Git).
The pinned publication commit is `0256d3f74c2dbc5b945556d3f758e75fdcffe826`.
Use the actual one-way convention confirmed by the v3 fields and their source.
First run the full aggregate audit (no model fitting):

```bash
uv run --locked python -m doit audit_final_handoff cost_handoff=_data/monthly_cost_handoff cost_source_ref=0256d3f74c2dbc5b945556d3f758e75fdcffe826 cost_audit_output=_output/v3_handoff_audit.json
```

It reproduces the published Table 7 and the reconstructible Table 8 fields,
checks the 13-model coverage, H-L identities, full-turnover convention and
all-model cost summaries. The aggregate handoff cannot independently verify
the underlying stock-level panel, factor regressions or training checkpoints.
Then run the four-model monthly extension:

```bash
uv run --locked python -m doit monthly_costs cost_handoff=_data/monthly_cost_handoff turnover_units=one-way cost_source_ref=0256d3f74c2dbc5b945556d3f758e75fdcffe826 cost_output=_output/monthly_costs_v3
```

The independent script is also available, including on a Python environment
that has pandas, NumPy and Matplotlib but does not have PyDoit:

```bash
python src/gkx_monthly_costs.py --handoff _data/monthly_cost_handoff --out _output/monthly_costs_v3 --turnover-units one-way --source-ref 0256d3f74c2dbc5b945556d3f758e75fdcffe826
```

Neither command trains a model, requests compute nodes, opens a database
connection, or downloads WRDS data. If the confirmed convention is total trade
volume, use `buys-plus-sells` instead. Invalid or absent inputs stop execution.
Do not label the fixture or a partial diagnostic run as historical.

For the team's earlier v1 preview handoff, explicitly enable preview mode and
use a separate output path. Its turnover is the v1 buys-plus-sells convention;
check the final handoff's convention independently. For example:

```bash
python src/gkx_monthly_costs.py --handoff _data/gkx_handoff_preview_v1 --out _output/monthly_costs_preview_v1 --turnover-units buys-plus-sells --source-ref v1-course-preview --preview
```

The equivalent PyDoit setting is `cost_preview=1`. A provider notice named
`README_PREVIEW_NOTICE.txt` requires explicit preview mode, and output metadata
prevents mixing synthetic, preview and final results or different input hashes
in the same output directory. Use a new output path for the final handoff.

## Outputs and interpretation

| File | Purpose |
| --- | --- |
| `cost_monthly.csv` | Monthly gross, total traded fraction, cost drag, net return, coverage and common-month flags for all five scenarios |
| `cost_summary.csv` | 80 model/weighting/period/scenario statistics, with return and Sharpe ranks, mean return, annualized Sharpe, drawdown, break-even and path status |
| `cost_paths.csv` | Time-indexed illustrative wealth and drawdown, preserving missing months |
| `turnover_performance.csv`, `turnover_return_association.csv` | Descriptive turnover, gross performance, family/depth and cross-model correlations |
| `flat_signal_diagnostic.csv` | Counts of months with identical stock forecasts, retained in the fixed-strategy comparison |
| `table8_reconciliation.csv`, `cost_run_summary.json` | Mean/count reconciliation and exact input receipts |
| `net_sharpe_sensitivity.png`, `cumulative_wealth.png`, `turnover_performance.png` | Three labeled charts for presentation and later report/ChartBook integration |
| `RESULTS.html`, `RESULTS.md` | Human-readable local results, definitions and links |

Use the intersection of months with finite gross returns and turnover for
every analyzed model and both weighting schemes within each sample, including
at zero cost. The raw zero-cost monthly output still recovers the gross returns
on their original observation set. The reported sample sizes distinguish gross,
turnover, paired, and common months. Sharpe is monthly arithmetic mean divided
by sample standard deviation, times `sqrt(12)`; undefined zero-variance cases
are left missing. Break-even bps sets the arithmetic mean net return to zero
for nonnegative gross means and positive trading volume. It is not a claim of
statistical significance or a break-even terminal wealth calculation.

Illustrative wealth compounds `1 + net_return` from unit reference capital,
starting at the first common month of each period. Report both conventional
fractional drawdown and GKX's peak-to-trough cumulative log-return drawdown.
Whole-window wealth and drawdown are unavailable if a month is missing within
the common window or if a factor is nonpositive. Charts only show the observed
continuous prefix; they never bridge the gap. Cross-model correlations use
just four selected models per period and weighting and are descriptive.

In v3, the 359 original matched months start in February 1987 (January has
no prior turnover), the update contains 108 matched months, and neither
sample has internal gaps. ENet has 24 and 12 flat-signal months, respectively;
its returns and costs on those months are part of the deterministic upstream
portfolio rule, not evidence of informative stock ranking. The result is an
economic stress test, not a causal complexity experiment.

The checked-in four-model outputs are sanitized portfolio aggregates from the
final handoff. The raw nine-file handoff, licensed inputs, stock identifiers,
and credentials are not staged. Review the input hashes before replacement.
