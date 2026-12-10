# Step 4: Generate out-of-sample forecasts

Use each annual fit to predict monthly stock excess returns in its forward evaluation window. Align each forecast with the realized return that follows it, then sort the eligible stocks into deciles. The portfolio studies use 12 models. Full OLS contributes to the stock prediction benchmark.

## Implementation and checks

- [The exhibit code](../../src/gkx_exhibits.py) evaluates predictions and portfolios. Table 1 uses zero excess return as the stock-level reference. Table 5 uses a portfolio mean estimated only from earlier observations.
- [The two-engine selection code](../../src/gkx_unified_selection.py) records annual choices. Its [benchmark policy](../../README.md#selection-and-benchmarks) explains the original-sample paper calibration and the use of pre-test validation for the update when comparable.
- For a new run, check evaluation dates, forecast coverage by model and any skipped or flat-signal months before aggregating.

## Recorded result and handoff

Use the [stock-level scores](../../publication/p12/original/table_01.csv) and [portfolio-level scores](../../publication/p12/original/table_05.csv) for [Step 5](../05_reproduce_results/README.md). The [verified monthly portfolio file](../../publication/p12/transaction_cost_inputs/monthly_portfolios.csv) and its [handoff audit](../../publication/p12/transaction_cost_inputs/handoff_audit.json) support the fee analysis in [Step 6](../06_update_extension/README.md).
