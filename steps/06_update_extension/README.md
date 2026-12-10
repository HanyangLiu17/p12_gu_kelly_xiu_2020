# Step 6: Update and extend

Evaluate the appendix specification from January 2017 through December 2025 using the same model families. The [update exhibits](../../publication/p12/update) contain the updated tables and figures. All nine [update validation checks](../../publication/p12/update/validation.csv) pass.

## Transaction-cost study

- Apply 0, 5, 10, 25 and 50 bps per dollar traded to each month's gross portfolio return. The charge uses purchases plus sales per dollar of reference capital.
- Compare 12 value- and equal-weighted high-minus-low portfolios on common calendars of 359 months in the original period and 108 in the update. Use same-fee OLS-3 as the benchmark for incremental net performance.
- [Sally's average-cost calculation](../../src/gkx_average_costs.py) provides a check based on mean returns and turnover. The [monthly extension](../../extension/transaction_costs/README.md) uses realized monthly trade amounts to estimate net Sharpe, drawdown and wealth paths. Its [reconciliation](../../extension/transaction_costs/average_cost_reconciliation.csv) verifies 240 mean identities.

## Recorded result and handoff

At 50 bps, positive mean net returns for value-weighted portfolios fall from 7 of 12 in the original period to 2 of 12 in the update. In the eight strategies with no identified flat-signal months, the corresponding counts fall from 7 to 1. These estimates hold the strategy's trading decisions fixed and apply a proportional fee. The [findings](../../extension/transaction_costs/FINDINGS.md), [cost summary](../../extension/transaction_costs/cost_summary.csv) and [run metadata](../../extension/transaction_costs/run_summary.json) feed the final report in [Step 7](../07_prepare_submission/README.md).
