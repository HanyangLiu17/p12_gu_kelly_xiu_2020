# Methodology

Use chronological training, validation, and out-of-sample testing. Reproduce
the original 1987-2016 out-of-sample evaluation before reporting the update.
The first 1987 split trains on target return months 1957-03 through 1974-12,
validates on 1975-01 through 1986-12 and tests on 1987-01 through 1987-12. The
training window expands annually and validation remains twelve years long.
Fit coefficients on training data alone; validation selects parameters without
being pooled back into estimation. All methods use the same original-WRDS
panel and evaluation stock-months.

The 13 methods are OLS with all predictors, OLS with three characteristics,
PLS, PCR, elastic net, spline GLM, random forest, boosted trees and one- through
five-layer neural networks. The committed estimation protocol records scaling,
Huber thresholds, tuning grids, ten-member neural ensembles and inference
choices before formal results. Assumptions not fully specified by the paper
are disclosed in that protocol and the README.

For Table 1, pool squared prediction errors against a zero excess-return
forecast. Form top/bottom capitalization cohorts before checking future return
availability. Table 3 compares common-sample monthly mean squared errors with
Newey-West inference and the stated multiple-comparison convention. Table 5
aggregates stock predictions with fixed, dated portfolio weights before
evaluating portfolio prediction R-squared. Replication and update tables remain
separate.

The transaction-cost extension first compares model complexity, turnover and
gross performance under the same portfolio-construction rules. For each
rebalancing date, calculate traded dollars relative to holdings after return
drift, with explicit long/short exposure and capital normalization. Deduct a
pre-specified basis-point cost per dollar traded and evaluate net performance
and break-even costs. The provisional grid is 0, 5, 10, 25 and 50 basis points,
subject to the documented consultation agreement. Zero cost must recover the
baseline; higher cost cannot increase a month's net return for fixed trades.

Prediction outputs identify stock by PERMNO and use target return months.
Returns and forecasts are decimals. Weight drift requires total simple returns;
the panel retains `realized_return` and `realized_risk_free` alongside excess
return `y_true`. Missing held returns require explicit handling before portfolio
performance is reported. A simplified proportional cost does not separately
estimate spreads, market impact or stock-borrowing fees.
