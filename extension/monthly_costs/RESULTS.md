# Monthly transaction-cost analysis

Historical portfolio-level analysis using saved out-of-sample forecasts.

OLS-3+H, ENet+H, NN3 and NN4 were selected ex ante for this extension from the published paper's high/low portfolio Sharpe comparison. Rankings are descriptive, not a new model-selection exercise.

The cost grid is 0, 5, 10, 25 and 50 bps per dollar bought or sold. Costs use a fixed pre-cost trading path with one dollar long and one dollar short per unit of reference capital. No financing, short-borrow or price-impact model is included.

Source: 0256d3f74c2dbc5b945556d3f758e75fdcffe826; profile: appendix. Reported turnover convention: one-way; total-traded multiplier: 2.

Every model, weighting and cost rate uses the same paired months within each sample. Zero-cost rows preserve the original gross observations in the monthly file. Means/Sharpe use only common months. A gap inside the common window or a nonpositive wealth factor makes whole-window cumulative performance and drawdown unavailable; no missing return is imputed.

Sharpe uses sqrt(12) times the mean divided by sample standard deviation. Wealth compounds 1 + the excess-return spread after costs, starting at 1; these are illustrative fixed-exposure strategy returns. Max DD is a fractional peak-to-trough loss; the CSV also includes the paper's cumulative log-return drawdown. Break-even concerns arithmetic mean return, not terminal wealth or statistical significance.

Upstream Table 8 reconciliation: 80/80 checks passed. All nine input hashes are in cost_run_summary.json. Where supplied, full_turnover is used directly after checking it against the declared one-way/two-way convention and the full-turnover Table 8 means.

Original flat-forecast months (ENet+H: 24). The upstream strategy uses deterministic tie-breaking; these months do not demonstrate cross-sectional predictive skill. They remain in the pre-specified fixed-strategy comparison.

Update flat-forecast months (ENet+H: 12). The upstream strategy uses deterministic tie-breaking; these months do not demonstrate cross-sectional predictive skill. They remain in the pre-specified fixed-strategy comparison.

![Net Sharpe ratios use identical months at each cost level. Different slopes show the combined effect of trading intensity and variation in net returns.](net_sharpe_sensitivity.png)

Net Sharpe ratios use identical months at each cost level. Different slopes show the combined effect of trading intensity and variation in net returns.

![Illustrative wealth from the observed common window at 0 and 25 bps. A curve stops at an internal missing month or invalid wealth; omitted path statistics are not zero.](cumulative_wealth.png)

Illustrative wealth from the observed common window at 0 and 25 bps. A curve stops at an internal missing month or invalid wealth; omitted path statistics are not zero.

![Each point is one model in a fixed sample/weighting. Squares denote linear models, circles neural networks. Four selected models support a descriptive comparison only, not a causal statement about complexity.](turnover_performance.png)

Each point is one model in a fixed sample/weighting. Squares denote linear models, circles neural networks. Four selected models support a descriptive comparison only, not a causal statement about complexity.

## Original | Value weighted

Common months: 359/360. Returns are monthly percentages; all missing path metrics are shown as unavailable.

| Model | Cost (bps) | Months | Traded (%) | Gross/month (%) | Drag (pp/month) | Net/month (%) | Net Sharpe | Max DD (%) | Cumulative net (%) | Break-even (bps) | Sharpe rank | Path status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ENet+H | 0 | 359 | 278.178 | 0.630 | 0.000 | 0.630 | 0.336 | 76.338 | 345.589 | 22.646 | 4.000 | complete_common_window |
| NN3 | 0 | 359 | 278.629 | 2.206 | 0.000 | 2.206 | 1.247 | 30.054 | 135187.505 | 79.173 | 2.000 | complete_common_window |
| NN4 | 0 | 359 | 276.140 | 2.511 | 0.000 | 2.511 | 1.325 | 29.920 | 359486.774 | 90.928 | 1.000 | complete_common_window |
| OLS-3+H | 0 | 359 | 119.606 | 0.921 | 0.000 | 0.921 | 0.555 | 52.311 | 1409.866 | 77.021 | 3.000 | complete_common_window |
| ENet+H | 5 | 359 | 278.178 | 0.630 | 0.139 | 0.491 | 0.261 | 81.490 | 170.274 | 22.646 | 4.000 | complete_common_window |
| NN3 | 5 | 359 | 278.629 | 2.206 | 0.139 | 2.067 | 1.168 | 30.378 | 82637.399 | 79.173 | 2.000 | complete_common_window |
| NN4 | 5 | 359 | 276.140 | 2.511 | 0.138 | 2.373 | 1.252 | 30.190 | 221104.439 | 90.928 | 1.000 | complete_common_window |
| OLS-3+H | 5 | 359 | 119.606 | 0.921 | 0.060 | 0.861 | 0.519 | 53.726 | 1119.478 | 77.021 | 3.000 | complete_common_window |
| ENet+H | 10 | 359 | 278.178 | 0.630 | 0.278 | 0.352 | 0.187 | 85.526 | 63.806 | 22.646 | 4.000 | complete_common_window |
| NN3 | 10 | 359 | 278.629 | 2.206 | 0.279 | 1.927 | 1.089 | 30.701 | 50464.575 | 79.173 | 2.000 | complete_common_window |
| NN4 | 10 | 359 | 276.140 | 2.511 | 0.276 | 2.235 | 1.179 | 30.458 | 135884.675 | 90.928 | 1.000 | complete_common_window |
| OLS-3+H | 10 | 359 | 119.606 | 0.921 | 0.120 | 0.802 | 0.483 | 55.100 | 884.804 | 77.021 | 3.000 | complete_common_window |
| ENet+H | 25 | 359 | 278.178 | 0.630 | 0.695 | -0.065 | -0.035 | 93.119 | -63.708 | 22.646 | 4.000 | complete_common_window |
| NN3 | 25 | 359 | 278.629 | 2.206 | 0.697 | 1.509 | 0.852 | 31.663 | 11394.053 | 79.173 | 2.000 | complete_common_window |
| NN4 | 25 | 359 | 276.140 | 2.511 | 0.690 | 1.821 | 0.960 | 37.763 | 31363.421 | 90.928 | 1.000 | complete_common_window |
| OLS-3+H | 25 | 359 | 119.606 | 0.921 | 0.299 | 0.622 | 0.375 | 58.987 | 418.225 | 77.021 | 3.000 | complete_common_window |
| ENet+H | 50 | 359 | 278.178 | 0.630 | 1.391 | -0.761 | -0.401 | 98.108 | -97.103 | 22.646 | 4.000 | complete_common_window |
| NN3 | 50 | 359 | 278.629 | 2.206 | 1.393 | 0.813 | 0.458 | 42.327 | 859.644 | 79.173 | 2.000 | complete_common_window |
| NN4 | 50 | 359 | 276.140 | 2.511 | 1.381 | 1.130 | 0.596 | 61.000 | 2606.284 | 90.928 | 1.000 | complete_common_window |
| OLS-3+H | 50 | 359 | 119.606 | 0.921 | 0.598 | 0.323 | 0.195 | 68.130 | 77.255 | 77.021 | 3.000 | complete_common_window |

## Original | Equal weighted

Common months: 359/360. Returns are monthly percentages; all missing path metrics are shown as unavailable.

| Model | Cost (bps) | Months | Traded (%) | Gross/month (%) | Drag (pp/month) | Net/month (%) | Net Sharpe | Max DD (%) | Cumulative net (%) | Break-even (bps) | Sharpe rank | Path status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ENet+H | 0 | 359 | 255.510 | 1.978 | 0.000 | 1.978 | 1.069 | 58.856 | 53523.021 | 77.428 | 3.000 | complete_common_window |
| NN3 | 0 | 359 | 243.386 | 4.085 | 0.000 | 4.085 | 2.957 | 20.327 | 121357441.448 | 167.839 | 2.000 | complete_common_window |
| NN4 | 0 | 359 | 242.695 | 4.040 | 0.000 | 4.040 | 2.988 | 15.074 | 104943198.381 | 166.458 | 1.000 | complete_common_window |
| OLS-3+H | 0 | 359 | 110.851 | 1.471 | 0.000 | 1.471 | 0.847 | 59.948 | 9343.128 | 132.731 | 4.000 | complete_common_window |
| ENet+H | 5 | 359 | 255.510 | 1.978 | 0.128 | 1.851 | 1.000 | 59.935 | 34030.868 | 77.428 | 3.000 | complete_common_window |
| NN3 | 5 | 359 | 243.386 | 4.085 | 0.122 | 3.963 | 2.869 | 20.649 | 79686280.971 | 167.839 | 2.000 | complete_common_window |
| NN4 | 5 | 359 | 242.695 | 4.040 | 0.121 | 3.918 | 2.899 | 15.405 | 68985039.660 | 166.458 | 1.000 | complete_common_window |
| OLS-3+H | 5 | 359 | 110.851 | 1.471 | 0.055 | 1.416 | 0.815 | 60.272 | 7655.248 | 132.731 | 4.000 | complete_common_window |
| ENet+H | 10 | 359 | 255.510 | 1.978 | 0.256 | 1.723 | 0.932 | 60.989 | 21610.169 | 77.428 | 3.000 | complete_common_window |
| NN3 | 10 | 359 | 243.386 | 4.085 | 0.243 | 3.842 | 2.782 | 20.970 | 52297964.870 | 167.839 | 2.000 | complete_common_window |
| NN4 | 10 | 359 | 242.695 | 4.040 | 0.243 | 3.797 | 2.810 | 15.735 | 45325285.333 | 166.458 | 1.000 | complete_common_window |
| OLS-3+H | 10 | 359 | 110.851 | 1.471 | 0.111 | 1.360 | 0.783 | 60.594 | 6268.345 | 132.731 | 4.000 | complete_common_window |
| ENet+H | 25 | 359 | 255.510 | 1.978 | 0.639 | 1.340 | 0.725 | 64.469 | 5465.714 | 77.428 | 3.000 | complete_common_window |
| NN3 | 25 | 359 | 243.386 | 4.085 | 0.608 | 3.477 | 2.519 | 21.928 | 14739649.786 | 167.839 | 2.000 | complete_common_window |
| NN4 | 25 | 359 | 242.695 | 4.040 | 0.607 | 3.433 | 2.544 | 16.722 | 12817448.434 | 166.458 | 1.000 | complete_common_window |
| OLS-3+H | 25 | 359 | 110.851 | 1.471 | 0.277 | 1.194 | 0.688 | 61.546 | 3423.912 | 132.731 | 4.000 | complete_common_window |
| ENet+H | 50 | 359 | 255.510 | 1.978 | 1.278 | 0.701 | 0.379 | 70.018 | 468.327 | 77.428 | 4.000 | complete_common_window |
| NN3 | 50 | 359 | 243.386 | 4.085 | 1.217 | 2.868 | 2.081 | 23.507 | 1767834.749 | 167.839 | 2.000 | complete_common_window |
| NN4 | 50 | 359 | 242.695 | 4.040 | 1.213 | 2.826 | 2.098 | 18.349 | 1545979.008 | 166.458 | 1.000 | complete_common_window |
| OLS-3+H | 50 | 359 | 110.851 | 1.471 | 0.554 | 0.917 | 0.528 | 63.086 | 1211.308 | 132.731 | 3.000 | complete_common_window |

## Update | Value weighted

Common months: 108/108. Returns are monthly percentages; all missing path metrics are shown as unavailable.

| Model | Cost (bps) | Months | Traded (%) | Gross/month (%) | Drag (pp/month) | Net/month (%) | Net Sharpe | Max DD (%) | Cumulative net (%) | Break-even (bps) | Sharpe rank | Path status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ENet+H | 0 | 108 | 265.399 | -0.243 | 0.000 | -0.243 | -0.142 | 47.049 | -36.182 | n.a. | 3.000 | complete_common_window |
| NN3 | 0 | 108 | 269.607 | 0.830 | 0.000 | 0.830 | 0.411 | 33.522 | 88.693 | 30.778 | 2.000 | complete_common_window |
| NN4 | 0 | 108 | 260.860 | 1.176 | 0.000 | 1.176 | 0.663 | 34.888 | 190.521 | 45.092 | 1.000 | complete_common_window |
| OLS-3+H | 0 | 108 | 129.080 | -0.417 | 0.000 | -0.417 | -0.296 | 50.263 | -43.889 | n.a. | 4.000 | complete_common_window |
| ENet+H | 5 | 108 | 265.399 | -0.243 | 0.133 | -0.376 | -0.220 | 49.855 | -44.758 | n.a. | 3.000 | complete_common_window |
| NN3 | 5 | 108 | 269.607 | 0.830 | 0.135 | 0.695 | 0.344 | 34.804 | 63.171 | 30.778 | 2.000 | complete_common_window |
| NN4 | 5 | 108 | 260.860 | 1.176 | 0.130 | 1.046 | 0.589 | 36.437 | 152.576 | 45.092 | 1.000 | complete_common_window |
| OLS-3+H | 5 | 108 | 129.080 | -0.417 | 0.065 | -0.482 | -0.342 | 52.691 | -47.695 | n.a. | 4.000 | complete_common_window |
| ENet+H | 10 | 108 | 265.399 | -0.243 | 0.265 | -0.508 | -0.298 | 54.283 | -52.192 | n.a. | 3.000 | complete_common_window |
| NN3 | 10 | 108 | 269.607 | 0.830 | 0.270 | 0.560 | 0.277 | 36.062 | 41.073 | 30.778 | 2.000 | complete_common_window |
| NN4 | 10 | 108 | 260.860 | 1.176 | 0.261 | 0.915 | 0.515 | 37.950 | 119.547 | 45.092 | 1.000 | complete_common_window |
| OLS-3+H | 10 | 108 | 129.080 | -0.417 | 0.129 | -0.546 | -0.388 | 55.780 | -51.246 | n.a. | 4.000 | complete_common_window |
| ENet+H | 25 | 108 | 265.399 | -0.243 | 0.663 | -0.906 | -0.531 | 69.628 | -69.054 | n.a. | 4.000 | complete_common_window |
| NN3 | 25 | 108 | 269.607 | 0.830 | 0.674 | 0.156 | 0.077 | 49.584 | -8.942 | 30.778 | 2.000 | complete_common_window |
| NN4 | 25 | 108 | 260.860 | 1.176 | 0.652 | 0.524 | 0.295 | 42.289 | 44.026 | 45.092 | 1.000 | complete_common_window |
| OLS-3+H | 25 | 108 | 129.080 | -0.417 | 0.323 | -0.740 | -0.524 | 63.899 | -60.528 | n.a. | 3.000 | complete_common_window |
| ENet+H | 50 | 108 | 265.399 | -0.243 | 1.327 | -1.570 | -0.917 | 85.233 | -85.078 | n.a. | 4.000 | complete_common_window |
| NN3 | 50 | 108 | 269.607 | 0.830 | 1.348 | -0.518 | -0.256 | 67.061 | -56.281 | 30.778 | 2.000 | complete_common_window |
| NN4 | 50 | 108 | 260.860 | 1.176 | 1.304 | -0.128 | -0.072 | 48.893 | -28.935 | 45.092 | 1.000 | complete_common_window |
| OLS-3+H | 50 | 108 | 129.080 | -0.417 | 0.645 | -1.063 | -0.752 | 74.281 | -72.268 | n.a. | 3.000 | complete_common_window |

## Update | Equal weighted

Common months: 108/108. Returns are monthly percentages; all missing path metrics are shown as unavailable.

| Model | Cost (bps) | Months | Traded (%) | Gross/month (%) | Drag (pp/month) | Net/month (%) | Net Sharpe | Max DD (%) | Cumulative net (%) | Break-even (bps) | Sharpe rank | Path status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ENet+H | 0 | 108 | 234.979 | 1.150 | 0.000 | 1.150 | 0.800 | 26.982 | 203.127 | 48.943 | 3.000 | complete_common_window |
| NN3 | 0 | 108 | 230.595 | 2.187 | 0.000 | 2.187 | 1.554 | 11.742 | 818.329 | 94.836 | 2.000 | complete_common_window |
| NN4 | 0 | 108 | 224.780 | 2.668 | 0.000 | 2.668 | 2.073 | 12.304 | 1454.778 | 118.688 | 1.000 | complete_common_window |
| OLS-3+H | 0 | 108 | 111.438 | 0.837 | 0.000 | 0.837 | 0.653 | 29.339 | 121.726 | 75.142 | 4.000 | complete_common_window |
| ENet+H | 5 | 108 | 234.979 | 1.150 | 0.117 | 1.033 | 0.718 | 28.938 | 167.290 | 48.943 | 3.000 | complete_common_window |
| NN3 | 5 | 108 | 230.595 | 2.187 | 0.115 | 2.072 | 1.472 | 12.311 | 712.731 | 94.836 | 2.000 | complete_common_window |
| NN4 | 5 | 108 | 224.780 | 2.668 | 0.112 | 2.555 | 1.985 | 13.059 | 1281.046 | 118.688 | 1.000 | complete_common_window |
| OLS-3+H | 5 | 108 | 111.438 | 0.837 | 0.056 | 0.782 | 0.610 | 30.077 | 108.841 | 75.142 | 4.000 | complete_common_window |
| ENet+H | 10 | 108 | 234.979 | 1.150 | 0.235 | 0.915 | 0.637 | 30.845 | 135.651 | 48.943 | 3.000 | complete_common_window |
| NN3 | 10 | 108 | 230.595 | 2.187 | 0.231 | 1.956 | 1.391 | 13.312 | 619.175 | 94.836 | 2.000 | complete_common_window |
| NN4 | 10 | 108 | 224.780 | 2.668 | 0.225 | 2.443 | 1.898 | 13.808 | 1126.566 | 118.688 | 1.000 | complete_common_window |
| OLS-3+H | 10 | 108 | 111.438 | 0.837 | 0.111 | 0.726 | 0.566 | 30.813 | 96.698 | 75.142 | 4.000 | complete_common_window |
| ENet+H | 25 | 108 | 234.979 | 1.150 | 0.587 | 0.563 | 0.391 | 36.282 | 61.322 | 48.943 | 4.000 | complete_common_window |
| NN3 | 25 | 108 | 230.595 | 2.187 | 0.576 | 1.610 | 1.145 | 18.500 | 397.890 | 94.836 | 2.000 | complete_common_window |
| NN4 | 25 | 108 | 224.780 | 2.668 | 0.562 | 2.106 | 1.637 | 17.324 | 758.609 | 118.688 | 1.000 | complete_common_window |
| OLS-3+H | 25 | 108 | 111.438 | 0.837 | 0.279 | 0.559 | 0.435 | 33.856 | 64.310 | 75.142 | 3.000 | complete_common_window |
| ENet+H | 50 | 108 | 234.979 | 1.150 | 1.175 | -0.025 | -0.017 | 44.462 | -14.507 | 48.943 | 4.000 | complete_common_window |
| NN3 | 50 | 108 | 230.595 | 2.187 | 1.153 | 1.034 | 0.736 | 33.285 | 168.991 | 94.836 | 2.000 | complete_common_window |
| NN4 | 50 | 108 | 224.780 | 2.668 | 1.124 | 1.544 | 1.200 | 32.123 | 372.588 | 118.688 | 1.000 | complete_common_window |
| OLS-3+H | 50 | 108 | 111.438 | 0.837 | 0.557 | 0.280 | 0.218 | 41.354 | 21.655 | 75.142 | 3.000 | complete_common_window |

## Machine-readable outputs

- [cost_monthly.csv](cost_monthly.csv)
- [cost_summary.csv](cost_summary.csv)
- [cost_paths.csv](cost_paths.csv)
- [turnover_performance.csv](turnover_performance.csv)
- [turnover_return_association.csv](turnover_return_association.csv)
- [flat_signal_diagnostic.csv](flat_signal_diagnostic.csv)
- [table8_reconciliation.csv](table8_reconciliation.csv)
- [cost_run_summary.json](cost_run_summary.json)
