# Transaction costs and the economic value of machine learning

## Research design

We examine whether the economic gains from return forecasting survive implementation costs. Gu, Kelly, and Xiu (2020) compare predictive accuracy and gross portfolio returns; our fixed-trade stress test measures how much gross performance survives trading and distinguishes absolute profitability from incremental value relative to a simple three-characteristic benchmark.

The comparison uses 12 high-minus-low forecast-sorted strategies, excluding full OLS as in the paper's decile portfolio comparison. Value- and equal-weighted strategies use common monthly calendars: original (1987-02 to 2016-12, 359 months); update (2017-01 to 2025-12, 108 months). We charge 0, 5, 10, 25, 50 basis points per traded dollar while preserving the original forecasts, holdings, and drift-adjusted transactions.

The fee per unit of reference capital is the fee rate times purchases plus sales, counting long and short positions. Full trading amounts can therefore exceed 100 percent. Unobserved returns or turnover are not zero-filled; the inception month may lack a previous position. Arithmetic mean net return equals mean gross return less the fee rate times mean full turnover on identical dates. The native Table 8 audit checks the source denominators; the average-cost reconciliation tests this identity using the matched dates.

## Turnover and complexity

**Model complexity alone does not determine turnover; the stability of forecast rankings also matters.** Deeper networks do not consistently trade more. When stocks move into or out of the extreme deciles, portfolios must rebalance, even if the model architecture stays fixed. Weight changes and portfolio drift contribute to trading as well. The within-family evidence motivates ranking stability as a mechanism to investigate.

For original VW, the Pearson and Spearman correlations between mean gross return and full turnover are 0.39 and 0.15. These are descriptive, across 12 strategies.

Original OLS-3 trades 119.6 percent of reference capital per month; the neural-network range is 266.5 to 287.6 percent. Within-network turnover is not monotonic across the available depths. Different model families have no single comparable complexity scale.

For update VW, the Pearson and Spearman correlations between mean gross return and full turnover are 0.64 and 0.66. These are descriptive, across 12 strategies.

Update OLS-3 trades 129.1 percent of reference capital per month; the neural-network range is 259.6 to 281.9 percent. Within-network turnover is not monotonic across the available depths. Different model families have no single comparable complexity scale.

| Model | Orig turn. | Orig gross | Orig SR | Upda turn. | Upda gross | Upda SR |
| --- | --- | --- | --- | --- | --- | --- |
| OLS-3+H | 119.61 | 0.92 | 0.56 | 129.08 | -0.42 | -0.30 |
| PLS | 267.50 | 1.11 | 0.73 | 85.79 | 0.38 | 0.24 |
| PCR | 283.67 | 1.20 | 0.88 | 111.90 | -0.51 | -0.26 |
| ENet+H | 278.18 | 0.63 | 0.34 | 265.40 | -0.24 | -0.14 |
| GLM+H | 283.31 | 0.80 | 0.43 | 191.03 | 1.07 | 0.71 |
| RF | 247.11 | 1.47 | 0.81 | 256.23 | 0.66 | 0.38 |
| GBRT+H | 206.63 | 0.50 | 0.39 | 155.28 | -0.15 | -0.11 |
| NN1 | 266.54 | 2.55 | 1.56 | 259.56 | 0.81 | 0.35 |
| NN2 | 276.50 | 2.61 | 1.52 | 272.12 | 0.84 | 0.43 |
| NN3 | 278.63 | 2.21 | 1.25 | 269.61 | 0.83 | 0.41 |
| NN4 | 276.14 | 2.51 | 1.32 | 260.86 | 1.18 | 0.66 |
| NN5 | 287.61 | 1.96 | 1.13 | 281.93 | 1.54 | 0.81 |

![Each point is a model; correlations are descriptive across models.](turnover_performance.png)
Each point is a model; correlations are descriptive across models.

## Net-of-cost performance

**The economic gains from return prediction are much less resilient to trading costs in the update.** At 50 bps, positive mean VW net returns fall from 7 strategies in the original period to 2 in the update. A large gross premium gives a strategy room to absorb trading costs, while a small premium leaves little margin. EW results are generally worth comparing alongside VW because equal weighting increases exposure to smaller firms, for which a common proportional fee can be an optimistic approximation.

In original VW, 12 of 12 scored strategies have positive mean gross returns, versus 7 at 50 bps.

In original EW, 12 of 12 scored strategies have positive mean gross returns, versus 12 at 50 bps.

In update VW, 8 of 12 scored strategies have positive mean gross returns, versus 2 at 50 bps (GLM+H; NN5).

In update EW, 12 of 12 scored strategies have positive mean gross returns, versus 10 at 50 bps.

For original VW NN4 at 25 bps the net mean is 1.821 percent per month and the net annualized Sharpe is 0.960. The arithmetic-mean absolute break-even fee is 90.93 bps.

For update VW NN4 at 25 bps the net mean is 0.524 percent per month and the net annualized Sharpe is 0.295. The arithmetic-mean absolute break-even fee is 45.09 bps.

At 50 bps, NN1 has the highest realized VW net Sharpe in original (0.744).

At 50 bps, GLM+H has the highest realized VW net Sharpe in update (0.077). Its ranking warrants caution because of the flat-signal months discussed below.

| Model | Orig net 25 | Orig net 50 | Orig SR 25 | Orig BE | Upda net 25 | Upda net 50 | Upda SR 25 | Upda BE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLS-3+H | 0.62 | 0.32 | 0.37 | 77.02 | -0.74 | -1.06 | -0.52 | n.a. |
| PLS | 0.44 | -0.23 | 0.29 | 41.33 | 0.16 | -0.05 | 0.10 | 43.95 |
| PCR | 0.49 | -0.22 | 0.36 | 42.29 | -0.79 | -1.07 | -0.41 | n.a. |
| ENet+H | -0.07 | -0.76 | -0.03 | 22.65 | -0.91 | -1.57 | -0.53 | n.a. |
| GLM+H | 0.09 | -0.62 | 0.05 | 28.22 | 0.59 | 0.11 | 0.40 | 56.00 |
| RF | 0.85 | 0.24 | 0.47 | 59.52 | 0.02 | -0.62 | 0.01 | 25.93 |
| GBRT+H | -0.01 | -0.53 | -0.01 | 24.41 | -0.53 | -0.92 | -0.39 | n.a. |
| NN1 | 1.88 | 1.21 | 1.15 | 95.50 | 0.16 | -0.49 | 0.07 | 31.27 |
| NN2 | 1.92 | 1.22 | 1.12 | 94.29 | 0.16 | -0.52 | 0.08 | 30.94 |
| NN3 | 1.51 | 0.81 | 0.85 | 79.17 | 0.16 | -0.52 | 0.08 | 30.78 |
| NN4 | 1.82 | 1.13 | 0.96 | 90.93 | 0.52 | -0.13 | 0.29 | 45.09 |
| NN5 | 1.24 | 0.52 | 0.72 | 68.15 | 0.83 | 0.13 | 0.44 | 54.57 |

![Annualized net Sharpe by model and fee on the matched monthly calendar.](net_sharpe_sensitivity.png)
Annualized net Sharpe by model and fee on the matched monthly calendar.

## Incremental economic value

**A higher-cost model can still add economic value relative to a simple benchmark.** At 25 bps, NN4 earns an incremental 1.198 and 1.264 pp/month against OLS-3 in the original and updated periods. Its relative crossing measures the fee at which those two net means are equal; absolute break-even measures when the strategy's own mean falls to zero. Together they illuminate the choice between models and the decision to trade at all.

In original VW, NN4's gross premium relative to OLS-3 is 1.590 pp/month for 156.5 percent extra traded capital. At 25 bps, extra fees consume 0.391 pp, leaving 1.198 pp of net premium (paired interval: [0.339, 2.057] pp).

NN4 and OLS-3 would earn the same arithmetic mean net return at 101.55 bps in original.

In update VW, NN4's gross premium relative to OLS-3 is 1.594 pp/month for 131.8 percent extra traded capital. At 25 bps, extra fees consume 0.329 pp, leaving 1.264 pp of net premium (paired interval: [0.327, 2.202] pp).

NN4 and OLS-3 would earn the same arithmetic mean net return at 120.93 bps in update.

In update, PCR starts behind OLS-3 but trades less, so its mean-return advantage emerges at fees above 54.23 bps.

At 50 bps in update, NN4 earns -0.128 percent per month in net terms while still outperforming OLS-3 by 0.935 pp.

| Model | Orig gross adv. | Orig extra turn. | Orig net adv. | Orig cross | Upda gross adv. | Upda extra turn. | Upda net adv. | Upda cross |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLS-3+H | 0.00 | 0.00 | 0.00 | n.a. | 0.00 | 0.00 | 0.00 | n.a. |
| PLS | 0.18 | 147.89 | -0.19 | 12.46 | 0.79 | -43.29 | 0.90 | n.a. |
| PCR | 0.28 | 164.06 | -0.13 | 16.97 | -0.09 | -17.18 | -0.05 | 54.23 |
| ENet+H | -0.29 | 158.57 | -0.69 | n.a. | 0.17 | 136.32 | -0.17 | 12.80 |
| GLM+H | -0.12 | 163.70 | -0.53 | n.a. | 1.49 | 61.95 | 1.33 | 240.06 |
| RF | 0.55 | 127.50 | 0.23 | 43.10 | 1.08 | 127.15 | 0.76 | 85.07 |
| GBRT+H | -0.42 | 87.02 | -0.63 | n.a. | 0.27 | 26.20 | 0.21 | 103.55 |
| NN1 | 1.62 | 146.94 | 1.26 | 110.55 | 1.23 | 130.48 | 0.90 | 94.20 |
| NN2 | 1.69 | 156.90 | 1.29 | 107.45 | 1.26 | 143.04 | 0.90 | 88.05 |
| NN3 | 1.28 | 159.02 | 0.89 | 80.79 | 1.25 | 140.53 | 0.90 | 88.75 |
| NN4 | 1.59 | 156.53 | 1.20 | 101.55 | 1.59 | 131.78 | 1.26 | 120.93 |
| NN5 | 1.04 | 168.01 | 0.62 | 61.83 | 1.96 | 152.85 | 1.57 | 127.96 |

![Monthly net-return advantages over OLS-3 with descriptive paired HAC intervals.](relative_economic_value.png)
Monthly net-return advantages over OLS-3 with descriptive paired HAC intervals.

## Changes over time

**The deterioration in NN4's economic value is driven by weaker gross returns rather than higher turnover.** Its lower trading intensity actually offsets a small part of the gross-return decline. Improving execution alone would therefore recover only part of the lost economic value. The underlying source of the weaker gross spread remains an open question for further research.

At 25 bps, NN4's VW mean net return changes by -1.296 pp/month in the update: -1.335 pp of gross-return change and 0.038 pp of cost savings.

Across VW models, 11 of 12 scored strategies have lower average net returns in the update at this same fee.

![Update minus original mean net return equals gross return change plus savings in trading costs.](period_decomposition.png)
Update minus original mean net return equals gross return change plus savings in trading costs.

## Robustness check: flat forecasts

**The main conclusions survive the restriction to never-flat models.** The within-network turnover pattern, the deterioration of net performance in the update, and NN4's premium relative to OLS-3 remain in the restricted comparison.

The main analysis retains all 12 portfolio models. The robustness check restricts the model set to strategies with known nonflat predictions throughout both samples, keeping the original common monthly calendars and transactions fixed. The screen uses realized forecast flags and is an ex post diagnostic, rather than a model-selection rule for future trading.

Models with observed flat forecasts: PLS, ENet+H, GLM+H, GBRT+H.

Models retained in the sensitivity check: OLS-3+H, PCR, RF, NN1, NN2, NN3, NN4, NN5.

Among never-flat models, positive mean returns after 50 bps fall from 7/8 in the original period to 1/8 in the update. At 25 bps, 8 of 8 have lower net means in the update. The decline in economic resilience persists without the affected models.

Within the retained neural networks, turnover remains nonmonotonic in depth in both periods.

NN4's net advantage over OLS-3 remains positive at 25 bps (1.198 and 1.264 pp/month). Because both models are retained on the same dates, the pairwise estimates are unchanged.

NN4's -1.296 pp net decline at 25 bps still reflects -1.335 pp gross-return change, partly offset by 0.038 pp cost savings.

Requiring every model to be known nonflat in the same month leaves original: 275/359 (1987-02 to 2014-12); update: 12/108 (2022-01 to 2022-12). We prefer retaining the full date range to avoid concentrating the comparison in a few market environments.

The nonflat comparison conditions on months with observed cross-sectional variation. Returns on flat months reflect deterministic tie-breaking; a low turnover estimate can therefore reflect a lack of ranking information. The restricted-month estimates use different dates across affected models and preserve the original transactions, including any transition from a prior flat month.

At 25 bps, matched OLS-3 premiums reverse sign on nonflat months for PLS (0.903 to -0.126 pp/month); GBRT+H (0.206 to -0.601 pp/month).

At 50 bps, GLM's conditional mean net return changes from 0.286 percent (60 nonflat months) to -0.012 percent (58 months) when requiring the immediately preceding month to be nonflat as well. Its high-fee estimate is sensitive to transitions.

### Table E4. Fixed-model robustness (value-weighted)

| Period | Scope | Months | Models | Positive 50 | Declined 25 | Pearson | Spearman | NN4 adv. 25 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | All | 359 | 12 | 7/12 | -- | 0.39 | 0.15 | 1.198 |
| original | Never flat | 359 | 8 | 7/8 | -- | 0.63 | 0.14 | 1.198 |
| update | All | 108 | 12 | 2/12 | 11/12 | 0.64 | 0.66 | 1.264 |
| update | Never flat | 108 | 8 | 1/8 | 8/8 | 0.95 | 0.93 | 1.264 |

Positive counts strategies with positive monthly mean net returns. Declined counts strategies with lower mean net returns in the update at the stated fee (bps). Correlations are across model averages of gross return and full turnover. NN4 advantage is the monthly net premium over OLS-3 in percentage points.

### Table E5. Flat-signal sensitivity (update, value-weighted)

| Model | Orig flat | Upda flat | Turn: flat / nonflat | Net 25: all / nonflat | Net 50: all / nonflat |
| --- | --- | --- | --- | --- | --- |
| PLS | 24 | 60 | 10.5 / 179.9 | 0.163 / -0.193 | -0.052 / -0.643 |
| ENet+H | 24 | 12 | 46.0 / 292.8 | -0.906 / -0.977 | -1.570 / -1.709 |
| GLM+H | 24 | 48 | 33.4 / 317.2 | 0.592 / 1.079 | 0.115 / 0.286 |
| GBRT+H | 12 | 36 | 15.4 / 225.2 | -0.534 / -0.910 | -0.922 / -1.473 |

Flat counts refer to comparable months. Turnover is percent of reference capital; net returns are monthly percent. Conditional comparisons keep actual trades and use model-specific dates.

## Path risk

**Implementation costs can amplify drawdowns as well as reduce average returns.** We therefore evaluate the monthly net-return path alongside mean returns and Sharpe ratios.

At 25 bps, original NN4's simple maximum drawdown is 37.8 percent, versus 29.9 percent at zero cost.

At 25 bps, update NN4's simple maximum drawdown is 42.3 percent, versus 34.9 percent at zero cost.

![Illustrative unit-capital compounding for four paper-selected models at zero and a positive fee.](cumulative_wealth.png)
Illustrative unit-capital compounding for four paper-selected models at zero and a positive fee.

## Interpretation and limitations

A flat signal means all eligible stocks receive the same forecast for a month. The portfolio implementation then sorts ties by PERMNO. Its resulting returns reflect this tie-breaking convention rather than cross-sectional forecast information.

In update VW, GLM trades 33.4 percent on average over 48 flat months versus 317.2 percent over 60 nonflat months. Group-lasso shrinkage can produce a constant prediction, although the frequency of flat months in this replication merits caution. We retain the common calendar; GLM's cost ranking should be interpreted in light of this portfolio convention.

At 50 bps, the corresponding mean monthly net returns are -0.100 percent for flat months and 0.286 percent for nonflat months. These conditional estimates describe realized returns under the existing trades.

This proportional fixed-trade experiment does not estimate heterogeneous spreads, market impact, short borrowing, financing costs, or capacity. Equal weighting can be especially exposed to small-stock frictions. Paired intervals use monthly net differences and a fixed HAC lag specification; they are pointwise, descriptive and not adjusted for multiple comparisons. The smaller update sample and replication approximation choices limit interpretation.

The investment decision has two distinct hurdles: generating a positive net premium on its own and adding value relative to a feasible benchmark. Thresholds beyond the reported fee grid are algebraic extrapolations under fixed trades.

![Trading volume conditional on whether all forecasts are identical; labels show month counts.](flat_signal_performance.png)
Trading volume conditional on whether all forecasts are identical; labels show month counts.

## Machine-readable data

- `cost_baseline.csv` (generated locally; see [README](README.md))
- `cost_monthly.csv` (generated locally; see [README](README.md))
- [cost_summary.csv](cost_summary.csv)
- `cost_paths.csv` (generated locally; see [README](README.md))
- [turnover_performance.csv](turnover_performance.csv)
- [turnover_return_association.csv](turnover_return_association.csv)
- [flat_signal_diagnostic.csv](flat_signal_diagnostic.csv)
- [benchmark_comparison.csv](benchmark_comparison.csv)
- [period_decomposition.csv](period_decomposition.csv)
- [flat_signal_performance.csv](flat_signal_performance.csv)
- [robustness_model_status.csv](robustness_model_status.csv)
- [robustness_summary.csv](robustness_summary.csv)
- [robustness_conditional.csv](robustness_conditional.csv)
- [robustness_calendar.csv](robustness_calendar.csv)
- [average_cost_reconciliation.csv](average_cost_reconciliation.csv)
- [run_summary.json](run_summary.json)
