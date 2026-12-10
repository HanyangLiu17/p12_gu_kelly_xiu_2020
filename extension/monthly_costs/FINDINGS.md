# Trading costs and economic value: four-model v3 comparison

The original question is whether flexible machine-learning predictors retain
their economic advantage when the replicated decile spread must pay for
trading. We fix NN3, NN4, ENet+H and OLS-3+H using the published Table 7
value-weighted Sharpe ranking, not the v3 results. Model estimates, portfolios
and rebalancing rules are held fixed. See [full results](RESULTS.md),
[input audit](HANDOFF_AUDIT.md), and [all-model average-cost results](../average_costs/v3/RESULTS.md).

## Main comparison (value-weighted)

Returns below are arithmetic monthly percentages; Sharpe is annualized. Full
turnover means buys plus sells as a percentage of one unit of reference
strategy capital, including both the long and short leg. The 359 original
months and 108 update months are the same for every listed strategy.

| Sample | Model | Gross %/month | Full turnover % | 25 bps net %/month | 25 bps net SR | 50 bps net %/month | Break-even bps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1987-2016 | NN4 | 2.511 | 276.14 | 1.821 | 0.960 | 1.130 | 90.93 |
| 1987-2016 | NN3 | 2.206 | 278.63 | 1.509 | 0.852 | 0.813 | 79.17 |
| 1987-2016 | OLS-3+H | 0.921 | 119.61 | 0.622 | 0.375 | 0.323 | 77.02 |
| 1987-2016 | ENet+H | 0.630 | 278.18 | -0.065 | -0.035 | -0.761 | 22.65 |
| 2017-2025 | NN4 | 1.176 | 260.86 | 0.524 | 0.295 | -0.128 | 45.09 |
| 2017-2025 | NN3 | 0.830 | 269.61 | 0.156 | 0.077 | -0.518 | 30.78 |
| 2017-2025 | OLS-3+H | -0.417 | 129.08 | -0.740 | -0.524 | -1.063 | n.a. |
| 2017-2025 | ENet+H | -0.243 | 265.40 | -0.906 | -0.531 | -1.570 | n.a. |

![Net Sharpe sensitivity in both samples and weighting schemes](net_sharpe_sensitivity.png)

### Complexity, turnover and profitability

- The simple three-signal benchmark trades much less, but complexity alone
  does not determine turnover. Penalized linear ENet trades about as much as
  the networks. NN4 trades less than NN3 in both periods and both weightings.
  Forecast ranking stability and the rebalancing rule matter, not just layer
  count or parameter count. ENet's flat-signal months further limit any
  interpretation of turnover as informative signal-driven trading.
- Cross-model Pearson correlation between mean traded capital and mean gross
  return is 0.457 (original VW) and 0.628 (update VW). Spearman correlations are
  0.0 and 0.4. Each calculation has only four observations; these are descriptive
  summaries of selected strategies and not evidence of a causal relationship.
- In the original sample, NN3 and NN4 remain ahead of the two benchmarks by
  mean net return and Sharpe at every tested fee, including 50 bps. ENet's
  arithmetic mean turns negative at a cost above its roughly 22.65 bps
  break-even level. A high turnover need not be rewarded with a high return.
- The VW neural portfolios both weaken after 2016. At 25 bps they still have
  positive average net returns, but both have negative average returns at
  50 bps. NN4 has the highest net Sharpe of these four VW methods throughout
  the update scenario grid. Its zero-mean break-even falls from 90.93 to
  45.09 bps; NN3's falls from 79.17 to 30.78 bps. The two selected linear
  VW strategies already have negative mean returns at zero cost in the update.
- Equal weighting must not be conflated with value weighting. At 50 bps in
  the update, NN4 EW earns 1.544% per month and Sharpe 1.200; NN3 EW earns
  1.034% and Sharpe 0.736. These results are more favorable than VW, but fixed
  proportional fees do not capture security-specific illiquidity, market
  impact, financing, short borrowing, capacity or all implementation risk.

![Turnover and mean gross return](turnover_performance.png)

## What monthly data add

The aggregate mean-cost estimator and the matched-month estimator agree on
the fee rate and total trade amount. Where means are computed over the same
months, mean(net) equals mean(gross) less cost times mean(traded capital).
Monthly data additionally recover net volatility, Sharpe, both drawdown
conventions and the wealth path. After excluding the first unknown turnover,
there are no gaps in either v3 comparison window. In the update, NN4 VW's
simple maximum drawdown rises from 34.9% at zero cost to 42.3% at 25 bps
and 48.9% at 50 bps. Its net Sharpe falls from 0.663 to 0.295 and -0.072.

![Fixed-exposure illustrative wealth before and after costs](cumulative_wealth.png)

**Conclusion.** The original neural-network advantage is economically
meaningful under the stated moderate-cost scenarios, but the later window
is substantially more sensitive. This conclusion applies to the delivered
replication, not to every model or every market. The study is a controlled
fixed-trade proportional-cost stress test and not cost-aware portfolio
optimization, a test of causal model complexity, or evidence of implementable
profitability after all costs. The v1 preview no longer determines our findings.

[Detailed scenario statistics](cost_summary.csv) ·
[Matched-month reconciliation](average_monthly_reconciliation.csv) ·
[Flat-signal diagnostic](flat_signal_diagnostic.csv)
