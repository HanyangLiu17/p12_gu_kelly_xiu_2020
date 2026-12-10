# Average transaction cost estimates

> Archived v1 aggregate results (kept unchanged for comparison). For the final
> appendix handoff and explicit full-turnover convention, use
> [v3/RESULTS.md](v3/RESULTS.md).

This first extension result applies 0, 5, 10, 25, and 50 bps of
proportional costs to the 12 portfolios in the
[published Table 8 aggregates](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/tree/f0224ef3da8fc581cb3bc2e322bc1a4413322fd8/publication/p12).
It covers both samples and weighting schemes using existing results.

| Sample | Weighting | Positive gross | Positive at 50 bps | 50 bps leader |
| --- | --- | ---: | ---: | --- |
| 1987–2016 | Value weighted | 12/12 | 6/12 | NN1 (0.73% per month) |
| 1987–2016 | Equal weighted | 11/12 | 10/12 | NN1 (2.69% per month) |
| 2017–2025 | Value weighted | 9/12 | 3/12 | NN5 (0.38% per month) |
| 2017–2025 | Equal weighted | 12/12 | 10/12 | NN3 (1.32% per month) |

![Average net return across cost scenarios](cost_sensitivity.png)

[Portfolio summary](average_cost_summary.csv) · [All cost scenarios](average_cost_scenarios.csv)

Estimated net return is mean gross return less the proportional cost
rate times mean monthly traded capital. Break-even cost is the rate
that reduces the estimated mean net return to zero.
The published turnover column is treated as buys plus sells.
[PR #3](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/3) lists one-way turnover as a v2 correction,
so these v1 estimates use the reported turnover as total trading.

The gross return and turnover averages can cover different months.
The CSVs record both month counts. These estimates cover mean returns
and mean-return rankings. Monthly net Sharpe, drawdown, and wealth
paths require monthly portfolio returns and turnover.

To regenerate, run from the repository root:

```bash
python src/gkx_average_costs.py --publication publication/p12 \
  --out _output/average_costs --turnover-units buys-plus-sells \
  --source-ref f0224ef3da8fc581cb3bc2e322bc1a4413322fd8
```
