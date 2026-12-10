# Average transaction cost estimates

This aggregate extension applies 0, 5, 10, 25, and 50 bps of
proportional costs to the 12 portfolios in the
[published Table 8 aggregates](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/tree/0256d3f74c2dbc5b945556d3f758e75fdcffe826/publication/p12).
It covers both samples and weighting schemes using existing results.
Source profile: `appendix`.

| Sample | Weighting | Positive gross | Positive at 50 bps | 50 bps leader |
| --- | --- | ---: | ---: | --- |
| 1987–2016 | Value weighted | 12/12 | 7/12 | NN2 (1.22% per month) |
| 1987–2016 | Equal weighted | 12/12 | 12/12 | NN3 (2.87% per month) |
| 2017–2025 | Value weighted | 8/12 | 2/12 | NN5 (0.13% per month) |
| 2017–2025 | Equal weighted | 12/12 | 10/12 | NN4 (1.54% per month) |

![Average net return across cost scenarios](cost_sensitivity.png)

[Portfolio summary](average_cost_summary.csv) · [All cost scenarios](average_cost_scenarios.csv)

Estimated net return is mean gross return less the proportional cost
rate times mean monthly traded capital. Break-even cost is the rate
that reduces the estimated mean net return to zero.
Use the explicit full turnover, reconciled with the specified convention.
The verified `full_turnover_pct` field supplies total trading directly.
Both turnover definitions are checked for agreement before calculating fees.

The gross return and turnover averages can cover different months.
The CSVs record both month counts. These estimates cover mean returns
and mean-return rankings. Monthly net Sharpe, drawdown, and wealth
paths require monthly portfolio returns and turnover.
The matched-month monthly extension is the source for exact net-performance statistics.

To regenerate, run from the repository root:

```bash
python src/gkx_average_costs.py --publication publication/p12 \
  --out _output/average_costs --turnover-units one-way \
  --source-ref 0256d3f74c2dbc5b945556d3f758e75fdcffe826
```

In v3, the original mean-return window includes January 1987; turnover begins in February.
This is a refresh of the earlier v1 aggregate result, not an additional model fit.

## Input SHA-256

- `original/table_08.csv`: `34941e22b012e2777a8fffd5fd25ea20864d39319735e1ac6a3f46f81e9939d4`
- `update/table_08.csv`: `0665933caf68e12788cbdfef9b86ed0434d959aa6d21f17ac5062477824a9e87`
