# Models, portfolios and execution

At month-end, rank observed firm characteristics cross-sectionally on [−1, 1] and give missing values the rank midpoint. Interact the 94 inputs with eight aggregate states and include industry indicators learned in the training window. Labels are next-month total returns less the contemporaneous risk-free rate. Counts and coverage charts use the original observed entries.

The first historical fit uses March 1957–December 1974 return months for estimation, 1975–1986 for validation and 1987 for testing. Each annual job expands the estimation history by one year, rolls the twelve-year validation window and forecasts the following year. Estimator fitting and hyperparameter selection use only data before that test year. The synthetic run compresses this to four years with one validation year.

| Paper exhibit | Input and statistic | Code |
| --- | --- | --- |
| Table 1 | Stock forecast errors relative to a zero forecast, pooled and split by market capitalization | tables.accuracy |
| Table 3 | Pairwise monthly loss differences and a HAC-standardized Diebold–Mariano statistic | tables.comparison |
| Figures 4 and 5 | Annual training-set change in predictive fit after zeroing a characteristic and all of its interactions; importance shares and ranks | training.model_artifacts; figures |
| Table 4 | Aggregate importance of each of the eight macro interaction blocks | tables.macro_importance |
| Table 5 | Bottom-up constituent forecasts for 30 predetermined portfolios, scored against zero | portfolios.fixed_portfolio_returns; tables.fixed_accuracy |
| Table 7 | Value-weighted prediction-sorted deciles and high-minus-low returns, volatility and Sharpe ratios | portfolios.decile_returns; tables.performance |
| Table 8 and Figure 9 | Drift-adjusted turnover, drawdown, six-factor risk statistics, and cumulative log excess returns on high and low portfolios | portfolios; tables.risk_analysis; figures |
| Extension | Forecast-sorted holdings, monthly trades and common valid months for each scenario | costs.monthly_costs and costs.summarize_costs |
| Validation | Independent constituent-index return agreement, published cells, counts before imputation and zero-cost reconciliation | validation; figures |

A unit of capital holds a dollar long and a dollar short. The next rebalance compares target weights to signed holdings after the previous month's asset returns and capital drift. Traded dollars equal the sum of absolute weight changes over the union of securities in both months. A complete reversal with zero returns trades four dollars. The basis-point fee is traded dollars times the rate divided by 10,000; no extra factor of one-half enters. The first month without a previous portfolio has undefined turnover. The zero-cost raw return remains observable. Summary comparisons use the same months across model and weighting pairs, including the zero-cost control.

Real `strict` fits use a finer explicit grid, 10 NN ensemble members and 300 RF trees. Real `midway` keeps NN1–NN5 as distinct paper columns, uses two ensemble members, 100 RF trees and smaller component/boosting grids. Both record candidates, validation scores and selected settings in each model's fit JSON. The paper also leaves implementation choices, including the HAC lag and continuous-parameter discretization; they are documented in the source. Use the CLI grid command to see the exact grids. Debug budgets are deliberately smaller for both profiles.

Validation includes a bottom-up versus published monthly S&P excess-return check (mean absolute deviation ≤1.5 percentage points, overlap ≥95% of test months). The feature-coverage table and figure identify where median imputation carries more weight. The cost extension summarizes arithmetic returns, annualized Sharpe, percentage drawdown, terminal wealth and model rank on common months. Break-even bps equal 10,000 times the average gross return divided by the average traded fraction when the mean gross return is nonnegative and turnover is positive.
