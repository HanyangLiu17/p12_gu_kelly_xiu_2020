# Final v3 handoff audit (10 December 2026)

**Accepted for the portfolio-level transaction-cost experiment.** This
acceptance concerns the integrity and consistency of delivered aggregate data,
not a claim that every result in the paper was exactly reproduced.

Source: [merged PR #5](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/5),
[publication commit `0256d3f`](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/commit/0256d3f74c2dbc5b945556d3f758e75fdcffe826).
The supplied nine-file ZIP (`gkx_handoff_final_v3.zip`) passed its CRC check.
Its SHA-256 is `7579243e8b4ddb99daa3acfef8b245e331337a705b7cc777f263e946c9fdc267`.
All ten preparation, model, training, CUDA spline and lockfile hashes declared
in its manifest matched the pinned Git blobs exactly. Both supplied Table 8
CSVs matched the published blobs byte for byte. The public manifest agrees
on the historical profile, endpoint, forecast scores and validation counts.
Windows checkout newline conversion may change the working-copy CSV hashes;
the canonical handoff hashes and the average module's local-file hashes are
recorded separately.

| Check | 1987-2016 | 2017-2025 |
| --- | ---: | ---: |
| Return months | 360 | 108 |
| Models covered by forecast counts | 13 | 13 |
| Complete model-years supported by aggregate counts | 390 | 117 |
| Model-month forecast-count records | 4,680 | 1,404 |
| Eligible stock-months per model | 2,291,810 | 575,827 |
| Finite forecasts missing | 0 | 0 |
| Realized stock returns missing per model | 269 (0.01174%) | 32 (0.00556%) |
| Decile/weighting/model-month records | 95,040 | 28,512 |
| H-L turnover records | 8,616 | 2,592 |
| Minimum observed portfolio leg weight | 99.3671% | 98.4185% |
| Matched cost-comparison months | 359 | 108 |
| Full-turnover identities checked | 8,616 | 2,592 |
| Reconstructed Table 7 fields checked | 1,452 | 1,452 |
| Reconstructed Table 8 fields checked | 288 | 288 |
| Published Table 8 fields checked | 408 | 408 |
| Published all-model cost fields checked | 1,200 | 1,200 |

The numerical reconciliations above passed. The audit independently calculates
H-L returns and predictions from the extreme deciles, verifies counts and
coverage, reconstructs Table 7's forecast and realized statistics, and recovers
Table 8's turnover, mean return, observation counts, simple drawdown, log
drawdown and worst monthly loss. It also reproduces all 240 published cost
scenarios (12 portfolio models, two weightings, two periods and five fees),
including matched-return means, volatility-adjusted scores, cumulative returns
and ranks, using the monthly handoff rather than the summary tables. Detailed
counts, input identity and restrictions are in [the audit receipt](handoff_audit.json).

## Turnover and calendar decisions

The two turnover fields are not interchangeable: `turnover` is one-way;
`full_turnover` is the actual purchases plus sales per reference dollar.
All 11,208 delivered monthly trade observations satisfy
`full_turnover == 2 * turnover` to absolute tolerance `1e-12`.
Use the verified full field directly. The aggregate counterpart is
`full_turnover_pct = 2 * turnover_pct` (already in percent). January 1987 has
no beginning turnover record, so the matched monthly evaluation starts in
February. All subsequent monthly gross returns and trading volumes are finite.
January 2017 is scored with the supplied prior-holdings turnover. No missing
return or turnover is replaced with zero.

The pre-specified four-model comparison uses identical months in every fee
scenario, both weightings and all four models. The [average-vs-monthly check](average_monthly_reconciliation.csv)
reconciles 80 model/weighting/period/fee rows. The small original-period
differences (maximum absolute 0.011986 percentage points/month) are entirely
explained by January 1987's inclusion in the native Table 8 mean; the update
agrees to numerical precision. This is not a turnover-unit discrepancy.

## Findings that still require careful explanation

- **Completion is not exact replication.** The stored historical validation
  report has 893 of 1,295 cells passing the chosen tolerances and 402 outside
  tolerance. The update's nine data checks pass; they are not 1,295 new
  published-benchmark checks. Full OLS's original stock-level OOS R² is
  -7,348.26%, compared with -3.46% in the paper. Both indicate poor forecasting,
  but the magnitude is a major discrepancy. OLS is excluded by the upstream
  portfolio rule and is not silently substituted for OLS-3.
- **Flat signals.** ENet has no cross-sectional prediction variation in 24
  original months and 12 update months. The delivered portfolios use the
  upstream deterministic tie-breaking rule. PLS, GLM and GBRT also have flat
  periods; the exact counts are recorded. Strategies can trade even without
  an informative cross-sectional ranking. We retain these months to evaluate
  the stated strategy and do not attribute their returns to useful model skill.
- **Drawdown convention.** The paper defines maximum drawdown using cumulative
  log returns (p. 2267), whereas the upstream v3 `max_drawdown_pct` field is
  simple wealth drawdown. The ZIP contains both simple and log values, and
  both reconcile independently. The upstream Table 8 tolerance file still
  compares `max_drawdown_pct` with the paper's values; this is a methodological
  caveat in interpreting the 893 acceptance count (15 of 24 log-drawdown
  comparisons would pass their existing tolerances, versus 13 simple ones).
  We preserve the upstream replication and explicitly report both versions
  in the cost analysis rather than changing the replication acceptance rule.
- The observed-weight reweighting rule and one-way Table 8 convention remain
  documented implementation choices. The aggregate data cannot recreate the
  individual holdings, prove their point-in-time construction, independently
  re-estimate the factor regressions without factor series, or verify every
  annual optimization checkpoint. These are not claims of this audit.

## Reproduction and ownership

Use the final audit and cost commands in [the module README](README.md). The
original v1 aggregate result remains available in the repository. Sally's
v3 [aggregate refresh](../average_costs/v3/RESULTS.md) and Henry's
[monthly results](RESULTS.md) refer to the same historical appendix run. These
files are prepared for the team's manual review; no PR or main-branch update
is required by this audit.
