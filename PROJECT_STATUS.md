# Project Progress and Completion Record

This record describes the reviewed historical release and submission status as of December 10, 2026. The historical release uses the appendix profile through December 2025.

| Step | Current evidence | Remaining verification or action |
| --- | --- | --- |
| [1. Acquire raw data](steps/01_acquire_raw_data/README.md) | The acquisition code and the historical run's source provenance are recorded. | A fresh licensed run requires an authorized snapshot or WRDS access. |
| [2. Construct and validate features](steps/02_construct_validate_features/README.md) | Both evaluation periods have published characteristic coverage tables and figures. | The report documents differences in historical SIC classification. |
| [3. Train models](steps/03_train_models/README.md) | The reviewed appendix release covers 13 models and 507 model-years. | The two-engine historical mode is available as a separate run. |
| [4. Generate out-of-sample forecasts](steps/04_generate_forecasts/README.md) | Stock and portfolio forecast scores and an audited portfolio handoff are available. | Rechecking stock-level forecasts requires authorized run artifacts. |
| [5. Reproduce the paper's results](steps/05_reproduce_results/README.md) | Six tables, three figures, and the check ledger are committed. | The ledger records 385 original-sample cells outside tolerance. |
| [6. Update and extend](steps/06_update_extension/README.md) | The release extends through December 2025. The cost analysis covers all 12 forecast-sorted portfolios. | Interpret high-fee rankings alongside the flat-signal sensitivity check. |
| [7. Prepare the submission](steps/07_prepare_submission/README.md) | The reviewed PDF and results are available on the [published ChartBook](https://hanyangliu17.github.io/p12_gu_kelly_xiu_2020/). | Confirm the final handoff and presentation arrangements. |

## Evidence and review

- The repository contains the reviewed aggregates and the [pinned monthly handoff](publication/p12/transaction_cost_inputs/manifest.json). [PR #8](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/8) revised the full-feature OLS and Table 8 validation.
- [PR #4](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/4) added Sally's average-cost estimates. [PR #7](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/7) integrated the audited monthly extension, and [PR #9](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/9) added the two-engine run path. Sally reviewed both PRs.
- The [publication workflow](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/actions/runs/48614596577) built the reviewed PDF and deployed the ChartBook to GitHub Pages on December 10, 2026. The handoff email and meeting confirmation remain unverified in this record.

When the group updates an artifact or verifies publication, update the relevant [step workspace](steps/README.md) with the output or run link and date.
