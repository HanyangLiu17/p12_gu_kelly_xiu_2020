# P12 Project Workflow: Seven Steps

This project uses stock characteristics and macroeconomic information to predict next-month stock returns, evaluates forecasts and investment portfolios, reproduces the assigned exhibits from Gu, Kelly, and Xiu, and delivers a sample update and an agreed extension.

**Acquire data -> construct and validate features -> train models -> generate forecasts -> evaluate forecasts and portfolios -> update and extend -> publish the report and site**

This document is the team's execution roadmap. Check an item only when its required outputs and validation records are available. Implementation code or a synthetic-data demonstration alone does not establish a completed historical replication.

## Progress and completion

Use the [Project Progress and Completion Record](PROJECT_STATUS.md) for the status, owner, evidence, and review record of each step. Each step has its own linked section. Update this record as work progresses; code pushes and CI results do not automatically mark a stage complete.

## Before starting: agree on a shared version

- Confirm the working code branch, data snapshot, and analysis configuration.
- Assign an owner and a reviewer to each stage. Work can be divided by module without fixed A/B/C/D roles.
- Check existing jobs and completion records before running tasks. Reuse verified outputs that match the required version.
- Existing implementations are available in the [real-data and formal-training branch](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/tree/implement-b-and-wrds-panel) and the [model, backtest, and publication branch](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/tree/jiarui/gkx-replication-v3). Reconcile schemas and interfaces before integrating through reviewed pull requests.

## Overview

| Step | Work | Output for the next stage |
| --- | --- | --- |
| 1. Acquire raw data | Obtain CRSP stock data, Compustat statements and company links, and Welch-Goyal macro predictors | Versioned raw data and source records |
| 2. Construct and validate features | Build 94 stock characteristics, eight macro predictors, industry indicators, and macro-characteristic interactions; check missingness, coverage, and information availability | A shared cleaned panel, validation results, a coverage table, and a coverage figure |
| 3. Train models | Split observations chronologically into training, validation, and testing periods; fit and select models | Fitted models, preprocessing rules, and training records |
| 4. Generate out-of-sample forecasts | Predict next-month returns using information available at the forecast date | Forecast files with a shared schema and traceable versions |
| 5. Reproduce the paper's results | Compare accuracy, forecast differences, and variable importance; construct and backtest portfolios | Assigned tables and figures, with comparisons to the paper |
| 6. Update and extend | Evaluate the post-paper period separately and complete the agreed transaction-cost analysis | Updated-sample results and extension results |
| 7. Prepare the submission | Generate the report, notebook, and site; test, review, and merge into main | A final project that can be rebuilt from a clean clone |

## 1. Acquire raw data

**Work**

Obtain stock returns, prices, trading measures, and market equity from CRSP on WRDS; accounting statements and CRSP-Compustat links from Compustat on WRDS; and macro predictors and auxiliary data needed for feature construction.

**Handoff**

Raw files and a version manifest recording sources, queries or retrieval methods, retrieval times, coverage dates, row counts, file hashes, and storage locations. Store licensed data in an appropriately authorized location; keep acquisition code and manifests in GitHub.

- [ ] Sources, coverage dates, and required fields have been checked.
- [ ] Completion records match the files, and interrupted downloads are not treated as complete.
- [ ] The next-stage owner can obtain the same data by following the documentation.

## 2. Construct and validate features

**Work**

Build a panel with one row per stock and formation month. Compute the 94 stock characteristics and add macro predictors, industry indicators, and interactions. Apply the paper's information-lag, linking, delisting-return, missing-value, and preprocessing conventions.

Check stock-month uniqueness, characteristic formulas, return alignment, and information availability. Reconcile selected measures against independent sources or accounting identities, and examine filter losses and coverage over time.

**Handoff**

A fixed cleaned-panel version, a feature dictionary, a validation report, and at least one coverage/validation table and one coverage/validation figure. Captions explain the findings and their implications for confidence in the results.

- [ ] Key validation checks run as tests with tolerances set before inspecting results.
- [ ] Coverage changes, missingness, and filter losses have documented explanations.
- [ ] The data version, feature order, and eligible training sample are fixed.

## 3. Train models

**Work**

Follow the paper's chronological training, validation, and testing design. Fit OLS, penalized linear models, dimension-reduction models, random forests, boosted trees, and neural networks; select parameters using validation data. The original out-of-sample evaluation period is 1987-2016; report the update separately.

Split Midway jobs by forecast year and model. Record resources, runtime, and job status; diagnose failed or timed-out jobs before resuming them. Document any computational reductions and their effects.

**Handoff**

Model checkpoints, fitted preprocessing rules, parameter-selection records, random seeds, software and code versions, training and validation dates, completion records, and file hashes.

- [ ] Test-period realized returns were not used for training or parameter selection.
- [ ] Every required model-year fit has a verifiable completion record.
- [ ] Deviations from the paper and the computational scope are documented.

## 4. Generate out-of-sample forecasts

**Work**

For each test month, use the available inputs and the corresponding fitted model to predict next-month returns. Apply agreed sample, date, and field definitions across models. Freeze forecasts before aligning them with realized returns for evaluation.

For example, use information available at the end of January to predict February returns. Realized February returns are used afterward for evaluation.

**Handoff**

Forecast files identify the stock, information month, target-return month, model, and predicted return, and link to the corresponding data, model, and configuration versions. Join realized returns, market equity, and other evaluation fields using shared rules.

- [ ] Forecasts cover the required models and test months; unique keys and date alignment have been checked.
- [ ] Common comparison samples and missing-data treatment are documented.
- [ ] Saved models reproduce the corresponding forecasts within an agreed tolerance.

## 5. Reproduce the paper's results

**Work**

Generate the replication exhibits from fixed forecast files. Match table and figure titles to the version of the paper being used.

| Exhibit | Content |
| --- | --- |
| Table 1 | Stock-level out-of-sample predictive R-squared, overall and by stock-size group |
| Table 3 | Diebold-Mariano forecast comparisons |
| Table 5 | Portfolio-level out-of-sample R-squared |
| Table 4 and Figures 4 and 5 | Macro-predictor and stock-characteristic importance |
| Tables 7 and 8 and Figure 9 | Machine-learning portfolio performance and related backtest measures |

Construct portfolios by sorting on predicted returns. Calculate returns, risk, cumulative performance, drawdowns, and turnover. Record numerical differences from the paper and their possible sources.

**Handoff**

All assigned tables and figures, their underlying statistics, and a comparison with the paper, generated by code.

- [ ] Exhibit values agree with the outputs of the generating code.
- [ ] Paper-match tests use tolerances set before inspecting results.
- [ ] Samples, returns, weights, metric definitions, and explanations of differences are documented.

## 6. Update and extend

**Sample update**

Repeat forecasting and evaluation for the post-paper period, using a verified common data endpoint committed to the analysis configuration. Report this period separately from the original 1987-2016 evaluation and explain whether the findings held up.

**Extension**

Implement the scope agreed with the instructor and recorded in the README. The current team proposal is transaction-cost analysis; the agreement still needs to be recorded. Starting from the baseline portfolios, define turnover and cost units, compare gross and net returns, Sharpe ratios, drawdowns, and cumulative performance, and report cost sensitivity.

**Handoff**

Updated-sample exhibits and conclusions, plus tested, documented extension results and usage instructions. Assess the update and extension separately.

- [ ] The update endpoint is supported by data coverage, and analysis dates are committed in configuration.
- [ ] The instructor-agreed extension scope and acceptance criteria are recorded.
- [ ] Zero cost reproduces baseline returns; increasing costs cannot improve net returns for fixed trades.

## 7. Prepare the submission

**Work**

Connect the stages through PyDoit to generate a LaTeX report and PDF, at least one executed notebook touring the cleaned data and analysis, and a ChartBook site published on GitHub Pages. Register dataframes, charts, and sources in ChartBook.

Document the environment, data access, commands, hardware, and measured runtimes in the README. Follow these instructions from a clean clone to verify independent reproduction. Generate all report statistics from code.

**Handoff**

Code, tests, configuration, artifact manifests, the report, the notebook, and the published site, reviewed by a teammate and merged into main.

- [ ] The pipeline and tests pass; GitHub Actions runs the relevant checks on pushes and pull requests.
- [ ] Each member has authored at least one merged PR and reviewed a teammate's PR.
- [ ] The final version is on main, and the repository link is emailed to the instructor at least 24 hours before the meeting.
- [ ] All members understand the data, models, results, and extension and are prepared for individual questions.

## Data and model versions and output reuse

Record each stage's input versions, code and configuration versions, and output files and hashes. Reuse complete, verified outputs that match these identities; rerun affected stages when inputs or material settings change.

The README should distinguish two paths:

| Path | Scope | Purpose |
| --- | --- | --- |
| Full rebuild | Raw-data acquisition -> features -> training -> forecasts -> evaluation -> report and site | Preserve end-to-end reproducibility |
| Reuse completed artifacts | Obtain specified forecast and other artifacts -> verify them -> evaluation -> report and site | Avoid repeated training when checking final results |

Confirm with Jeremy whether the artifact-reuse path is acceptable as the primary grading entry point. Manifests must refer to obtainable files; a private absolute path alone is not a complete handoff.

## Course requirements

- [P12 project description](https://finm-32800.github.io/FinalProject/potential_final_projects.html#machine-learning-and-the-cross-section)
- [Final project instructions and rubric](https://finm-32800.github.io/FinalProject/final_project_rubric.html)

