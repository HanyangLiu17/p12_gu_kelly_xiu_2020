# P12 Project Workflow: Seven Steps

This project uses stock characteristics and macroeconomic information to predict next-month stock returns, evaluates forecasts and investment portfolios, reproduces the assigned exhibits from Gu, Kelly, and Xiu, and delivers a sample update and an agreed extension.

**Acquire data -> construct and validate features -> train models -> generate forecasts -> evaluate forecasts and portfolios -> update and extend -> publish the report and site**

This document is the team's execution roadmap. Each stage has a dedicated workspace under [steps/](steps/README.md). Mark completion there only when the required outputs and validation records are available. Implementation code or a synthetic-data demonstration alone does not establish a completed historical replication.

## Progress and completion

Use the [step workspaces](steps/README.md) for each stage's detailed record and the [Project Progress and Completion Record](PROJECT_STATUS.md) for the summary. Code pushes and CI results do not automatically mark a stage complete.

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

[Open the dedicated Step 1 workspace](steps/01_acquire_raw_data/README.md) for instructions, implementation references, acceptance checks, evidence, and handoff records.

## 2. Construct and validate features

[Open the dedicated Step 2 workspace](steps/02_construct_validate_features/README.md) for instructions, implementation references, acceptance checks, evidence, and handoff records.

## 3. Train models

[Open the dedicated Step 3 workspace](steps/03_train_models/README.md) for instructions, implementation references, acceptance checks, evidence, and handoff records.

## 4. Generate out-of-sample forecasts

[Open the dedicated Step 4 workspace](steps/04_generate_forecasts/README.md) for instructions, implementation references, acceptance checks, evidence, and handoff records.

## 5. Reproduce the paper's results

[Open the dedicated Step 5 workspace](steps/05_reproduce_results/README.md) for instructions, implementation references, acceptance checks, evidence, and handoff records.

## 6. Update and extend

[Open the dedicated Step 6 workspace](steps/06_update_extension/README.md) for instructions, implementation references, acceptance checks, evidence, and handoff records.

## 7. Prepare the submission

[Open the dedicated Step 7 workspace](steps/07_prepare_submission/README.md) for instructions, implementation references, acceptance checks, evidence, and handoff records.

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

