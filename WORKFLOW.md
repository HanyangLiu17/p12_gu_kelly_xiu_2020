# P12 Project Workflow: Seven Steps

The project reproduces the stock-return prediction and portfolio exhibits in Gu, Kelly, and Xiu (2020), updates the evaluation through December 2025, and examines how trading costs change the results.

## Progress and completion

Open the [project status](PROJECT_STATUS.md) for the evidence and remaining submission items. Each linked workspace records the inputs, outputs, and checks for one stage.

| Step | Work | Handoff |
| --- | --- | --- |
| [1. Acquire raw data](steps/01_acquire_raw_data/README.md) | Export the licensed CRSP and Compustat data and fetch public inputs. | Dated source files and manifests |
| [2. Construct and validate features](steps/02_construct_validate_features/README.md) | Build the ranked point-in-time panel and check coverage. | Prepared panel, coverage and provenance |
| [3. Train models](steps/03_train_models/README.md) | Fit 13 models using expanding windows and annual refits. | Annual fits, settings and model-year coverage |
| [4. Generate out-of-sample forecasts](steps/04_generate_forecasts/README.md) | Produce stock-level predictions and rank stocks into portfolios. | Forecast scores, portfolio returns and traded fractions |
| [5. Reproduce the paper's results](steps/05_reproduce_results/README.md) | Build six tables, three figures and a cell-level validation ledger. | Reviewed exhibits and documented discrepancies |
| [6. Update and extend](steps/06_update_extension/README.md) | Evaluate 2017–2025 and apply fees to observed monthly trades. | Updated exhibits and trading-cost sensitivity |
| [7. Prepare the submission](steps/07_prepare_submission/README.md) | Render the report, data tours and ChartBook from reviewed aggregates. | PDF, site and publication status |

## Rebuild the reviewed results

Follow [the root README](README.md#reproduce-the-project) to install the locked environment and a TeX engine. From the repository root, run:

```bash
uv run --locked --python 3.12 python -m doit review_site
```

Read the PDF at `_output/gkx-reviewed/report.pdf`, the site at `_output/reviewed-site/index.html`, and the validation audit at `_output/gkx-reviewed/validation_audit.json`. This route uses the real aggregate inputs in [publication/p12](publication/p12) and runs without WRDS credentials or model refits.

## Data and model versions and output reuse

The released report uses the pinned independent appendix run. The [optional run modes](README.md#reproduce-the-project) include a two-engine synthetic fixture, an independent licensed refit, and a licensed two-engine historical run. Keep artifacts from each run together and record the input fingerprint, cutoff, specification and code revision. A new historical publication requires complete coverage and a reviewed aggregate handoff.

See the [course rubric](https://finm-32800.github.io/FinalProject/final_project_rubric.html) for deliverables and the grading snapshot.
