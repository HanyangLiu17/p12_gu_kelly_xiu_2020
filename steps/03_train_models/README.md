# Step 3: Train models

Estimate full OLS, OLS-3, PLS, PCR, ENet, GLM, RF, GBRT and NN1–NN5 on expanding historical windows. Use dated validation windows and refit annually. Preserve the selected settings and run metadata with each model-year.

## Implementation and checks

- [Training](../../src/gkx_training.py) and [the model library](../../src/gkx_models.py) implement the independent appendix workflow. The reviewed specification uses ten-seed neural ensembles, the appendix tuning grids and unscaled macro inputs for the neural models.
- [The integrated fit task](../../src/gkx_unified_fit.py) supports Ivonne's and Jiarui's engines on a common panel. For a fresh run, record the panel fingerprint, forecast year, model settings and training status. Retain resumable artifacts in authorized storage.

## Recorded result and handoff

The reviewed run covers 507 model-years: 390 for 1987–2016 and 117 for 2017–2025. The [original](../../publication/p12/original/table_01.csv) and [update](../../publication/p12/update/table_01.csv) Table 1 files contain scores for all 13 methods. The two-engine historical workflow is an optional new analysis. Use the released forecast scores and portfolio aggregates for the reviewed report, or pass the annual model outputs to [Step 4](../04_generate_forecasts/README.md) after a fresh fit.
