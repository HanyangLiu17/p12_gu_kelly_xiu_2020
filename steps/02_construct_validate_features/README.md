# Step 2: Construct and validate features

Construct a dated stock-month panel with 94 firm characteristics, eight macro predictors and industry indicators. Model-specific interactions use this panel.

## Implementation and checks

- [Panel construction](../../src/gkx_panel.py) joins the stock and accounting observations and ranks the characteristics by month. [The accounting features](../../src/gkx_accounting_features.py) use information availability dates. [The market features](../../src/gkx_market_features.py) use dated return and trading inputs.
- [Preparation](../../src/gkx_prepare.py) writes the ranked panel, source manifest and coverage exhibits. A new run should check stock-month uniqueness, date-valid links, accounting lags and coverage before fitting. [The common-data task](../../src/gkx_unified_data.py) verifies the prepared panel and records its fingerprint for both fitting engines.

## Recorded result and handoff

The reviewed release includes coverage [tables](../../publication/p12/original/table_coverage.csv) and [annual detail](../../publication/p12/original/coverage_yearly.csv), with a [coverage figure](../../publication/p12/original/figure_coverage.png) for the original sample and a [matching figure](../../publication/p12/update/figure_coverage.png) for the update. Some historical SIC definitions differ from the authors' public sample. Use a single verified panel and cutoff when handing inputs to [Step 3](../03_train_models/README.md).
