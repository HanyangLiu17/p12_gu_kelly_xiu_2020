# Step 1: Acquire raw data

Gather the dated stock, accounting, linking and macro inputs required to build the stock-month panel.

| Source | Input |
| --- | --- |
| WRDS CRSP | Monthly and daily stock observations and the daily equal-weighted market series |
| WRDS Compustat and CCM | Annual and quarterly fundamentals and date-valid PERMNO–GVKEY links |
| Welch–Goyal, Kenneth French and FRED | Macro predictors, factor returns, inflation and recession data |

## Implementation and checks

- [The WRDS exporter](../../src/gkx_wrds_export.py) writes `stocks.parquet`, `daily.parquet`, `market.parquet`, `annual.parquet`, `quarterly.parquet` and `links.parquet`. [The public-input task](../../src/gkx_inputs.py) records provider and checksum information.
- [Jiarui's pipeline](../../replications/jerry/README.md) documents the other acquisition and preparation implementation. Its [source module](../../replications/jerry/src/gkx/data.py) handles downloads and raw caching. The integrated historical run can pass one verified prepared panel to both fitting engines.
- For a new run, verify the requested dates, source manifest and public cutoff using the [input instructions](../../README.md#historical-inputs). Store raw licensed files and credentials in authorized storage outside Git.

## Recorded result and handoff

The [historical release summary](../../publication/p12/run_summary.json) records the input providers and the December 2025 cutoff. For a refit, pass the authorized export and public-input manifest to [Step 2](../02_construct_validate_features/README.md). The aggregate report rebuild can start directly at [Step 7](../07_prepare_submission/README.md).
