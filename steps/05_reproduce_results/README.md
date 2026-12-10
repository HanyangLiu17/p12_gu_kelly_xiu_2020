# Step 5: Reproduce the paper's results

Build the paper's exhibits for the original 1987–2016 evaluation window and compare cells against the reference values and tolerances.

| Exhibit | Released output |
| --- | --- |
| Stock forecasts and comparisons | [Table 1](../../publication/p12/original/table_01.csv), [Table 3](../../publication/p12/original/table_03.csv), [Table 5](../../publication/p12/original/table_05.csv) |
| Predictor importance | [Table 4](../../publication/p12/original/table_04.csv), [Figure 4](../../publication/p12/original/figure_04.png), [Figure 5](../../publication/p12/original/figure_05.png) |
| Forecast-sorted portfolios | [Table 7](../../publication/p12/original/table_07.csv), [Table 8](../../publication/p12/original/table_08.csv), [Figure 9](../../publication/p12/original/figure_09.png) |

## Recorded result and handoff

The [original validation ledger](../../publication/p12/original/validation.csv) records 910 of 1,295 checks within tolerance and 385 outside tolerance. For example, 475 of 528 Table 7 cells and 122 of 192 Table 8 cells pass. Consult the ledger for specific target values, tolerance rules and discrepancies. The reviewed build checks the saved references and emits `_output/gkx-reviewed/validation_audit.json`.

Carry the same evaluation definitions into the update and compare trading-cost effects in [Step 6](../06_update_extension/README.md).
