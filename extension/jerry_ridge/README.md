# Ridge and macro interactions

This optional model comparison uses Jerry's frozen training, validation, and test dates, characteristic ranks and industry coding. Ridge-main uses the characteristic main effects and industry indicators. Ridge-interactions also includes each characteristic multiplied by the eight macro predictors. Both use an unpenalized intercept. Both minimize half the average squared training error plus one half of the squared slope norm times the penalty. Validation MSE selects among 0.001, 0.01, 0.1 and 1.0.

The training code accumulates a centered Gram matrix and cross-products in double precision in row blocks. Each model reuses one eigendecomposition across all four penalties. Saved weights are reloaded to reproduce the complete test forecast. Accepted OLS-3 and converged ENet checkpoints are replayed and scored on the identical stock-months. The manifest lists unavailable benchmarks. Each year has its own weights, test forecasts, validation grid, scores, sample label and hashes.

```bash
uv run --locked python -m doit jerry_ridge
# On a compute node with the frozen historical panel
uv run --locked python -m doit mode=historical jerry_run=/path/to/latest-run jerry_repair=/path/to/gkx-repair-v1 ridge_year=1994 jerry_ridge
```

Results are written to `_output/jerry-ridge/YEAR/SIGNATURE/`. Fixture scores exercise the workflow. Estimating a multi-year performance difference requires pooling the two models' SSE and zero-benchmark sums from the same years and stock-months. The paper replication and the transaction-cost study each retain their original model grid.
