# Project overview

The public demonstration runs the complete forecast, portfolio and cost workflows on a seeded, 48-stock panel. The historical workflow uses the same estimators and renderers. Its source dates and validations travel with each run.

| Stage | Read | Produce |
| --- | --- | --- |
| Source preparation | WRDS and public series, or a reproducible fixture | Local panel, source fingerprints and pre-imputation counts |
| Annual model jobs | Dated features and realized excess returns | Selected settings, checkpoints, stock forecasts and ablations |
| Evaluation | Saved forecasts, holdings and market series | Six paper tables, three paper figures, coverage and costs |
| Publication | Aggregate CSVs, figures and captions | Executed data tour, LaTeX report and ChartBook pages |

<a href="results/index.html">Open the downloadable exhibit catalog and compiled report</a>.

```{toctree}
:maxdepth: 1

project_overview/goals
project_overview/data_sources
project_overview/methodology
project_overview/cluster_operations
```
