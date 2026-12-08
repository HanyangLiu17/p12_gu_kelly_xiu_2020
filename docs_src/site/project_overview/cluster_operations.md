# Cluster experiments and data provenance

The private Midway console follows the same source acquisition, preparation, training and scoring stages as the course project. The public site contains the aggregate exhibits from the configured pipeline. A researcher can open the console locally with `python scripts/midway_console/app.py` or the optional `doit midway_console` task.

## Training and evaluation

| Console experiment | Slurm unit | Appropriate use |
| --- | --- | --- |
| Full default grid | One forecast year and model | Evaluate the registered `midway` or `strict` grid and keep the annual validation winner |
| Selected candidates, shared fit | One year and model with a candidate list | Share the component path in PLS/PCR or the boosting path for GBRT settings with the same depth and learning rate |
| Selected candidates, independent jobs | One year, model and parameter object | Parallelize expensive independent fits and inspect each candidate's forecasts |

The score table displays mean squared error on the preceding validation interval. The realized out-of-sample R² uses a zero forecast as its benchmark and observations with a realized excess return. A joint experiment publishes test predictions only for its validation winner. Selecting parameters with the forecast-year R² would use future returns. Each score retains its forecast year, model and fit origin. Old unpublished fits with complete component files remain attributable to their original working directories.

## Data and publication

Data & access lists WRDS and public sources by observation key, role, path and file size. A campaign records its retrieval date, source checksums, last observations and separately supported end months for training and exhibits. A prepared snapshot has a manifest and Parquet row groups. The first console worker checks content digests before fitting. Its validation receipt can be shared across allocations reading the same files.

Interactive experiments use a distinct result tree. To reproduce the registered exhibits, use the published campaign outputs or run the course build. The operator guide in `scripts/midway_console/README.md` documents the commands and controls.
