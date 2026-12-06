# Project Overview

## Empirical Asset Pricing via Machine Learning

FINM 32800 replication and update of Gu, Kelly, and Xiu (2020), with a
transaction-cost extension chosen by the team. Test whether model complexity is
associated with higher portfolio turnover, then evaluate profitability after
charging a transparent cost per dollar traded.

The corrected original-WRDS panel is complete through December 2024 target
returns, and its final formation check and the actual GPU probe have passed.
The next stage runs the full 1987 test year for all 13 models before expanding
to the full sample. Completed empirical tables are still pending.

| Section | Description |
|---------|-------------|
| Goals | Project objectives and success criteria |
| Data Sources | Description of datasets and how they are obtained |
| Methodology | Approach, methods, and implementation details |

```{toctree}
:maxdepth: 1
:caption: Project Details

project_overview/goals
project_overview/data_sources
project_overview/methodology
```

## To-Do

- [x] Define replication, sample-update and transaction-cost objectives
- [ ] Set up data pipeline and validate outputs
- [ ] Explore and document datasets
- [ ] Build initial charts and notebooks
- [ ] Write up findings
- [x] Initialize project from template
