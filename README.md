# P12: Empirical Asset Pricing via Machine Learning

FINM 32800 final project: replication and update of Gu, Kelly, and Xiu (2020).

**Status. The full 507 model-year historical `appendix` replication (1987–2016, 390/390) and update (2017–2025, 117/117), together with the Transaction-Cost Extension (`table_costs.csv` and `figure_costs.png`), are complete and staged in `publication/p12/` (v3 full `appendix` run: 893/1,295 historical checks pass, 402 outside tolerance, 0 missing — up +136 passes from v1's 757/1,295 — and 9/9 update data checks pass).**

## Team

| Member | GitHub |
| --- | --- |
| Ivonne Li | [ivonnejq](https://github.com/ivonnejq) |
| Sally Cheng | [ChengSanli](https://github.com/ChengSanli) |
| Henry Liu | [HanyangLiu17](https://github.com/HanyangLiu17) |
| Jiarui Feng | [JiaruiFeng2004](https://github.com/JiaruiFeng2004) |

## Run and compare both replications

| Course task | Inputs and owner | Output |
| --- | --- | --- |
| `study` | Ivonne's panel, annual training and exhibit modules in `src/gkx_*.py` | Ivonne's six tables and three figures for each period |
| `jerry_study` | Jerry's independent feature, model and report modules in [replications/jerry](replications/jerry/README.md) | Separate fixture or audited original and update |
| `study_costs` / `transaction_costs` | Hanyang and Sally's shared cost calculation using Ivonne's freshly assembled / pinned monthly portfolios | Cost scenarios, turnover, returns, figures and source hashes |
| `team_study` | Both independent studies and the extension from Ivonne's output | One directory containing `ivonne/`, `jerry/`, `transaction_costs/`, `comparison/`, an index and a ChartBook manifest |
| `team_collect` | Ivonne's reviewed exhibits, Jerry's exported or final tables, and the pinned cost run | Same directory layout, using existing historical estimates |
| `team_site` | The collected results and an executable data tour | Joint ChartBook with underlying dataframes, charts and notebook |
| `team_report` | Same verified inputs as `team_collect` | One LaTeX PDF with the original sample, update, cost extension and an independent Table 1 appendix |
| `jerry_ridge` (optional) | Jerry’s independent annual panel and validation dates | [Two ridge specifications and paired benchmark scores](extension/jerry_ridge/README.md), in a separate directory |
| `review_report` | Reviewed historical aggregates and the cost extension | Course LaTeX PDF, with original and update coverage |

From a clean clone, run the course workflow with Python 3.12 and uv. The default fits both offline fixtures, runs both test suites and builds their shared output. The fixture studies use different generated securities and dates.

```bash
uv sync --locked --python 3.12
uv run --locked python -m doit
```

Open `_output/team-fixture/index.html`. For historical tables already exported from Midway, use the following command. A handoff archive enables checks against Ivonne's publication. An optional `jerry_status=/path/to/gkx-midway-status.json` incorporates a timestamped Midway status snapshot.

```bash
uv run --locked python -m doit jerry_tables=/path/to/tables.zip handoff=/path/to/gkx_handoff_final_v3.zip team_output=_output/team-review team_report team_site
```

The historical command also writes `_output/team-report/report.pdf`. LaTeX uses a working TeX Live installation or Tectonic.

For full independent historical computation, produce the signed Jerry campaign using its launcher and repair jobs; the original and update periods are rendered from its checked models. Ivonne's `study` uses her own prepared panel. The combined PyDoit entry point accepts both, retains the original period stocks and update stocks for each implementation, and gathers the tables after both have finished. Execute this heavy step on a compute node or workstation. The `appendix` profile and `GKX_NN_MACRO_SCALE=0` identify Ivonne's v3 run.

```bash
export GKX_NN_MACRO_SCALE=0
uv run --locked --with-requirements scripts/team/jerry-requirements.txt python -m doit mode=historical profile=appendix end=2025-12 prepared=/path/to/ivonne-prepared output=/path/to/ivonne-run jerry_run=/path/to/latest-run jerry_repair=/path/to/gkx-repair-v1 jerry_final=/path/to/gkx-repair-v1/final team_output=_output/team-historical team_study
```

The root `uv.lock` is part of Ivonne's historical checkpoint fingerprint. The Jerry tasks load their two pinned PDF and WRDS drivers when needed while preserving that fingerprint. The default ChartBook continues to consume Ivonne's tables. Jerry's catalog uses the names and score conventions of his implementation. The cross-check retains both observation counts, flags nonconverged fits, and only computes Table 1 differences on complete matching calendars. The two implementations can select different stock-months within those calendars.

## Research question

Can machine learning improve out-of-sample stock return prediction by capturing
nonlinear interactions among firm characteristics and macroeconomic conditions?

## Replication and update

| Deliverable | Status |
| --- | --- |
| Point-in-time panel with 94 stock characteristics, eight macro predictors, industry dummies and interactions | Built for both periods from WRDS v3 (with CRSP CIZ terminal delisting returns and `binary_mode="zero_one"`; median Spearman 0.996 across 78 author `datashare.zip` features). Historical SIC definitions still differ slightly from the authors' public sample. |
| Tables 1, 3 and 5 for stock- and portfolio-level forecasts | Built from all 390 original-sample full `appendix` forecasts (Table 1: 12/12 regularized/ML models pass on both `all` and `bottom_1000`). `validation.csv` records all 1,295 checks (893 pass, 0 missing). |
| Table 4 and Figures 4 and 5 for predictor importance | Built from the original-sample annual fits (Figure 5 top-20 overlap: 15/20 pass; RF/GBRT binary hijacking resolved). Under unscaled empirical macro inputs (`GKX_NN_MACRO_SCALE=0`), NN1–NN5 concentrate Table 4 importance on `dp` and `ep`. |
| Tables 7 and 8 and Figure 9 for portfolio performance | Built from the original-sample forecasts (Table 7: 475/528 = 90.0% pass; Table 8: 120/192 = 62.5% pass, reporting return and turnover coverage for each strategy). |
| Update through the latest common data month | The update uses the same full `appendix` profile (10-seed neural ensembles and Table A.5 grids) and ends in December 2025 (9/9 update checks pass). |
| Report, data-tour notebook and ChartBook | Staged in `publication/p12/` and rendered into `docs/` (`docs/report.pdf`, `docs/index.html`, and executed `data_tour.zip` archives). |

The initial replication dates are March 1957 through December 2016, with
out-of-sample evaluation beginning in 1987. Do not randomly shuffle time periods.

## Extension: Transaction costs and the economic value of machine learning

Our agreed extension evaluates whether the gross investment performance of
machine-learning forecasts survives their trading requirements. For a
quantitative researcher choosing among signals, the tool separates absolute
profitability from incremental economic value relative to a low-dimensional
OLS-3 benchmark. It is a fixed-strategy stress test, not a cost-aware model fit.

### Research design and deliverables

1. Compare all twelve models in the paper's forecast-sorted H-L portfolio
   exhibits (the unrestricted OLS is not a portfolio model in these exhibits).
   Examine the association of full turnover and gross returns across families,
   and within neural-network depths. The associations are descriptive, not causal.
2. Apply an explicit proportional fee per dollar bought or sold to each month's
   portfolio return. The default grid is 0, 5, 10, 25 and 50 bps. One-way
   reported turnover is half full turnover; use the verified `full_turnover`
   column directly. Each strategy has one dollar long and one short per dollar
   of reference capital. Compare models on the common observed calendar.
3. Compute net means, annualized Sharpe, both ordinary and log drawdown,
   illustrative wealth, absolute break-even fees and portfolio rankings.
4. Compare net return with same-fee OLS-3. Decompose the premium into gross
   advantage and extra trading-cost drag, and classify relative cost crossings
   (a relative crossing does not establish absolute profitability). Paired
   monthly HAC intervals with three lags are descriptive uncertainty, not
   multiplicity-adjusted selection tests. Decompose original-to-update mean
   performance changes into gross changes and cost savings.
5. Compare both VW and EW portfolios and flag months with no cross-sectional
   prediction variation. Retain the delivered deterministic tie-breaking rule;
   neither returns in those months nor low turnover establish forecast skill.
   Security-specific spreads, borrowing, financing, market impact, portfolio
   redesign and capacity are not modeled.

### One research workflow

The mean-cost and monthly approaches use one underlying analysis, with the
mean-cost formula retained as an independently checked identity. Sally Cheng's
aggregate method and Henry Liu's monthly diagnostics are integrated into the
same results. Original contributions remain in Git history.

| Component | Purpose |
| --- | --- |
| `publication/p12/transaction_cost_inputs/` | Reviewed monthly portfolio-level input, source hashes and full handoff audit |
| `src/gkx_cost_inputs.py`, `src/gkx_handoff_audit.py` | Input validation, calendars, coverage, Table 8 reconciliation and provenance |
| `src/gkx_costs.py` | Unified numerical engine for all models; costs, paths, model-family comparisons, benchmark premiums and period changes |
| `src/gkx_average_costs.py` | Independent arithmetic-average identity used as validation, not a second report |
| `src/gkx_transaction_costs.py`, `src/gkx_cost_report.py` | Task entry point and generated findings, exhibits and LaTeX chapter |
| `extension/transaction_costs/README.md` | Method, input schema, output definitions and reproduction instructions |

Read the [research findings and exhibits](extension/transaction_costs/FINDINGS.md)
for the economic results under the default fee grid. A reader can change the fee grid without WRDS credentials or annual model
fitting. The original aggregate input remains immutable. Model performance
under projected or untested fees should not be confused with realized costs.
The update of the original paper is a separate deliverable.

Validation checks complete prediction counts and observed portfolio-weight
coverage, source hashes, nonnegative full turnover, zero-fee return recovery,
monotone mean net returns with fees, the arithmetic mean-cost identity and
agreement with the published replication under the shared scenarios. No missing
return or turnover is silently filled with zero. Summary results, chart sources
and a portable executed data tour are registered on the project site.

## Data and validation

| Source | Purpose | Access |
| --- | --- | --- |
| CRSP on WRDS | Stock returns, market equity, trading characteristics | Licensed |
| Compustat and CRSP-Compustat links on WRDS | Accounting characteristics and firm links | Licensed |
| Amit Goyal's website | Welch-Goyal macro predictors | Public |
| Dacheng Xiu's supporting materials | Characteristic definitions and reference checks | Public, subject to availability |

Validation will check stock-month uniqueness, link validity, availability-date
lags, time splits, filter counts, and missingness/coverage over time. Reconcile
selected characteristics with independent references where available. Set
tolerances before inspecting replication results. Produce a coverage table
and an annual coverage figure with explanatory captions.

Raw licensed data, passwords, tokens, and local `.env` files must stay outside
Git. The fixture and public-input workflows run without data access credentials.

## Setup and run

Install uv and Python 3.12. PDF and site builds require LaTeX with
`latexmk` and `pdflatex` on PATH.

```bash
uv sync --locked --python 3.12
uv run --locked python -m doit transaction_costs verify_cost_publication
uv run --locked python -m doit review_report review_site
```

The commands above regenerate the **real historical extension** from the
reviewed, portfolio-level aggregate snapshot, and build the full reviewed PDF
and local ChartBook. They require no licensed raw data or model retraining.
Outputs are `_output/transaction_costs`, `_output/gkx-reviewed/report.pdf`,
and `_output/reviewed-site/index.html`. See the same report's full data tour
for sources and limitations. This is a reproducible analysis of the saved
portfolio outputs, not an independent refit of the 507 historical models.

To change the research assumptions (fees in bps; include zero):

```bash
uv run --locked python -m doit transaction_costs cost_bps=0,10,30,60 cost_output=_output/cost_alternative
```

The default offline command `uv run --locked python -m doit` runs tests,
a labeled synthetic end-to-end study and the reviewed historical extension.
Use `uv run --locked python -m doit pdf site` for a wholly synthetic report
and notebook under `_output/gkx-fixture` and `docs/`. Synthetic outputs are
not evidence about real investments.

### Historical inputs

`uv run --locked python -m doit public_inputs` downloads Welch–Goyal,
Kenneth French and FRED monthly inputs. It records checksums and the latest
consecutive month supported by the public sources in
`_data/gkx-public/manifest.json`.

The historical workflow reads the authorized WRDS snapshot under
`_data/gkx-historical-2025` by default. It expects six Parquet files.

| File | Contents |
| --- | --- |
| `stocks.parquet` | Monthly CRSP, including inactive securities' realized returns when available, exchange, SIC group and point-in-time S&P 500 membership |
| `daily.parquet` | Daily CRSP returns, closing price, volume, shares and bid/ask |
| `annual.parquet` | Compustat annual fundamentals by GVKEY and fiscal statement date |
| `quarterly.parquet` | Compustat quarterly fundamentals and earnings announcement dates |
| `links.parquet` | Valid-date CCM link history between PERMNO and GVKEY |
| `market.parquet` | Daily CRSP equal-weighted market returns, including distributions |

When ready to authenticate, run the explicit WRDS exporter. It uses
`WRDS_USERNAME` and libpq authentication through `~/.pgpass`. Use a new
snapshot destination when refreshing an export.

```bash
uv run --locked python src/gkx_wrds_export.py --connect --through 2025-12 --output _data/gkx-historical-2025
```

December 2025 is the latest month jointly covered by the public predictors and
the verified CRSP returns. The original evaluation spans January 1987 through
December 2016. The update spans January 2017 through December 2025 and follows
the same annual refits and rolling validation design. The first update
forecast uses the December 2016 formation values.

```bash
uv run --locked python -m doit mode=historical pdf site profile=appendix jobs=4
```

The `pdf` and `site` tasks run preparation, training, exhibit assembly and the same `study_costs` extension as dependencies. Fee changes rerun the downstream cost task without refitting unchanged models. Use
`prepared=PATH` to reuse a prepared panel, or `snapshot=PATH` to use a WRDS
export stored elsewhere. For a separate original-only run, use the December
2016 snapshot under `_data/gkx-historical` and select the cutoff explicitly.

```bash
uv run --offline --locked python -m doit mode=historical end=2016-12 output=_output/gkx-replication site_dir=_output/gkx-replication/site profile=course jobs=4 pdf site
```

Once the environment and input snapshots are in place, this command uses local
files. For an already prepared original panel built with the current feature
definitions, add `prepared=PATH`. Use `verify_replication` with the same
configuration to test the original sample against the prespecified tolerances.
A failed check prints counts by exhibit and exits with a nonzero status. The
PDF and ChartBook remain available for inspecting those differences.

For an update based on an existing original run, provide
`prefix_prepared=PATH` and `prefix_output=PATH` to the historical command.
The first points to the December 2016 prepared panel, and the second points
to the original result directory for the same profile. The pipeline verifies
the prefix and imports its completed forecasts before training. If the original
run is complete, only the 117 model-year forecasts for 2017 through 2025
need to be fitted. Use `prepared=PATH` as well if the combined update panel
has already been prepared with that prefix.

On a machine with limited memory, the serial runner starts a fresh process
for each group of model years and reuses completed checkpoints. Use the
same panel and output paths when restarting after an interruption.

```bash
GKX_COURSE_DEVICE=cuda bash scripts/run_gkx_course.sh \
  _output/gkx-original/prepared-terminal-returns _output/gkx-replication \
  _output/gkx-update-current/prepared _output/gkx-update-current/course
```

Omit `GKX_COURSE_DEVICE=cuda` for a CPU-only run. The runner defaults to six
CPU workers. Set `GKX_COURSE_JOBS` to adjust this. Once training is complete,
the runner builds both reports and sites, writes an `acceptance.log` for each
original-sample comparison and writes `update/acceptance.log` for the updated
sample's data checks. Exit code 3 means at least one numerical check failed.
Set `GKX_COURSE_FINALIZE=1` to verify the full artifacts, stage the local
`publication/p12` bundle, and update `docs/` at the end of this historical run.
While fitting GBRT, the serial runner stores its float64 training and validation
matrices in a temporary disk directory within the original output. Run it on
a filesystem with enough space for those matrices.

On Midway, submit one array task per forecast year from the repository root
with a shared prepared panel and output directory for each sample. The array
tasks reuse checkpoints and accept an optional list of model names after the
first forecast year.

```bash
sbatch --account=finm32800 --partition=caslake --array=0-29%6 \
  scripts/run_gkx_midway.sh \
  _output/gkx-original/prepared-terminal-returns _output/gkx-replication 1987
sbatch --account=finm32800 --partition=caslake --array=0-8%6 \
  scripts/run_gkx_midway.sh \
  _output/gkx-update-current/prepared _output/gkx-update-current/course 2017
```

Choose array concurrency to fit the allocation and set the Slurm memory and
time limits if the node or model requires more. The default is CPU. GPU jobs
require a GPU allocation and `GKX_DEVICE=cuda`. Once both arrays have finished,
run the serial command above to inherit the original checkpoints, finish any
missing fits, and produce the reports and validation logs.

`device=cuda` enables CUDA for neural estimators and for the penalized models
when their inputs fit on the device. The `course` profile
fits all eligible training and validation observations, reduces the model
grids and neural ensembles, and uses up to 63 histogram bins for boosting. The
`appendix` profile uses denser candidate grids and the ten-network ensemble.
On compatible Linux CUDA systems, `GKX_CUDA_SPLINES=1` enables compact GLM
input storage while preserving the spline basis and the matrix product order.
It uses Triton from the Torch environment. When its installed path contains
spaces, `TRITON_PTXAS_PATH` can point to a space-free symlink to `ptxas`.
The `diagnostic` profile uses smaller grids and up to 12,000 seeded rows each
per annual fit and validation window. It forecasts every eligible held-out
stock-month. Use it to check data alignment and exhibit generation before
submitting the full fitting jobs.

The report measures two reductions on the first forecast year. PLS and PCR
compare the six-setting course grid with all 100 component counts. NN4
compares three with ten members at the saved course candidate's settings,
using the same first three seeds and the device recorded in its checkpoint.

```bash
uv run --offline --locked python -m doit mode=historical profile=diagnostic prepared=_output/gkx-update-current/prepared prefix_prepared=_output/gkx-original/prepared-terminal-returns prefix_output=_output/gkx-replication-terminal-diagnostic output=_output/gkx-update-current/diagnostic site_dir=_output/gkx-update-current/diagnostic/site jobs=2 pdf site
```

Review `model_selection.csv` for per-model parameters and `validation.csv`
for the original-sample numerical checks. Thresholds in
`src/gkx_diagnostics.py` were set before viewing historical results. The
prepared panel preserves each month's raw feature coverage and the source
hashes. Historical training saves forecasts by year and model, so it can resume
after an interrupted run.

Regenerate figures from the pipeline after changing the code or inputs.
For the historical course sample, `assemble` reads the 390 saved checkpoints
and writes the figure data and images together without refitting the models.

```bash
uv run --offline --locked python src/gkx_training.py \
  --prepared _output/gkx-original/prepared-terminal-returns \
  --output _output/gkx-replication --profile course assemble
```

### Evaluation choices

The panel fills a missing CRSP monthly outcome from daily returns only when
every trading session from the first session of the month through the
terminal zero-price record has a valid return. It multiplies daily gross
returns through that record, using the same compounding convention as CRSP
CIZ. Monthly observations take precedence. Other gaps stay missing.
[CRSP CIZ return methodology](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Databases_Summary_of_CIZ_Differences_to_Legacy_Files.pdf#page=2)

Table 5 uses the expanding mean of portfolio returns observed before each
forecast month (`prior_mean_r2_pct`). The paper describes a naïve constant
forecast and leaves its estimation window unspecified. The export also includes
the zero-benchmark score (`r2_oos_pct`). Table 3 and
Table 8 use a three-month HAC bandwidth. Portfolio results report their
paired-month counts. They rescale observed holdings within a leg when at least
95% of the formation weight has realized returns. The same minimum applies to
prior holdings when calculating turnover. Table 8 reports months with rescaled
prior weights and months with insufficient coverage. Figure 9 compounds
monthly excess returns for the value-weighted deciles and the S&P 500,
restarting each affected path after a missing month. The update uses
prior holdings for its first turnover observation when those holdings are present.
The model implementation
discovers two-digit SIC groups within each training window and records the
resulting count. Full replication requires reconciling the industry coding
against the paper's 74 dummies and verifying CRSP version and Compustat filing
and revision differences in the historical panel.

`scripts/audit_gkx_ols.py` quantifies which years account for the full-feature
Huber OLS error and reconstructs its effective slopes from saved forecasts.
The audit measures training support for the implicated characteristics and
records differences in the underlying accounting definitions.

The asset-growth characteristic follows the sign in the authors' public panel.
The comparison paired the public values with Compustat available by the
formation date from March 1957 through July 1971. In that sample 97.6% of the
paired values match the negative of current-to-prior asset growth. The optional
`src/gkx_author_audit.py` command compares the prepared panel with the complete
months in a local prefix of the authors' public ZIP and records the byte range,
checksum, panel overlap and feature-level rank correlations.

## Repository structure

- `src/gkx_inputs.py` and `src/gkx_*features.py` acquire public inputs and build dated features.
- `src/gkx_panel.py` aligns accounting and stock observations and ranks the panel.
- `src/gkx_models.py` fits models and produces forecasts and importance measures.
- `src/gkx_exhibits.py` and `src/gkx_diagnostics.py` compute tables, figures, and validation.
- `src/gkx_prepare.py` writes the ranked panel, coverage, and source manifests.
- `dodo.py`, `src/gkx_training.py`, `src/gkx_study.py`, and `src/gkx_report.py` orchestrate the study and render results.
- `chartbook.toml` records published aggregate series and their sources.
- `tests/` exercises the code without WRDS credentials.

## Collaboration and submission

Use feature branches and pull requests. Each PR must be reviewed by another
group member before merging. Each member should author a merged PR and review
a teammate's PR. Everyone should understand the full pipeline.

The graded version is `main` as it stands 24 hours before the final meeting.
The final project must run from a clean clone following this README alone.

The `Publish historical ChartBook` workflow for the reviewed appendix snapshot can be dispatched from GitHub
Actions after Pages is configured to use Actions and the team has reviewed
the publication inputs. To stage those inputs from a complete two-period
historical `appendix` run, stage in a new directory first; use the aggregate export command below and review
the generated files before committing the publication package.

```bash
uv run --offline --locked python src/gkx_site_publication.py \
  _output/gkx-update-appendix-v3 _output/review-candidate --profile appendix
```

The workflow rebuilds the unified costs, report, and ChartBook catalogs
from the reviewed aggregate input. A replacement historical snapshot needs a
fresh reviewed aggregate pin in `transaction_cost_inputs/` and source audit;
failing to match the committed `END_DATE` or source hashes stops the rebuild.
Do not publish newly generated data or modify the site before review.

## Template provenance

Generated with `cruft create` from
[cookiecutter_chartbook](https://github.com/backofficedev/cookiecutter_chartbook).
The template commit and rendering context are recorded in `.cruft.json`.
Post-generation cleanup hooks were disabled to preserve optional template files.

## Reference and course requirements

Gu, Shihao, Bryan Kelly, and Dacheng Xiu. 2020. "Empirical Asset Pricing via
Machine Learning." *The Review of Financial Studies* 33(5): 2223-2273.
[DOI](https://doi.org/10.1093/rfs/hhaa009).

- [P12 project description](https://finm-32800.github.io/FinalProject/potential_final_projects.html#empirical-asset-pricing-via-machine-learning)
- [Internet appendix](https://dachxiu.chicagobooth.edu/download/ML_supp.pdf)
- [Final project rubric](https://finm-32800.github.io/FinalProject/final_project_rubric.html)
