# P12: Empirical Asset Pricing via Machine Learning

FINM 32800 final project: replication and update of Gu, Kelly, and Xiu (2020).

**Reviewed historical results.** Ivonne’s v4 publication contains all 390 original and 117 update model-years. In the original sample 910 of 1,295 prespecified checks pass and 385 fall outside tolerance. All nine update data checks pass. PR 8 corrects full OLS to −3.3266% for 1987–2016. The transaction-cost extension uses Ivonne’s final v4 handoff, audited by Henry. Its eight portfolio, turnover, coverage and Table 8 CSVs match v3 byte for byte.

## Team

| Member | GitHub |
| --- | --- |
| Ivonne Li | [ivonnejq](https://github.com/ivonnejq) |
| Sally Cheng | [ChengSanli](https://github.com/ChengSanli) |
| Henry Liu | [HanyangLiu17](https://github.com/HanyangLiu17) |
| Jiarui Feng | [JiaruiFeng2004](https://github.com/JiaruiFeng2004) |

## Reproduce the project

Open the [published ChartBook](https://hanyangliu17.github.io/p12_gu_kelly_xiu_2020/) for the historical results, report PDF, data tours and transaction-cost analysis.

Install Git, **uv**, Python 3.12 and a TeX distribution with `latexmk` and `pdflatex` (or Tectonic). On Ubuntu the TeX packages are `latexmk texlive-latex-extra`. From a clean clone of the graded commit, run the following in Bash or PowerShell.

```bash
git clone https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020.git
cd p12_gu_kelly_xiu_2020
uv run --locked --python 3.12 python -m doit
```

**Open `_output/reviewed-site/replication_tables.xlsx`** for Tables 1, 3, 4, 5, 7 and 8. Its twelve sheets contain the original sample and the update from Ivonne’s v4 [PR #8](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/pull/8). The same numbers appear in `_output/reviewed-site/report.pdf` and the ChartBook at `_output/reviewed-site/index.html`. GitHub Actions also packages the workbook, PDF and audit receipts as `gkx-v4-reviewed-results` on successful builds.

The same source tables are available directly in the [original period](publication/p12/original) and [update period](publication/p12/update) directories. The [v4 handoff archive](publication/p12/handoff/monthly_inputs.zip) contains the nine audited inputs.

### Rebuild within the grading window

The default command runs `review_tables` → `review_report` → `review_site`. It starts from committed historical inputs and works independently of a WRDS login, Midway and any unfinished refit. The first invocation installs the locked dependencies. After installation the build can run offline. To get the workbook and economic results on a machine without TeX, run `uv run --locked --python 3.12 python -m doit review_tables` and open `_output/gkx-reviewed/replication_tables.xlsx`. Installing TeX and rerunning ordinary `doit` adds the PDF and site.

| Input available in a clean clone | What the pipeline does |
| --- | --- |
| Monthly forecast counts, decile portfolios and turnover for 1987–2016 and 2017–2025 | Restores a nine-file v4 handoff at `_output/gkx-reviewed/handoff/`, verifies all eight CSVs plus the native v4 run summary against Henry’s independent audit, and checks the calendar against realized monthly counts. |
| Monthly portfolios, returns and turnover | Recomputes every Table 7 statistic and the return, drawdown, trading and coverage fields in Table 8. Rebuilds trading costs for twelve models at both weights and compares the results with the published cost scenarios. |
| The reviewed v4 exhibit CSVs and figures | Checks all 37 publication files against v4; checks the six tables and Figure 5 against the applicable paper or data targets. Tables 1, 3, 4 and 5, the Table 8 factor regressions and the research figures use the saved exhibit values for this build. The workbook preserves v4’s released values and rounding. |
| The two validation ledgers | Re-evaluates all 1,295 original checks and nine update checks. The PDF includes the misses. `validation_audit.json` and `handoff_audit.json` record the checks and their inputs. |

The two periods’ handoff data CSVs are byte-identical across v3 and v4. The restored run summary is byte-for-byte identical to the native v4 summary, including the revised OLS input fingerprint. Its SHA-256 and those of all eight CSVs match Henry’s pinned v4 audit. The ZIP is repackaged for this repository. The research workbook uses all thirteen Table 1 models. The paper’s portfolio exhibits and the cost extension use twelve.

### Independent refit and engineering checks

| Goal | Command from repository root | Output |
| --- | --- | --- |
| Refit the released historical specification with licensed inputs | `uv run --locked --python 3.12 python -m doit refit_reviewed` | 507 model-years, the six tables, costs, PDF, site and a cell-level `refit_vs_reviewed.csv` under `_output/gkx-reference-refit/`. |
| Exercise both implementations on a small synthetic panel | `uv run --locked --python 3.12 python -m doit mode=fixture reproduce` | A separate, labeled demonstration under `_output/unified-fixture/`. |
| Run both test suites | `uv run --locked --python 3.12 python -m doit tests jerry_tests` | Unit and data-validation results. CI also exercises the fixture and builds the graded historical publication. |
| Run the exploratory two-engine historical comparison | `uv run --locked --python 3.12 python -m doit mode=historical reproduce` | Per-author forecasts and the selected research portfolio under `_output/unified-historical/`. |

To resume a historical refit, keep the same output directory. An authorized prepared panel can be supplied with `prepared=/path/to/prepared` before `refit_reviewed`. This task uses Ivonne's appendix specification, including zero/one binary features and unscaled neural-network macro inputs, verifies the cutoff and panel fingerprint, and compares every numeric cell against the released results. Hardware and data vintages can affect runtime and fresh estimates. The default submission command can run in a second terminal during training.

### Optional local access settings

The reviewed build and fixture use no credentials. For licensed or cluster jobs, copy `.env.example` to `.env` at the repository root (`Copy-Item .env.example .env` in PowerShell or `cp .env.example .env` in Bash). Shell variables override the local file. Keep `.env` private. The analysis dates live in `src/settings.py`.

- **WRDS.** With a terminal attached the exporter asks for a missing username, tries PostgreSQL authentication, and asks for a hidden password if the server requests one. Approve any WRDS Duo request on your own device. For unattended jobs, set `WRDS_USERNAME` and use a PostgreSQL password file. Its entry is `wrds-pgdata.wharton.upenn.edu:9737:wrds:YOUR_USERNAME:YOUR_PASSWORD`. The default is `~/.pgpass` with mode 0600 on Unix or `%APPDATA%\postgresql\pgpass.conf` on Windows. `PGPASSFILE` selects a different absolute path. A locally stored `WRDS_PASSWORD` is also supported. An interactive password is held only for the current export.
- **Midway.** The default build and local refit use your own machine. For the optional sync script, set `MIDWAY_SSH` to your OpenSSH alias or `your-cnetid@midway3.rcc.uchicago.edu`. Set `MIDWAY_RUN` when the campaign belongs to a teammate who has granted you access. OpenSSH handles the password, keys and Duo prompts in the terminal. A Slurm fit runs after logging into the cluster; `MIDWAY_ACCOUNT` and `MIDWAY_PARTITION` are optional defaults, and explicit PyDoit options take precedence.

### How the optional two-engine research workflow runs

1. `unified_data` verifies or constructs Ivonne’s dated, ranked stock-month panel, computes its fingerprint and writes an immutable plan. Use `prepared=/path/to/prepared` to reuse an authorized prepared copy or `snapshot=/path/to/raw` to build from a WRDS export. The run records the eligible universe, raw coverage and return dates once for both implementations.
2. `unified_fit` runs Ivonne’s estimators in `src/gkx_models.py` and Jerry’s estimators in `replications/jerry/src/gkx/`. Each writes a separate annual directory with forecasts, ablations, selected parameters and a receipt. New fits retain their weights. Jerry’s training keeps restartable validation candidates, ablation progress, and optimizer state for accelerated ENet/GLM fits. The C++ spline/tree and optional CUDA backends must pass their fold checks. Numerical tolerances and Table 1 score accumulation use double precision where specified.
3. `reproduce` verifies the forecast keys, input identity, finite forecasts, importance, and reported convergence. It selects an entire stock-forecast vector for a model-year. Both independent sets of results remain available. Selected stock forecasts generate the six tables, three research figures, monthly holdings-based returns and turnover, including the December-to-January update transition. Hanyang and Sally’s PR 7 then consumes these monthly portfolios, counts and Table 8. Its receipt hashes identify the exact inputs. The extension also reports flat-signal robustness on common and conditional calendars.
4. The selected PDF, executed data tours and three ChartBook catalogs are available under the path recorded in `_output/unified-historical/current.json` (or `unified-fixture`). Open `site/index.html` or `report.pdf`. Inspect `authors/{jerry,ivonne}/`, `model_year_selection.csv`, `candidates.csv`, `stock_history_benchmark.csv` and `comparison_to_paper.csv`. The last file aligns up to 1,285 paper cells across six exhibits per period. Update-period paper values are blank. If both sources fail a model-year, the attempt writes partial tables, coverage and the comparison to `audits/` and reports its location in `latest_attempt.json`. The previous complete release remains accessible.

### Selection and benchmarks

The primary historical replication comparisons for each author remain independent. The optional combined historical estimate is calibrated against the published evidence. GKX Table 1 reports pooled 1987–2016 statistics for all stocks, the largest 1,000 and the smallest 1,000. The authors do not print a year-by-year target. For each model, the default `policy=paper` minimizes the mean absolute gap in percentage points from these three **pooled** scores. It adds annual sums of squared errors and benchmark sums before division. An exact nearest-neighbor search over two halves of the eligible annual switches finds the global minimum up to numerical ties. A documented annual reference, supplied with `annual_targets=path.csv` and columns `year,model,universe,r2_oos_pct,source`, overrides the pooled choice for that year. Original-window calibration uses realized sample outcomes and is retrospective. Its reported closeness cannot establish independent out-of-sample performance.

For the update, or for every year with `policy=validation`, compare pre-test validation MSE when both scores use matching samples. In a tie or when comparable losses are unavailable, choose Ivonne. If only one candidate is eligible, use it. The update supplies no paper targets. An original model missing an entire year from both sources cannot be calibrated against the full 30 years. The independent audit includes available outputs with reported convergence failures, explicitly flagged.

Table 1 follows GKX’s zero excess-return benchmark for individual stocks. The supplemental `stock_history_benchmark.csv` scores both authors and the selected forecasts against each stock’s strictly prior, expanding observed mean, with matched sample counts. Table 5 uses each portfolio’s strictly prior expanding mean for both authors. Its `r2_oos_pct` and `prior_mean_r2_pct` agree. `zero_r2_oos_pct` reports the sensitivity. Each benchmark uses returns observed before the forecast month. The smoothing period for the portfolio mean is a project choice. Table 8 uses the paper’s log drawdown for replication checks and records simple drawdown and full two-way turnover separately.

### Run locally, on Midway or across machines

Local concurrency defaults to one annual author worker. `parallel=2 jobs=4` permits two workers, with four CPU threads per worker. Each concurrent fit can hold a large annual feature matrix. `worker_timeout=3600` enforces a one-hour limit **per model-year** locally and continues with the other work. On Midway, run this inside a login session with Slurm, a shared project directory, the locked environment and an authorized prepared panel. The driver waits for both arrays and then publishes the results. An allocation for the driver is advisable when panel preparation or final assembly is large.

```bash
uv run --locked --python 3.12 python -m doit mode=historical backend=slurm prepared=/path/to/prepared slurm_account=finm32800 slurm_partition=caslake slurm_memory=48G walltime=12:00:00 parallel=4 jobs=4 reproduce
```

Choose resources for the actual cluster. To request a CUDA allocation, configure a GPU partition and pass `device=cuda slurm_gres=gpu:1`. With Slurm, `parallel` limits concurrent allocations per author. Local workers and Slurm arrays reuse shards after verifying their identity and file checksums. Passing `action=resume` retries missing, damaged or explicitly nonconverged fits. Follow the foreground log or use a second terminal.

```bash
uv run --locked python scripts/team/unified_status.py _output/unified-historical --watch 30
```

For independent machines, check out the same commit and copy the same prepared directory through an authorized channel. Run `uv run --locked python -m doit mode=historical prepared=/path/to/prepared unified_data` on each machine. Its output gives that machine’s plan path. The following example assigns one forecast year/model to each location. Omit `GLM` or `NN5` to run the entire author-year. Use the Python environment in which the locked project is installed.

```bash
uv run --locked python src/gkx_unified.py worker /path/to/local-plan.json jerry 2006 GLM
uv run --locked python src/gkx_unified.py worker /path/to/other-plan.json ivonne 2006 NN5
```

Collect each machine's author/year/model directories intact under one directory per author. The following command imports compatible results, retrains missing or rejected shards locally, selects and builds the report. An old native forecast needs evidence from its original manifest that it used this prepared panel. An aggregate `tables.zip` or monthly handoff can document an independent result but cannot reconstruct stock-level forecasts for the combined exercise.

```bash
uv run --locked python -m doit mode=historical prepared=/path/to/prepared action=resume jerry_source=/path/to/jerry ivonne_source=/path/to/ivonne reproduce
```

Use `action=forecasts` to restrict the run to supplied predictions. `action=weights` uses trusted local weights, fitted transforms and ablations; transfer of student-trained historical weights is a separate delivery. New files are hash-checked. A missing candidate falls back to the other implementation. No private server or personal SSH key is embedded in the reproduction command.

### Bring the local checkout up to the Midway snapshot

From the new checkout, the following command uses the same OpenSSH destination as VS Code. It reads the live campaign ledger and copies the most recent completed table archive matching its signature. Replace `my-midway-alias` with the actual Midway alias, or omit `--host my-midway-alias` for the repository’s configured RCC account. SSH may request Duo. The computer running this command receives the files.

```bash
uv run --locked python scripts/team/sync_midway.py --host my-midway-alias --tables
```

The dated reference in `data_manual/gkx/midway_status_20261210.json` records 455/507 completed model-years, 40 submitted and 12 blocked at 07:39:52 Chicago time on December 10. The 07:38:58 quality check accepted 436. The available December 9 table export covers 452, and the controller’s additional completed preparation task explains its display of 456 DONE. Fresh downloaded tables and current job IDs stay in `_output/midway-sync/`. To reproduce the six-table comparison using the unchanged Jerry export and the v4 Ivonne publication:

```bash
uv run --locked python scripts/team/archived_comparison.py /path/to/tables.zip _output/historical-comparison.csv
```

Archived Table 5 zero-baseline values, Table 3 lag differences and Table 8 turnover conventions are labeled. Empty model columns denote missing full-period runs.

### Course publication

The root `dodo.py`, `chartbook.toml` and `pyproject.toml` define the run graph, catalogs and Python environment. With Settings → Pages → Source set to GitHub Actions, the Pages workflow builds the same v4 site on pushes to `main` and on manual dispatch from `main`. The optional `stage_selected_publication` task writes exploratory comparisons locally under `_output/selected-publication`. The instructor grades the commit on `main` 24 hours before the meeting. [Course rubric](https://finm-32800.github.io/FinalProject/final_project_rubric.html)

### Independent legacy entry points

Ivonne’s original `study`, Jerry’s `jerry_study`, and `team_collect` remain available for comparing archived independent vintages. To import a real Jerry table export alongside the published Ivonne results, run `uv run --locked python -m doit jerry_tables=/path/to/tables.zip team_collect`. Jerry’s optional ridge extension and the independent campaign tools live in `extension/jerry_ridge/` and `scripts/team/`.

## Research question

Can machine learning improve out-of-sample stock return prediction by capturing
nonlinear interactions among firm characteristics and macroeconomic conditions?

## Replication and update

| Deliverable | Status |
| --- | --- |
| Point-in-time panel with 94 stock characteristics, eight macro predictors, industry dummies and interactions | Built for both periods from WRDS v3 (with CRSP CIZ terminal delisting returns and `binary_mode="zero_one"`; median Spearman 0.996 across 78 author `datashare.zip` features). Historical SIC definitions still differ slightly from the authors' public sample. |
| Tables 1, 3 and 5 for stock- and portfolio-level forecasts | Built from all 390 original-sample `appendix` model-years. All 13 Table 1 models fall within the specified tolerance for `all` and `bottom_1000`. The full historical check ledger is in `publication/p12/original/validation.csv`. |
| Table 4 and Figures 4 and 5 for predictor importance | Built from the original-sample annual fits (Figure 5 top-20 overlap: 15/20 pass; RF/GBRT binary hijacking resolved). Under unscaled empirical macro inputs (`GKX_NN_MACRO_SCALE=0`), NN1–NN5 concentrate Table 4 importance on `dp` and `ep`. |
| Tables 7 and 8 and Figure 9 for portfolio performance | In the original sample, 475 of 528 Table 7 cells and 122 of 192 Table 8 cells fall within the specified tolerances. Table 8 reports return and turnover coverage for each strategy. |
| Update through the latest common data month | The update uses the same full `appendix` profile (10-seed neural ensembles and Table A.5 grids) and ends in December 2025 (9/9 update checks pass). |
| Report, data-tour notebook and ChartBook | The reviewed command renders the aggregate inputs in `publication/p12/` to `_output/gkx-reviewed/report.pdf` and `_output/reviewed-site/index.html`, including executed data tours. |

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
6. Test the sensitivity of the main conclusions to flat forecasts. Repeat the
   model-level comparison using a fixed subset with known, nonflat forecasts
   throughout both periods while retaining the original common calendar.
   Examine affected models on their own nonflat months against OLS-3 on the
   same dates, with an additional check excluding transitions from flat
   forecasts. This is a retrospective diagnostic of the existing trades;
   the primary analysis retains all twelve strategies.

### One research workflow

The mean-cost and monthly approaches use one underlying analysis, with the
mean-cost formula retained as an independently checked identity. Sally Cheng's
aggregate method and Henry Liu's monthly diagnostics are integrated into the
same results. Original contributions remain in Git history.

| Component | Purpose |
| --- | --- |
| `publication/p12/transaction_cost_inputs/` | Reviewed monthly portfolio-level input, source hashes and full handoff audit |
| `src/gkx_cost_inputs.py`, `src/gkx_handoff_audit.py` | Input validation, calendars, coverage, Table 8 reconciliation and provenance |
| `src/gkx_costs.py` | Unified numerical engine for all models; costs, paths, model-family comparisons, benchmark premiums, period changes and flat-signal robustness |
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

Validation checks stock-month uniqueness, link validity, availability-date
lags, time splits, filter counts, and missingness/coverage over time. Reconcile
selected characteristics with independent references where available. The historical validation ledger records each target and tolerance. The pipeline produces a coverage table and an annual coverage figure with explanatory captions.

Raw licensed data, passwords, tokens, and local `.env` files must stay outside
Git. The fixture and public-input workflows run without data access credentials.

## Setup and run

Install uv and Python 3.12. PDF and site builds require a working TeX installation with `latexmk` and `pdflatex`, or Tectonic.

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

The default command builds the reviewed v4 release. To run the separate synthetic study explicitly, use `uv run --locked python -m doit mode=fixture reproduce`.

### Historical inputs

`uv run --locked python -m doit public_inputs` downloads Welch–Goyal,
Kenneth French and FRED monthly inputs. It records checksums and the latest
consecutive month supported by the public sources in
`_data/gkx-public/manifest.json`.

When the FRED CSV endpoint is unavailable, the public-input task can obtain the same unadjusted CPI-U series directly from BLS (CUUR0000SA0). For the released evaluation months it can reuse the monthly USREC shading flags from the two Figure 9 CSVs. Only the calendar and shading flag are read. The manifest identifies each fallback and its checksum. A later cutoff requires recession coverage beyond this release.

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

When ready to authenticate, run the explicit WRDS exporter. It uses the local access settings described above. Use a new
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
Set `GKX_COURSE_FINALIZE=1` to stage a separate candidate under `_output/course-candidate/` after a historical run passes acceptance.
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
the zero-benchmark score (`zero_r2_oos_pct`). Table 3 and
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

See the [seven-step workflow](WORKFLOW.md) for the handoffs, the [step workspaces](steps/README.md) for checks and output links, and the [project status](PROJECT_STATUS.md) for remaining submission items.

Use feature branches and pull requests. Each PR must be reviewed by another
group member before merging. Each member should author a merged PR and review
a teammate's PR. Everyone should understand the full pipeline.

The graded version is `main` as it stands 24 hours before the final meeting.
The final project must run from a clean clone following this README alone.

The `Publish historical ChartBook` workflow deploys the reviewed appendix snapshot to GitHub Pages on pushes to `main`. It can also be dispatched manually. To stage those inputs from a complete two-period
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
