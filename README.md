# P12: Empirical Asset Pricing via Machine Learning

FINM 32800 final project: replication and update of Gu, Kelly, and Xiu (2020).

**Status: implementation in progress. Replication results are not yet available.**

### Current full-history run and Git-delivered recovery

The latest supplied full-history snapshot, dated 2026-12-09 at approximately
19:02 UTC, reported 185/494 accepted model-years for 1987-2024, including
164/390 for the original paper period. Neural coverage was 142/190, with 36
CUDA-memory failures and 12 portable-export check failures. These are saved
snapshot counts, not a current live scheduler query. The historical first-year
records below predate the full-history acceleration.

Recovery v3 is now delivered on `implement-b-and-wrds-panel` through Git:

```bash
cd /project/finm32800/hanyangliu/p12_gu_kelly_xiu_2020
git pull --ff-only
"$HOME/.venvs/p12/bin/python" scripts/recovery_v3.py --start
"$HOME/.venvs/p12/bin/python" scripts/recovery_v3.py --status
```

The versioned payload preserves existing installed runtime files and active
workers. It validates their hashes and adds missing helpers. Recovery keeps
accepted forecasts, verifies two actual failed neural cases before expanding
to four GPU allocations, and requests up to 32 additional non-GLM CPU cases
within an 80-job total-user CPU ceiling. The recorded deadline is 2026-12-10
13:00 America/Chicago; actual scheduling and completion remain unverified here.
See [the Git delivery guide](runtime/recovery_v3/README.md) and
[the numerical recovery details](runtime/recovery_v3/files/RECOVERY_V3.md).
No standalone download or clipboard upload is needed for this route.

### Earlier panel and first-year checkpoints

The corrected original-WRDS panel completed on Midway: 4,388,651 formation stock-months,
4,369,070 observed next-month outcomes, 94 characteristics, 74 frozen industry
columns and a 920-input design, covering target returns from 1957-03 to 2024-12.
No characteristic is entirely unobserved over the full sample. The completion
report is under `_data/panel_prepared/12b85f18ad1f0061b1015238/`, from job
`64604480`. The independent formation audit passed with zero unresolved
episodes, and all retained realized returns match the parent panel. The actual
CUDA/checkpoint probe also passed. Shared input preparation completed in job
`64614830`. On 2026-12-08 the user verified ten completed formal 1987 model
receipts: OLS-3+H, PLS, PCR, ENet+H, RF and NN1-NN5. The accelerated ENet+H fit
completed in 4,469.5 seconds. GLM+H job `64748702` subsequently reached
`TIMEOUT` after 12:00:28 against a 12-hour limit. Its reported `ExitCode=0:0`
does not override that state. The last supplied accounting snapshot shows
GBRT+H job `64756346` still running at 07:42:59. The GLM log had passed the
first nine penalties and was fitting the tenth; no complete GLM forecast is
implied by those intermediate convergence records.
The separately approved OLS iteration-budget controller was confirmed queued
on the same date; it waits for that recovery run to end before allocating OLS.
After the original CPU timeouts, accelerated OLS+H job `64640174` failed after
10,000 iterations at a full-gradient stationarity of `1.42e-6`, above the
declared `1e-7` tolerance. Its CPU controller stopped before starting GLM+H,
RF or GBRT+H. The selected three-model recovery now continues independently
of OLS+H. The three remaining first-year fits, all subsequent years, full-period
replication tables and transaction-cost empirical results remain pending.

Aggregate A coverage CSV tables and PNG/SVG figures were generated successfully
from the corrected panel. The latest reported completion manifest is
`_output/panel_coverage/20261206T073815Z_de65814a/complete.json`; an earlier export
is retained. The earlier batch submission passed resource validation but returned
`I/O error writing script/environment to file`; reconciliation confirmed no
input task was accepted for that run-set. The exact scheduler response is retained
under `_output/model_scheduling/866c2507ee23d7f983a15fd0/`.
The completed WRDS panel and coverage outputs do not need to be rebuilt for
this submission error.
The minimal batch probe failed with the same I/O message, while direct
allocation `64613726` successfully ran on `midway3-0199.rcc.local`. The user
also verified `/usr/bin/tmux`. The current execution path therefore uses
bounded `srun` allocations supervised from a detached tmux session.

The parent snapshot contains 4,391,864 formations and is retained under
`_data/panel_prepared/e9e417d3018796c43e505920/`. The corrected snapshot excludes
only the 3,213 reviewed ended-issue formations from new next-month forecasts,
as explicitly approved by the user. Original files, earlier formations and
delisting-month outcomes remain intact.

The `implement-b-and-wrds-panel` branch adds the B evaluation protocol and Midway
source checks. The required workflow is to rebuild A from original WRDS data,
validate all 94 characteristics, and only then run formal B estimation. Public
author characteristic panels are not a substitute for this rebuild. No empirical
table is complete merely because its evaluation code passes unit tests.

### Midway access check

Confirmed configuration: user `hanyangliu`, Slurm account `finm32800`, project
root `/project/finm32800/hanyangliu/p12_gu_kelly_xiu_2020`. Partition `caslake`
must pass `sbatch --test-only`; listing it in `sinfo` alone does not prove access.
WRDS login was independently verified by the user on Midway. Use its saved
`~/.pgpass`, outside the repository, with permissions `600`.

```bash
"$HOME/.venvs/p12/bin/python" -m pip install -r requirements-midway.txt
"$HOME/.venvs/p12/bin/python" scripts/midway_preflight.py
```

Preflight checks actual SELECT permission, required source fields, source end
dates, and a Slurm dry run. It writes timestamped diagnostics under ignored
`_output/preflight/`. It does not download the panel or submit a real job.
Midway login nodes provide Internet access; compute nodes do not. Separate
network data staging from feature computation and estimation. Full estimation
must run on compute nodes, after the complete raw-data rebuild is validated.

On 2026-12-05 the user ran preflight on Midway Python 3.9.19: all ten source
checks passed, and `finm32800`/`caslake` passed Slurm submission verification.
Legacy CRSP monthly/daily returns and indexes end at 2024-12-31. Compustat's
maximum fiscal period date is not a substitute for a verified information date.

Legacy CRSP tables are used for the original replication. Do not silently label
their endpoint as the latest available update, or splice CIZ returns into the
replication without auditing the return/delisting and security-universe changes.

Raw downloads use `scripts/pull_wrds_raw.py`. The first transfer check downloads
one year without calculating characteristics or fitting a model:

```bash
"$HOME/.venvs/p12/bin/python" scripts/pull_wrds_raw.py --start-year 1986 --end-year 1986
```

Raw source files and JSON receipts are written under ignored `_data/wrds_raw/`.
Reads are streamed through server-side cursors in batches of 20,000 rows. The
schema comes from WRDS metadata so columns missing throughout an early batch
remain numeric when values appear in a later batch. A completed receipt records
the source, query, time range, row count, file size, and download time. Resume
requires a matching query and verified file/footer. Interrupted parts are kept
and are never treated as completed data. No raw file is automatically deleted
or overwritten. The first transfer check is not the completed A panel.

### Implementation checkpoints

Run `python -m doit` for the credential-free project checks. A separate,
scaffold-era live FRED test in `src/test_pull_fred.py` still assumes a 1913
start date, which conflicts with this project's configured sample; an
unrestricted `pytest` invocation therefore has a known unrelated failure.

The credential-free checks cover the zero-benchmark forecast R-squared, monthly
loss-based Newey-West DM statistic, signed bottom-up portfolio weights, Huber
gradients and analytic penalized solutions, PCR versus an independent SVD
regression, and PLS versus an independent library on unseen observations.
Component estimators form training-only sufficient statistics in bounded batches;
Huber fits use explicit clipping thresholds and raise on nonconvergence.

The A building blocks check historical exchange membership without restricting
share codes to 10/11, combine observed SIZ delisting returns exactly once, use
exact calendar lags rather than previous observed rows, and enforce the annual
six-month/quarterly four-month information delays. The 94-field catalog follows
Internet Appendix Table A.6. All 94 components have an integration entry and the
corrected empirical panel is built and its formation-status gate has passed.
Current Compustat data remain revised snapshots even after applying these lags.

The GLM spline design uses lazy batches and frozen training means/scales, with
whole-batch versus individual-observation checks to prevent validation/test
recentering. Its explicit knot conventions follow the authors' simulation basis
structure and the empirical knot count; they remain documented replication
choices rather than a claim of access to unpublished empirical code.

DM outputs distinguish two-sided p-values from the paper's stated one-sided
Bonferroni convention (critical value approximately 2.64 for 12 comparisons).
Paper model order and the 12-comparison family remain fixed for a B-only subset.

Formal annual B fitting and empirical Tables 1/3/5 are still pending. Historical
Table 5 construction and evaluation are implemented. Huber threshold calibration,
scaling, and unspecified grid/bandwidth choices are recorded in
`config/estimation_protocol.json` before results are examined. Passing checks is
not an empirical replication.

The full raw download includes `--full-accounting-history` so
`age` and organizational capital are not initialized from an arbitrarily
truncated annual history. It does not alter the one-year transfer check.

On 2026-12-05 the user completed the 1986 transfer check for all ten sources:
80,888 monthly observations, 1,667,667 daily observations, 8,967 annual
statements and 33,381 quarterly statements. A second run reused unchanged
completed partitions and downloaded the expanded accounting field sets.
These are raw-source counts, before applying the research universe/lag rules.

Full staging covers the replication and the legacy-data update in one download:

```bash
python -u scripts/pull_wrds_raw.py --start-year 1950 --end-year 2024 --full-accounting-history
```

Run it in the configured Midway environment on an Internet-connected node.
Feature computation and model estimation are separate Slurm tasks. The original
test period remains 1987-2016; 2017-2024 must be reported as a separate update.

After all raw transfers finish, stage the public macro/CPI snapshots and submit
the offline raw-source audit from the Midway project directory:

```bash
python scripts/pull_public_predictors.py
python scripts/submit_raw_audit.py
```

The submission helper verifies raw completeness first, checks Slurm resources,
and submits one CPU audit job with 8 GB memory and a 30-minute time limit. It
prints the job ID and log path. The audit reports aggregate counts, source-key
duplicates, fiscal-period duplicates, currencies, and basic missingness under
`_output/data_audit/`. It does not estimate a model, and never treats an audit of
raw sources as a completed characteristic panel.

The macro snapshot is linked directly from [Amit Goyal's data page](https://sites.google.com/view/agoyal145).
Use monthly `Rfree` for realized excess returns and annualized `tbl` only as a
predictor. The publicly available current workbook may differ from the original
paper's vintage. Content hashes, retrieval times, and transformations are saved.
CPI comes from [FRED's CPIAUCNS series](https://fred.stlouisfed.org/series/CPIAUCNS).
Organizational-capital deflation uses the trailing 12-month CPI average ending
in the firm's fiscal month, avoiding later calendar-year inflation information.
This convention must be disclosed when comparing to a calendar-year deflator.

The accounting module implements own-firm annual/quarterly formulas. Dated CCM
joins, industry comparisons, announcement windows, monthly momentum, daily
liquidity/volatility, and weekly-market regressions have numerical checks. The
integrated full panel and independent month-end formation-status checks have
completed. The first full-grid annual model run is the next stage.
Operating profitability follows the original FF2015 BE
denominator; it must not silently adopt the later French-library minority-interest
revision. Formula tests are hand-calculated checks, not author-panel validation.

The user expanded the implementation scope on 2026-12-05 to run all 13 models
on the same real WRDS rebuild. Nonlinear training routines are adapted from the
team's `jiarui/gkx-replication-v3` branch, reviewed commit
`e2b1978d48ac1859ccf79903b5a8a407761dc6a6`. The formal neural entry uses 10
ensemble members, 100 epochs, 10,000-observation batches, patience 5, and the
published hidden-width pyramid. RF uses 300 trees. GBRT evaluates nested tree
prefixes from four depth/rate fits and starts from zero as in Appendix B.2.
Grid discretization and software versions are explicit. Formal historical model
results remain pending. Tests and a local neural save/replay check use fixtures.

Optional CPU neural dependency, installed only in the configured environment:

```bash
python -m pip install -r requirements-neural-cpu.txt
```

Model outputs imported from a teammate must identify the same prepared panel's
signature and real-data origin. The adapter preserves the producer's return-month
dating and retains missing labels until evaluation; it rejects synthetic output
and shifted or different stock-month samples.

On 2026-12-05 the complete 1950-2024 raw download passed its inventory audit.
The accounting-source audit found fiscal placeholders and overlapping quarterly
calendars; it did not yet pass the accounting-formula gate. The user approved
the following derived-only treatment: combine whole-row exact copies, select
one quarterly version only if a previously public annual calendar uniquely
identifies it, and mask unresolved or invalid-period filings while retaining
the corresponding stocks. Raw files are retained. A masked newer filing blocks
fallback to an older good filing; fiscal-calendar breaks restart financial
histories. Late releases cannot enter lags before becoming available. Currency
changes also restart accumulated organizational capital.

Run the approved preparation plus the effective-US-universe audit on Midway:

```bash
python scripts/submit_accounting.py --wait
```

This submits one CPU, 24 GB and one hour on `finm32800/caslake`. It writes a
new private snapshot under `_data/accounting_prepared/` with normalized filings,
case decisions, file hashes and a completion report. It counts currencies only
after dated CCM/financial availability matching to eligible CRSP stock-months,
and counts SIC codes only in actual eligible monthly observations. All share
codes are retained. No currency is converted and no industry is removed to
force 74 dummy columns. The approved currency and industry policies and the
completed 94-characteristic panel are described below; formal results remain
pending.

The offline market stage supports immutable, verified yearly resumption:

```bash
python scripts/submit_features.py market --wait
```

It requests one CPU and 24 GB for up to 12 hours. Daily data are summarized one
year at a time; monthly momentum and weekly regressions retain their necessary
warm-up history. Prefix sufficient statistics are checked against direct least
squares, with a direct fallback for ill-conditioned regressions. Saturday-ended
weekly CRSP stock averages follow the linked characteristic reference. An
unfinished or changed output is never silently accepted as complete.

`scripts/build_panel.py` integrates market features, dated statements, peer
comparisons and observed announcement windows. It requires exact completed
snapshots and an explicit currency policy; no choice is applied automatically.
The user confirmed `usd_statements_only` on 2026-12-05. Its tests retain foreign-reporting
stocks while masking their accounting signals. CRSP event signals are independent
of reporting currency. Next-month returns include observed delisting-only labels;
next-month exchange, price or characteristic availability never filters known
formation holdings. All formation stocks enter ranking before label availability
is considered. Monthly pre-imputation coverage and unranked audit shards are
saved separately from float32 model inputs. A missing monthly interval or an
entirely unobserved characteristic prevents a model-ready completion report.

The completed accounting job `64568466` retained 585,881 dated annual filings,
masking 469 invalid-period filings; 1,292 overlapping quarterly dates were
resolved from previously public annual calendars. The quarterly derived file
contains 2,049,866 dated filings, including 466 masked filings. The effective
US universe audit finds CAD annual reports in 63,191 stock-months (about 1.44%)
and CAD quarterly reports in 40,635 stock-months (about 0.92%). These figures
include 1957-2024 formation observations and are not supervised-sample counts.

Approved choices are recorded in `config/approved_data_choices.json`. The industry
vocabulary uses nonzero historical SIC2 observed in the first training period,
dated by **target return month**, 1957-03 through 1974-12. Exactly 74 columns are
required, giving 94 + 8*94 + 74 = 920 inputs. Unknown and later unseen industries
receive zero industry vectors; their stocks remain in the panel. This convention
has not been verified against the authors' exact industry crosswalk. A count
other than 74 stops the build for review rather than removing observations.

To continue from identified completed/queued jobs, without choosing new inputs:

```bash
python scripts/submit_current_panel.py --accounting-job 64568466 --market-job 64591768
```

The helper locates the specified accounting job and the approved public content
hashes. If the specified market job has not completed, Slurm starts the panel
job only after that market job succeeds. Completed immutable market outputs are
reused even if SSH disconnects. The helper never resubmits the market job.

After submission, `scripts/wait_data_jobs.py --market-job 64591768 --panel-job 64592402`
only reads the existing tasks and saved results. It can be repeated after a
disconnect and never submits another task. A separate
`scripts/check_neural_resources.py` checks whether PyTorch is installed and
whether a GPU resource request passes Slurm's **test-only** verification; it
does not install packages or submit training.

`training_inputs.py` prepares one private dense float32 design for the entire
labeled history, shared by all 13 models and all annual splits. Chronological
train/validation windows are contiguous read-only slices, avoiding a separate
large input file per model/year. This excludes missing labels only from the
supervised cache; test forecasts still cover all formation stocks. No fitted
scaler, spline, component or coefficient is shared across future data. Formal
annual fitting and Tables 1/3/5 remain pending.

The user verified GPU request eligibility on 2026-12-05; the existing data
environment does not contain PyTorch. `scripts/setup_neural_gpu.py` creates an
independent environment under ignored `_data/environments/`, preserving the
existing WRDS/data environment and earlier attempts. It pins the verified
Midway numeric versions and uses the [official PyTorch 2.5.1 CUDA 11.8 wheel
source](https://pytorch.org/get-started/previous-versions/#v251). Installation
requires Internet on the login node. The helper submits one 10-minute GPU
fixture check and records its job; repeating the helper reuses the environment
and reports that job instead of submitting another. Actual CUDA execution and
portable-checkpoint replay must succeed before formal GPU neural estimation.

The first GPU-environment attempt encountered pip 23.0.1 metadata-name errors
for `typing-extensions` and `Jinja2` on the CUDA package index. The revised
bootstrap creates a **new pipless environment**, installs Python-3.9-compatible
[pip 25.3](https://pypi.org/project/pip/25.3/) into its empty package directory,
then resolves the pinned dependencies. The original environment and failed
attempt remain in place. A local fresh-environment check successfully installed
both previously rejected dependencies from that same CUDA index using pip 25.3.
The user then completed the Midway installation with Python 3.9.19,
PyTorch 2.5.1+cu118 and the pinned numeric stack in
`_data/environments/gpu_2c6f378fdeb34ce7/`. Actual GPU fixture job `64600920`
was submitted; installation success alone does not establish CUDA execution.

`config/estimation_protocol.json` records tuning, scaling, Huber calibration,
component grids and DM bandwidth choices before formal results. Choices not
fully specified by the paper are explicitly identified. `annual_models.py`
fits coefficients on training observations alone and uses validation MSE to
select; validation is never pooled back into estimation. All formal neural
calls retain ten ensemble members. The annual kernels have numerical checks;
historical annual model jobs and Tables 1/3/5 remain pending.

Here, "full grid" means every point in the preregistered repository grid.
It does not establish equality with every point of the authors' empirical
search. Table A.5 gives ranges and some fixed settings; exact discretization,
Huber calibration inputs, extra input scaling and spline-knot conventions still
require reconciliation with the authors' implementation. Independent numeric
checks and a structurally valid panel do not establish stock-by-stock equality
with the authors' frozen characteristic panel.

With the corrected panel and independent neural environment ready,
`scripts/submit_model_pilot.py --panel-job 64604480`
schedules the full 1987 test year for all 13 models. The CPU array uses two
concurrent eight-CPU jobs; the GPU array uses one four-CPU/one-GPU job at a time.
Shared input creation must succeed first; GPU fits additionally wait for the
actual CUDA/checkpoint probe. The grids and ten-member ensembles are unchanged
for this first-year resource check. This year alone is not a completed table.
`--full-history` is available only after all 13 first-year fits complete.

Submission receipts prevent duplicate task arrays. Each annual output records
the exact panel/input/protocol/code identities, software versions, train and
validation dates, selected parameters, forecasts and checkpoint hashes. A
failed run never receives a completed manifest. Unfinished files are retained;
no earlier data or model output is removed or overwritten automatically.

Scheduler responses are saved in exclusive per-attempt JSON records, including
stdout, stderr and return codes. A process lock prevents concurrent duplicate
submissions without removing its lock file. If a submission was interrupted,
use the explicit recovery option:

```bash
python scripts/submit_model_pilot.py --panel-job 64604480 --recover-submission
```

Recovery first checks the live controller, accounting history and existing
receipts for the exact run-set. It reconciles an accepted job when identifiable;
it permits a retry only after checking that no corresponding job was accepted.
Unknown historical jobs or failed queries stop recovery. Original markers,
responses and logs remain intact. The accounting query uses fields available
on the user's Midway; its `sacct` does not support `StdOut`. No job is cancelled.

The actual QoS query reported `caslake` maximum submitted jobs of 1,000 and
`gpu` maximum submitted jobs of 12. Full-history GPU expansion needs bounded
submission scheduling after first-year resource validation; a large historical
GPU array must not be submitted as though only running tasks counted.

### Current direct-allocation workflow

Use the configured CPU Python on the Midway login node:

```bash
"$HOME/.venvs/p12/bin/python" scripts/start_direct_pilot.py --panel-job 64604480
```

The launcher verifies the corrected panel, actual CUDA probe and frozen code,
checks that previous batch attempts did not accept an input job, and starts
a named detached tmux session. The login process only orchestrates work;
shared-input preparation and every model fit run in Slurm compute allocations.
The session continues after SSH disconnects. No old task or file is cancelled
or removed.

Shared inputs run first on one CPU with 24 GB and a two-hour limit. Model
allocations retain the existing limits: CPU cases use 8 CPUs/64 GB/12 hours,
and neural cases use 4 CPUs/32 GB/one GPU/12 hours. At most two CPU cases and
one neural case are submitted at once. First-year training retains the full
paper-range grids, ten neural members and the complete real-data sample.

```bash
"$HOME/.venvs/p12/bin/python" scripts/show_direct_progress.py --panel-job 64604480
```

The progress snapshot reports the background session, allocated job IDs,
matching case completions and bounded log tails. If a case fails, its lane
stops starting additional cases while independent work already in progress can
finish. Review the saved error and use `start_direct_pilot.py --resume` with the
same panel/scope after resolving it. Worker attempts and logs remain intact;
valid completed stages and immutable annual forecasts are reused. A shared
case lock prevents simultaneous duplicate fits across the two launch methods.

Full-history expansion remains gated until the first-year CPU recovery and
resource review finish. The historical dispatcher must recognize the declared
accelerated-solver lineage before expansion. The older batch helper's
`--full-history` option routes to the bounded launcher rather than queuing 190
GPU array tasks. Final Tables 1/3/5 still require all models and years to pass
the separate artifact and evaluation checks.

### First-year CPU recovery

The first-year ENet+H and OLS+H allocations timed out after 12 hours; a stopped
CPU lane does not stop the independently running neural lane. Recover the CPU
lane with the already completed shared-input job:

```bash
"$HOME/.venvs/p12/bin/python" scripts/recover_cpu_models.py --panel-job 64604480 --inputs-job 64614830
```

That first recovery has now stopped because OLS+H reached its iteration cap
without convergence; ENet+H succeeded. To continue only the three unattempted
models under their existing configurations, use:

```bash
"$HOME/.venvs/p12/bin/python" scripts/recover_cpu_models.py --panel-job 64604480 --inputs-job 64614830 --models GLM+H RF GBRT+H
```

The private subset run-set preserves each selected model's original experiment
and correctly remaps its case index. All nine completed forecasts are retained.
`huber_irls.py` is a separately tested candidate alternative for unpenalized
Huber optimization. It is **not connected to formal training**. Switching the
formal OLS optimizer requires an explicit implementation record and review;
neither the tolerance nor the iteration cap has been relaxed.

This creates a separate detached tmux controller on the current login host.
It first requires a recorded CPU failure and no active original CPU allocation,
verifies and reuses completed CPU forecasts, then starts only unfinished CPU
cases with at most two allocations. CPU limits remain 8 CPUs/64 GB/12 hours.
RF and GBRT use the original runner. ENet+H, OLS+H and GLM+H use the versioned
`training_gram_exact_huber_v1` numerical implementation. Neural jobs, original
source files, model receipts, failed attempts and raw data are retained.

### Approved OLS iteration-budget retry

The user approved this numerical retry and confirmed `OLS_BUDGET_QUEUED` on
2026-12-08. Its detached waiting controller is running on `midway3-login1`;
the supplied snapshot does **not** show an OLS compute allocation yet.
The approved first-year-only
cap is 50,000 rather than 10,000; the existing cached APG code,
Huber objective, data, calibration, scaling and `1e-7` convergence tolerance
remain unchanged. IRLS is not used. A larger cap does not guarantee convergence
or the paper's empirical conclusions.

The recorded launch command is below. It has already been executed; do not
repeat it for the current queue:

```bash
"$HOME/.venvs/p12/bin/python" scripts/start_ols_apg_budget.py --panel-job 64604480 --inputs-job 64614830 --max-iterations 50000
```

The waiting session is `p12ols_1258976397d4a145`; its plan is
`_output/cpu_recovery/1258976397d4a1454d68133c/plan.json` and its controller log
is `controller_0b48f6014bf1431b9160e168527cbebf.log` in that directory.
The launch receipt is dated `2026-12-08T08:46:18.208360+00:00`. It depends on
`_output/cpu_recovery/0ffe190e2cf6fad684f8b2ae/plan.json`. The same user snapshot
still reports nine completed model receipts, GLM+H job `64748702` running for
43:33 and RF job `64748701` running for 1:04:37. The displayed 10,000-iteration
OLS error belongs to the earlier attempt, not this waiting controller.

The detached controller waits for the currently selected GLM/RF/GBRT CPU
controller to finish before allocating one OLS case, with the same
8 CPUs/64 GB/12-hour limit. It retains all nine existing forecasts and the
original configuration file. The iteration-only amendment is recorded in a
separate immutable protocol and policy under `_output/numerical_policies/`.
Its provenance explicitly records that this numerical amendment follows a
pilot convergence failure; it was not selected using validation or test
performance. The progress reader and evaluator accept it only for 1987 OLS+H,
with the unchanged full-row convergence certificate, and record the actual
protocol hash. Competing completed OLS fits require review.

This retry starts the optimizer again; it does not resume coefficients from
iteration 10,000. Failed logs and previous results remain intact. A completed
first-year retry still does not satisfy the full-period table requirements.

### Approved GLM timeout recovery with checkpoints

The user approved the 24-hour/checkpoint recovery on 2026-12-08 and confirmed
`GLM_RETRY_CONTROLLER_STARTED` at `2026-12-08T20:28:18.172312+00:00`.
The 24-hour Slurm dry run passed before the controller was created. The
immediate user snapshot showed ten completed model receipts and only GBRT+H
job `64756346` active at 08:06:40; a GLM compute allocation was not yet
confirmed in that snapshot. A created background controller is not evidence
that model fitting has started. A follow-up user snapshot confirmed the new
GLM allocation `64790217` running on `midway3-0143` at 00:03:17, alongside
GBRT+H `64756346` at 08:10:04. The completed-model count remained ten.
The new
version retains the original APG steps, Huber loss, spline/scaling conventions,
ten penalties, 10,000-iteration cap per penalty and `1e-7` full-row certificate.
Its statistical protocol file remains unchanged. IRLS is not used. The runtime
budget is at most 24 rather than 12 hours for one 8-CPU/64-GB GLM allocation,
subject to a successful Slurm dry run. The implementation passed 142 project
checks locally and the Python 3.9/3.12 CI checks before approval.

The previous failed GLM attempt did not save intermediate coefficients. They
cannot be recovered from validation scores in its log. The first retry must
therefore recompute those fits. This version commits immutable checkpoints for
training Gram moments, completed penalties and every 250 nonconverged APG
iterations. A resumed attempt restores the coefficients, momentum, backtracking
step size and residual-screening state from the latest committed snapshot;
an incomplete file without a valid receipt is never used. Iteration counts
continue toward the same 10,000 total, and the original full-row certificate
is checked before accepting either a newly converged or reused candidate.

The recorded launch command is below. It has already been executed for this
attempt and should not be repeated just to check progress:

```bash
"$HOME/.venvs/p12/bin/python" scripts/start_glm_checkpoint_retry.py --panel-job 64604480 --inputs-job 64614830 --failed-job 64748702 --hours 24
```

The controller session is `p12glm_a9def6b594510017` on `midway3-login4`.
Its plan is `_output/cpu_recovery/a9def6b5945100177c05a372/plan.json`, and its
log is `controller_c53aa1d1a66d4a97b8e593bc38029e7c.log` in that directory.
The first confirmed worker log is
`stages/cpu_0000/attempt_ae7656ad19a541bda54f4298471c8be1/worker.log` beneath
the same plan directory. The running allocation confirms compute startup;
checkpoint receipts and model completion must still be checked separately.
Use the existing read-only progress command and that log to verify allocation
and checkpoint progress; the OLS waiting session remains separately recorded.

The controller requires both the exact original attempt and Slurm's `TIMEOUT`
record, checks for an existing completed GLM forecast, verifies the larger
runtime with `sbatch --test-only`, and uses `srun` for actual computation. It
waits for the old GLM allocation to leave the queue and for a free slot among
the two existing CPU slots. It can share those slots with the running GBRT and
subsequent OLS without editing their code, plans or dependencies. A shared
model-case lock prevents simultaneous GLM fits. The OLS iteration-budget
controller remains as already approved and queued.

All checkpoint arrays stay in ignored `_data/glm_checkpoints/`; old checkpoints
and failed attempts are retained. The model identity explicitly records
`training_gram_exact_huber_checkpoint_v1` and its additional source hashes.
Progress/evaluation accept it alongside the frozen implementations only with
the complete parameter grid and convergence certificates, and reject competing
completed fits rather than choosing one based on test performance. Small
fixtures verify identical coefficients/iterations and complete-grid predictions
after interruption and resume. This is not yet a real-data runtime validation;
24 hours does not guarantee convergence. Further retries require reviewing the
saved attempt and explicitly passing `--resume`.

For Huber loss, `H(r) = r^2 - max(abs(r)-delta, 0)^2`. Training-only Gram moments
evaluate the quadratic term; conservative Cauchy-Schwarz bounds identify all
rows that might require the Huber tail correction. This is exact screening of
computation, not removal of observations. The full objective, coefficient
penalties, scaling, knots, all ten tuning parameters, validation criterion and
`1e-7` stationarity tolerance remain unchanged. Every candidate must additionally
pass the original full-row loss/gradient certificate before being accepted.
The new runner records its own additional source hashes. Legacy models retain
their original identities; the evaluator rejects competing duplicate fits.

Independent checks cover finite/full-row gradients, clipping boundaries,
outliers, rank deficiency, group penalties and an independent SciPy optimizer.
All three models retain the complete candidate grid and agree with the frozen
runner on synthetic train/validation data. A local 7,000-by-64 synthetic timing
comparison took 0.496 seconds for the original solver and 0.034 seconds including
moment construction for the cached solver. Both took 143 iterations, had equal
objectives and differed in predictions by at most `6.1e-16`. This small fixture
does not establish runtime on the full empirical Midway panel.

Continue using `show_direct_progress.py --panel-job 64604480`. It combines the
original and CPU-recovery model receipts and reports live Slurm allocations.
For routine checks, add `--compact` to show completion counts, the newest CPU
controller, active model names/job IDs, and the latest failure of any unfinished
model without replaying historical tracebacks:

```bash
"$HOME/.venvs/p12/bin/python" scripts/show_direct_progress.py --panel-job 64604480 --compact
```

The original detailed output and all old logs remain available. A created tmux
session alone does not establish that a Slurm allocation has started.
Tmux sessions are local to a login host: a session launched on login1 need not
be visible after SSH assigns login6. Missing local visibility is reported as
unknown controller liveness, rather than a stopped remote session. See the
[tmux client/server overview](https://github.com/tmux/tmux/wiki/Getting-Started).
An earlier queue query confirmed NN4 (`64637110`) running on `midway3-0283`,
independently of the new login host's tmux socket. That job and all five neural
fits subsequently completed; the current status is recorded at the top.

For one read-only progress snapshot, pass the shared-input job ID printed by
the submission helper:

```bash
python scripts/show_model_progress.py --inputs-job <inputs_job_id>
```

It summarizes the existing queues, input/GPU checks, matching completed model
receipts and a bounded log tail for unfinished work. It never submits or
cancels a job. Progress counts are not final artifact validation; the evaluator
separately verifies all model and forecast hashes before producing tables.

The first complete 1987 run-set was submitted with input job `64602120`, CPU
array `64602122` and neural array `64602124`; neural work additionally depends
on actual GPU probe `64600920`. These are submission receipts, not evidence of
successful data checks or completed fits. Its private run-set directory is
`_output/model_scheduling/d3b4230f2727b06600823089/`.

The GPU probe subsequently completed successfully. Shared-input job `64602120`
failed at the formation-status audit, so both model arrays remain blocked by
their failed dependency. Do not treat this as a model-convergence failure.
For a read-only aggregate review of the saved cases:

```bash
python scripts/show_formation_review.py --inputs-job 64602120
```

This distinguishes dates before/on the final market trading day, checks the
complete name history and reports any industry-vocabulary change under a
hypothetical exclusion. Observed following returns are counted for diagnostics
only, never used to choose eligibility. No sample filter is applied and no
job is submitted or cancelled.

The user completed that review: all 3,213 episodes have the delisting/stopped
date and last name date on the month's final trading day, with no later name
record beginning in the same month. All following returns are missing. The
initial training vocabulary remains 74 industries after a hypothetical
exclusion. Counts by target period are 270 initial-training, 488 initial
validation, 2,102 original-test and 353 update formations.

**Formation correction approved by the user on 2026-12-05:** exclude only
these reviewed ended-issue episodes from the new next-month forecast universe,
before industry comparisons, ranking and imputation. Preserve every raw file,
the parent panel, prior formations and delisting-month realized returns. For
example, an issue ending in January retains its December-formation forecast
and realized January return; it receives no new January-formation forecast for
February. Future return availability is not an eligibility criterion.

The approved repair entry point is `scripts/submit_formation_repair.py`. It
locks source/implementation hashes, reuses the
original market and own-statement caches and writes a new panel snapshot.
Industry momentum, financial peer comparisons and monthly ranks/imputation are
recomputed. Repair job `64604480` completed with 4,388,651 formations and
4,369,070 observed outcomes. It verified unchanged retained outcomes and the
same 74 industry codes. The independent exact-formation-key audit passed with
zero unresolved episodes. Its completion report is
`_data/panel_prepared/12b85f18ad1f0061b1015238/panel_complete_51e68f89fde34fc896d82b68568923ba.json`.
Existing blocked model jobs and their logs remain in place.

From the configured Midway project directory, submit the approved repair once:

```bash
"$HOME/.venvs/p12/bin/python" scripts/submit_formation_repair.py --inputs-job 64602120
```

The printed `repair_panel_job_id` identifies the new panel build. Inspect it
without resubmitting:

```bash
"$HOME/.venvs/p12/bin/python" scripts/submit_formation_repair.py --inputs-job 64602120 --status
```

Only after a completed report confirms readiness, submit the 13-model first
year against that new panel job ID, using the `NEXT_AFTER_COMPLETION` command
printed by the status helper. The original failed input job cannot authorize
training on its parent panel.

Generate the A coverage deliverables from the corrected completed panel:

```bash
python scripts/report_panel_coverage.py --panel-job 64604480
```

This checks the final formation audit and reconciles coverage totals to the
completed panel before exporting aggregate monthly/yearly and per-characteristic
CSV tables plus PNG/SVG annual figures under ignored `_output/panel_coverage/`.
Counts describe availability before imputation, including eligible stocks with
missing following returns. Yearly rates pool stock-month counts; frequency
averages also divide by the number of characteristics. They are not the share
of stocks with every characteristic present. Dates identify target return
years. A completion manifest records file hashes; stock identifiers and actual
return values are not included in these exports.

For the portfolio/transaction-cost handoff, join each model forecast to this
exact panel by `permno` and `target_month`, retaining `asof_month`. `y_pred` and
`y_true` are next-month excess simple returns in decimal units; the panel's
`realized_return` is the corresponding total simple return and
`realized_risk_free` is the monthly risk-free return. Use the total return to
update holdings for return drift, and use `market_equity_lag` for the formation
capitalization. Preserve missing outcomes through the join; never silently fill
them with zero or add a second delisting-return adjustment.

Shared-input preparation first performs a read-only month-end listing check
against the CRSP daily trading calendar and the preserved monthly name/delisting
records. Active status codes 100/150 are identified from the [CRSP data
guide](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/).
Ambiguous formation-month exits are reported for review before fitting.

The streaming B evaluator accumulates squared-error sums, preserving the pooled
zero-benchmark R-squared rather than averaging monthly R-squared values. Top and
bottom capitalization cohorts use the complete formation universe before future
labels are checked. Missing capitalization affects size cohorts only. Table 3
uses the same common-stock monthly loss series for all methods. Table 5 uses
dated S&P membership and 24 independent NYSE size/characteristic sorts, June
classifications held July-June, monthly momentum sorts and signed FF-style
factor weights. Missing held returns invalidate a portfolio month without
changing its preknown weights. Published Table 5 has 12 model columns; the
export also retains a separate all-13 version with the full OLS baseline.

After all annual cases finish, run `scripts/evaluate_b.py --panel-job 64604480`.
It generates separate 1987-2016 replication and 2017-2024 update CSV tables,
monthly loss/portfolio summaries and Newey-West bandwidth sensitivities. It
refuses to generate a full-period table if any required year/model is missing,
or if source/checkpoint identities or constituent samples differ.

Method references: [GKX paper](https://doi.org/10.1093/rfs/hhaa009),
[Internet Appendix](https://dachxiu.chicagobooth.edu/download/ML_supp.pdf), and
[authors' numerical-method code](https://github.com/xiubooth/ML_Codes).

## Team

| Member | GitHub |
| --- | --- |
| Ivonne Li | [ivonnejq](https://github.com/ivonnejq) |
| Sally Cheng | [ChengSanli](https://github.com/ChengSanli) |
| Henry Liu | [HanyangLiu17](https://github.com/HanyangLiu17) |
| Jiarui Feng | [JiaruiFeng2004](https://github.com/JiaruiFeng2004) |

## Research question

Can machine learning improve out-of-sample stock return prediction by capturing
nonlinear interactions among firm characteristics and macroeconomic conditions?

## Replication and update

- [ ] Build 94 stock characteristics, eight macro predictors, industry dummies,
  and the macro-characteristic interactions with point-in-time discipline.
- [ ] Table 1: monthly out-of-sample stock-level predictive performance.
- [ ] Table 3: Diebold-Mariano forecast comparisons.
- [ ] Table 5: portfolio-level out-of-sample R-squared.
- [ ] Figures 4 and 5 and Table 4: characteristic and macro variable importance.
- [ ] Tables 7 and 8 and Figure 9: machine-learning portfolio performance.
- [ ] Update the evaluation through the latest month jointly supported by the
  required data sources; commit that end date after checking coverage.
- [ ] Publish the report, cleaned-data tour notebook, and ChartBook site.

The initial replication dates are March 1957 through December 2016, with
out-of-sample evaluation beginning in 1987. Do not randomly shuffle time periods.

## Extension: Transaction costs and the economic value of machine learning

**Status: team-selected proposal; instructor agreement and implementation pending.**

### Research question

Do more complex machine-learning strategies require more trading, how is
turnover associated with gross returns, and how much of the reported investment
performance survives a simplified transaction-cost adjustment? The goal is to
assess the practical economic value of machine-learning asset pricing.

### Step 1: Model complexity, turnover, and gross performance

Start from the replicated prediction-sorted portfolios in Tables 7 and 8.
Compare model families and, where meaningful, within-family complexity such as
neural-network depth. Document the complexity measures rather than assuming
that all models have a single, unambiguous complexity ranking.

Using common evaluation periods, stock universes, and weighting conventions:

- Compare average monthly turnover, gross returns, and annualized Sharpe ratios.
- Use comparison tables and scatter plots to examine whether more complex
  strategies have higher turnover and whether turnover is associated with
  gross performance.
- Treat these relationships as descriptive evidence; do not assume that
  complexity causes higher turnover or that higher turnover causes higher returns.

### Step 2: Add simplified transaction costs to the original backtests

Keep the baseline forecasts and portfolio-construction rules fixed. Deduct
proportional costs from each strategy's monthly return:

```text
net_return[model, t] = gross_return[model, t] - cost_rate * traded_fraction[model, t]
```

Here, `cost_rate` is the assumed cost per dollar traded, and
`traded_fraction` is total purchases plus sales divided by a consistently
defined portfolio capital base. Calculate trades relative to holdings after
return-induced weight drift, account for both long and short positions, and
document the capital/exposure normalization. Reconcile with the paper's
turnover definition and explicitly document any one-way/two-way conversion.

Evaluate a pre-specified cost grid, provisionally 0, 5, 10, 25, and 50 basis
points per dollar traded (1 basis point = 0.0001). Final scenarios will be
agreed at consultation. Report results separately for the original and updated
samples and for the weighting schemes included in the replication.

Compare gross and net average returns, annualized Sharpe ratios, maximum
drawdowns, cumulative performance, and model rankings. Estimate break-even
trading costs where meaningful. This is a transparent cost-sensitivity exercise;
the simplified model does not separately estimate stock-specific spreads,
market impact, or short-borrowing costs.

### Deliverables, users, and validation

Provide a configurable cost-analysis module and ChartBook comparison pages
with (i) complexity/turnover/performance exhibits, (ii) gross-versus-net
performance tables and curves, and (iii) cost-sensitivity and break-even
results. Researchers with the required data access should be able to rerun
these comparisons under alternative cost assumptions.

Validate that zero cost recovers baseline returns, charged costs are
nonnegative, basis-point conversions and turnover units agree, and increasing
the cost rate cannot increase a month's net return for fixed trades. Fix the
scenarios and validation tolerances before inspecting results.

Success means a reproducible assessment of how trading costs change the
strategies' profitability and relative performance, regardless of whether the
machine-learning advantage survives. Record the instructor-agreed scope,
acceptance criteria, computing reductions, and consultation date here afterward.
The sample update and this extension remain separate deliverables.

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
Git. No data access credentials are required to run the initial scaffold checks.

## Setup and run

Use Python 3.12. From a clean clone:

```bash
git clone https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020.git
cd p12_gu_kelly_xiu_2020
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

For the initial scaffold checks:

```bash
python -m pip install -r requirements-ci.txt
python -m doit
```

For the full template environment, install `requirements.txt` instead. LaTeX
reports will also require a LaTeX distribution. Copy `.env.example` to a local
`.env` and enter your own WRDS username when developing the data pulls.
Keep analysis dates in `src/settings.py`, not in `.env`.

Available tasks:

```bash
python -m doit list
python -m doit config
python -m doit tests
python -m doit site  # requires ChartBook from requirements.txt
```

The default pipeline creates local directories and runs the credential-free
helper, data-construction, model and evaluation checks. Research downloads and
Slurm estimation use the explicit commands above; they are not triggered by
the default check command. The `site` task builds the current project
documentation to `docs/`; GitHub Pages publication is a later milestone.

## Repository structure

- `src/gkx/`: original-source extraction, characteristics, annual models and
  forecast evaluation; `src/` also contains settings and template helpers.
- `scripts/` and `hpc/`: explicit data staging and Midway submission commands.
- `config/`: approved data choices and the estimation protocol.
- `dodo.py`: credential-free checks, access preflight and documentation build.
- `reports/`: LaTeX templates; replace example content with the project report.
- `docs_src/` and `chartbook.toml`: ChartBook documentation and artifact registry.
- `_data/` and `_output/`: ignored local data and generated outputs.
- `.github/`: scaffold checks and pull request checklist.

The scaffold retains optional template examples. They are not project results
and are not part of the default pipeline. `requirements.txt` is the authoritative
installation file for this project's pip workflow.

## Collaboration and submission

Use feature branches and pull requests. Each PR must be reviewed by another
group member before merging. Each member should author a merged PR and review
a teammate's PR. Everyone should understand the full pipeline.

The graded version is `main` as it stands 24 hours before the final meeting.
The final project must run from a clean clone following this README alone.

## Template provenance

Generated with `cruft create` from
[cookiecutter_chartbook](https://github.com/backofficedev/cookiecutter_chartbook).
The template commit and rendering context are recorded in `.cruft.json`.
Post-generation cleanup hooks were disabled to preserve optional template files.

## Reference and course requirements

Gu, Shihao, Bryan Kelly, and Dacheng Xiu. 2020. "Empirical Asset Pricing via
Machine Learning." *The Review of Financial Studies* 33(5): 2223-2273.
[DOI](https://doi.org/10.1093/rfs/hhaa009).

- [Project description](https://finm-32800.github.io/FinalProject/potential_final_projects.html)
- [Final project rubric](https://finm-32800.github.io/FinalProject/final_project_rubric.html)
