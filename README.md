# P12: Empirical Asset Pricing via Machine Learning

FINM 32800 final project: replication and update of Gu, Kelly, and Xiu (2020).

**Status: the synthetic pipeline trains all 13 models and builds the paper exhibits, validation, transaction-cost analysis, executed notebook and site. Historical estimates and consultation decisions are pending.**

## Read the repository

Open `ARCHITECTURE.md` in the project root for the illustrated Chinese source guide. It follows one forecast from raw data to the paper exhibits, without installing Python.

## Run on Midway3

The English console shows Slurm jobs and resource limits, compares saved validation scores, and schedules experiments by forecast year, model and parameter set. Start it on the computer where you want the browser to open. You need Git, Python 3.12 and a checkout of `jiarui/gkx-replication-v3`.

### Windows PowerShell

Set the path to your checkout and enter your own UChicago CNetID.

```powershell
$repo = 'D:\finm32800\p12-gkx-implementation'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$cnetid = Read-Host 'Your UChicago CNetID'
& $python --version
```

**From a Git checkout**, install the SSH dependency once and start the console. Using the full interpreter path also works when typing `py` opens VS Code or the Windows app picker.

```powershell
& $python -m pip install 'paramiko==3.5.0'
& $python (Join-Path $repo 'scripts\midway_console\app.py') --user $cnetid
```

**If you already use the ZIP kit**, set `$repo`, `$python` and `$cnetid` as above and run the launcher below. For a fresh extraction, unpack `GKX_Midway_Console.zip` into `$env:LOCALAPPDATA\GKX-Midway-Console` first. The launcher sets up its SSH dependency on first use and reuses it on later starts.

```powershell
$kit = Join-Path $env:LOCALAPPDATA 'GKX-Midway-Console'
& $python (Join-Path $kit 'start_console.py') --repo $repo --user $cnetid
```

### macOS Terminal

Open Terminal. For a first checkout, run these two commands. If you already have the branch, open Terminal in its repository root.

```sh
git clone --branch jiarui/gkx-replication-v3 https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020.git
cd p12_gu_kelly_xiu_2020
```

Prepare the local SSH client once. If the checkout already has a Python 3.12 `.venv`, skip the first line. If `python3.12` is missing and you use Homebrew, install it with `brew install python@3.12`. [Homebrew Python 3.12](https://formulae.brew.sh/formula/python@3.12)

```sh
python3.12 -m venv .venv
./.venv/bin/python -m pip install 'paramiko==3.5.0'
```

Launch from the repository root each time. Replace `YOUR_CNETID` with your UChicago username, even if your Mac has a different login name.

```sh
./.venv/bin/python scripts/midway_console/app.py --user YOUR_CNETID
```

If you received the ZIP kit and extracted it into `~/Downloads/GKX_Midway_Console/`, you can use its launcher from the root of your Git checkout.

```sh
python3.12 "$HOME/Downloads/GKX_Midway_Console/start_console.py" --repo "$PWD" --user YOUR_CNETID
```

### Sign in and open the dashboard

At the Midway `Password:` prompt, enter your UChicago CNetID password (typing is invisible), then follow the UChicago Duo prompt. After login and deployment, the console prints a private `http://127.0.0.1` link and opens your browser. Keep the launching terminal open while using the dashboard. Existing snapshots can be inspected immediately. For a fresh data download, add `--wrds-user YOUR_WRDS_ID` to your launch command. On macOS, copy the `ssh -tt …` command shown in **Data & access** into a second Terminal window to reach the WRDS password and Duo prompt.

**If you see `AuthenticationException: Authentication failed` before the browser opens**, test the same account in your terminal. In PowerShell run `ssh.exe "$cnetid@midway3.rcc.uchicago.edu"`. On macOS run `ssh YOUR_CNETID@midway3.rcc.uchicago.edu` with your CNetID.

If you reach a Midway shell prompt, type `exit` and run your console launch command again. The console makes its own SSH connection. If only the console fails, note whether each client showed a Duo prompt and record the final error line. If OpenSSH also rejects the password before Duo, verify your CNetID sign-in with UChicago. The launcher's `deploying Git` message appears before authentication succeeds. A failure at this step leaves your running Slurm jobs in place. [RCC SSH guide](https://docs.rcc.uchicago.edu/connection/ssh/main/)

For remote paths, scheduling, checkpoint recovery and reconnecting to jobs started under an earlier Git revision, see the [Midway console guide](scripts/midway_console/README.md).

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

The checklist records outstanding historical replication and submission work. The initial replication dates are March 1957 through December 2016, with
out-of-sample evaluation beginning in 1987. Do not randomly shuffle time periods.

## Extension: Transaction costs and the economic value of machine learning

**Status: team-selected proposal implemented on the synthetic panel. The proposed scope and cost scenarios await instructor confirmation.**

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
| Kenneth French and FRED | RF, FF5, momentum, CPI and recession dates | Public |
| Dacheng Xiu's supporting materials | Characteristic definitions and reference checks | Public, subject to availability |

Validation will check stock-month uniqueness, link validity, availability-date
lags, time splits, filter counts, and missingness/coverage over time. Reconcile
selected characteristics with independent references where available. Set
tolerances before inspecting replication results. Produce a coverage table
and an annual coverage figure with explanatory captions.

Raw licensed data, passwords, tokens, and local `.env` files must stay outside
Git. The synthetic end-to-end build runs without data credentials.

## Run from a clean clone

Use CPython 3.12 and a TeX distribution that puts `pdflatex` on PATH. These PowerShell commands use the virtual environment directly.

```powershell
git clone https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020.git
Set-Location p12_gu_kelly_xiu_2020
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
.\.venv\Scripts\python.exe -m doit
Start-Process .\docs\results\index.html
```

On Linux/macOS use `python3.12 -m venv .venv`, `source .venv/bin/activate`, then the same pip and doit commands with `python`. For a compact CPU install on Linux, install `torch==2.5.1` from the PyTorch CPU index before installing the requirements. The default build is offline after dependency installation. It generates 48 synthetic securities × 48 return months, trains all 13 models and scores the final 12 months. Synthetic output is explicitly labeled throughout the catalog, report and notebook. The saved checkpoint path is for trusted local runs.

| Command (after activating the environment) | Result |
| --- | --- |
| `python -m doit tests` | Offline research and helper tests, including the Midway automation suite on Linux |
| `python -m doit prepare` | Seeded panel, pre-imputation counts and source SHA-256 manifest under `_data/debug/` |
| `python -m doit train` | All annual fits, forecasts, ablations and checkpoint under `_output/debug/midway/years/2003/` |
| `python -m doit report` | Paper, validation and proposed cost exhibits, executed data tour and portable PDF in `_output/debug/midway/exhibits/` |
| `python -m doit pdf` | LaTeX-compiled report `_output/report.pdf` |
| `python -m doit site` | ChartBook site `docs/index.html` and public downloads `docs/results/index.html` |
| `python src/run_gkx.py serve` | Local experiment terminal at http://127.0.0.1:8765 with model/grid controls, logs, data coverage and artifact browser |

GitHub Actions runs the synthetic pipeline on every push and PR. After merging, the main workflow deploys the synthetic site through GitHub Pages. In **Settings → Pages → Build and deployment**, select **GitHub Actions** once. The generated site is an Actions artifact. The team can publish an audited historical release separately once access and disclosures are agreed.

## Historical data and computing

### Refresh live data and train on Midway3

From a Midway checkout of this branch, inspect the project and open the current campaign with the commands below. `audit` includes earlier experiments. `status` shows the selected run. Both commands can be used while training continues.

```bash
export GKX_ROOT="/project/finm32800/$USER/p12-gkx"
export GKX_RUN="$GKX_ROOT/latest-run"
KIT="$(git rev-parse --show-toplevel)/scripts/midway_latest/gkx.sh"
bash "$KIT" audit
bash "$KIT" status
```

For a new campaign, set your WRDS account and Python environment, then use `init`, `limits`, `start` and `attach`. The controller schedules one job per forecast year and model. The operator guide covers authentication, cutoffs, recovery, archiving older staged fits and retrieving scores. [Midway command guide](scripts/midway_latest/README.md)

### Use a fixed data period or a static Slurm array

Install `python -m pip install -r requirements.txt` for the WRDS client and team template tooling. Copy `.env.example` to `.env` if the machine needs local path overrides. The default WRDS username is `jiaruifeng`; override with `WRDS_USERNAME` or the prepare command's `--wrds-user`. Authorization and authentication occur only on an explicit real preparation. Source cache, fitted weights and licensed data belong on authorized local or shared storage outside Git. Confirm external-host data permissions with the institution and vendors before transferring licensed files.

```bash
# Run ONCE on an authorized host with WRDS access, then use that snapshot for every fit.
python src/run_gkx.py prepare --data real --wrds-user jiaruifeng --root /shared/gkx
python src/run_gkx.py grid --data real --profile midway --models RF,NN3
python src/run_gkx.py grid --data real --profile strict --models RF,NN3

# On the Midway login node (configure your account and partition according to RCC).
bash scripts/midway.sbatch submit real midway /shared/gkx 1987 2016

# List missing tasks for a year, inspect the saved RF years, or report one ready year.
python src/run_gkx.py plan --data real --profile midway --root /shared/gkx --year 1990
python src/run_gkx.py status --data real --profile midway --root /shared/gkx --models RF
python src/run_gkx.py report --from-models --data real --profile midway --root /shared/gkx --year 1990

# Full grid, for an approved research host. Use --device cuda with compatible PyTorch/GPU.
python src/run_gkx.py train --data real --profile strict --root /shared/gkx
python src/run_gkx.py report --data real --profile strict --root /shared/gkx
```

Each Slurm array element trains one model for one forecast year. The submitter writes a
new two-column manifest under `ROOT/slurm/`. Array index zero uses its first row.
`GKX_PARALLEL` sets the maximum number of simultaneous fits (default 4).
After a failed array finishes, repeat the same submit command with the same root, data,
profile and years. It schedules the missing pairs and attaches a new report to that
array. With all fits present it submits only the report for real data. For a submission
limit smaller than the full 390 elements, submit shorter year ranges as slots become
available. A final submission over 1987–2016 checks all years and builds the pooled report.

Each completed fit is published at `spec-*/years/YEAR/MODEL/` under the profile's
output directory. The enclosing year has the single-model completion marker. The report
checks signatures and artifacts, then assembles the standard `years/YEAR/` directories
under a lock. It reuses completed annual runs with a matching signature. Published
files use hard links when supported and copies otherwise.

On an authorized machine, the full course entry also accepts `python -m doit data=real profile=midway` or `python -m doit data=real profile=strict`. It prepares the data, fits all committed years or reuses matching completed array jobs, applies validation, compiles the report and writes the historical site to `_output/real/PROFILE/site/`. For Slurm jobs launched with a separate root, point both DATA_DIR and OUTPUT_DIR at that root's _data and _output when calling doit. The default public demo remains available separately. After scope and data-release review, the audited site's directory is the Pages upload artifact for the final historical release.

For the fixed-period workflow, once the committed end year extends past 2016, the historical doit build also compiles separate original and update reports, audits both, and links both PDFs from its catalog. The initial scientific cutoff is December 2016. Commit a verified later end month in `src/settings.py` before building the update in a fresh root. Fit the contiguous annual sequence, including the prior December before an update-only report. Run `report --period original` and `report --period update` with the same data/profile/root options. Each prints the exhibit directory. Enforce the empirical thresholds with `python src/run_gkx.py audit --exhibits PATH_PRINTED_BY_REPORT`. If an observed value misses its threshold, the CSV preserves the estimate for diagnosis. Original-paper targets are evaluated only on the original 360-month period. The current release contains a runnable synthetic demonstration; historical replications, latest common month, compute agreement and instructor sign-off are pending.

`train` accepts a single `--year`, several `--years`, a model subset and JSON candidate grids. `replay` uses the saved checkpoint to rebuild predictions and importance. `report` uses the saved annual CSVs to regenerate exhibits without fitting. Example: `python src/run_gkx.py report --cost-bps 0,2,5,10,30` reruns scenario arithmetic without changing the baseline fits. A custom grid, subset, seed, cost scenario or restricted year range writes into a distinct output location. The complete model set produces the manuscript layouts; a subset run emits its model summary and period scores. Real runs reread prepared Parquet snapshots, not WRDS, for annual fitting. RAM depends on the number of stock-months and the number of interaction columns; measure one late model-year before setting Slurm memory or simultaneous array tasks.

## Repository map

```mermaid
flowchart TD
    A["WRDS and public files"] --> P["Dated local panel"]
    B["Seeded debug generator"] --> P
    P --> F["Annual model jobs"]
    P --> C["Coverage and source checks"]
    F --> R["Forecasts and ablation scores"]
    R --> T["Forecast tables and importance figures"]
    R --> H["Portfolio weights, returns and turnover"]
    H --> K["Portfolio exhibits and trading costs"]
    T --> Z["Report, notebook and ChartBook"]
    C --> Z
    K --> Z
```

| Location | Responsibility and output |
| --- | --- |
| `dodo.py`, `src/settings.py`, `src/run_gkx.py` | Course build, committed configuration and research CLI |
| `src/gkx/{data,accounting,market_features,features}.py` | Sources, reporting lags, characteristics and immutable data snapshots |
| `src/gkx/{models,training}.py`, `src/gkx/pipeline/` | Estimators, annual selection, cached outputs, replay and report orchestration |
| `src/gkx/portfolios.py`, `src/gkx/costs.py`, `src/gkx/validation.py` | Shared portfolios, trading-cost scenarios and audit checks |
| `src/gkx/tables/`, `src/gkx/figures/` | Table statistics and layouts, variable importance, portfolio paths and coverage |
| `src/gkx/publication/`, `reports/replication.tex`, `chartbook.toml` | Manuscript, executed notebook and published ChartBook catalog |
| `src/gkx/terminal/`, `scripts/midway.sbatch` | Local experiment browser and static Slurm arrays |
| [scripts/midway_latest/](scripts/midway_latest/README.md) | Live data refresh, tmux controller, recoverable model-year workers and result inspection |
| `tests/`, `examples/chartbook/` | Project regression checks and original scaffold examples; the template helper test also runs by default |

The institution's licensed raw pulls, per-stock panel and checkpoints are excluded from the published site and repository. The site contains aggregate data and views. Full historical reproduction uses an authorized user's accounts and the replayable pull and training code. Per-run source hashes, last observed public months, fit candidates and timing conventions are recorded locally.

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
Optional scaffold scripts are grouped under `examples/chartbook/`. The P12 build reads its own modules under `src/gkx/`.

## Reference and course requirements

Gu, Shihao, Bryan Kelly, and Dacheng Xiu. 2020. "Empirical Asset Pricing via
Machine Learning." *The Review of Financial Studies* 33(5): 2223-2273.
[DOI](https://doi.org/10.1093/rfs/hhaa009).

- [Project description](https://finm-32800.github.io/FinalProject/potential_final_projects.html)
- [Final project rubric](https://finm-32800.github.io/FinalProject/final_project_rubric.html)
