# Run GKX on Midway

The controller refreshes the inputs, freezes a dated snapshot and submits one CPU job per **forecast year and model**. A finished fit is available while other models are running. Use Bash on a Midway3 login node. Run commands from the same shell until the variables below are set again.

## Open an existing run

For a campaign already running under the course project, its own launcher is available from any working directory.

```bash
export GKX_ROOT="/project/finm32800/$USER/p12-gkx"
export GKX_RUN="$GKX_ROOT/latest-run"
KIT="$GKX_RUN/ops/gkx.sh"
GKX_PYTHON=$(cat "$GKX_RUN/python.path")
bash "$KIT" status
tail -n 25 "$GKX_RUN/logs/controller.log"
squeue -u "$USER" -o '%.25i %.20j %.10T %.10M %R %Z'
```

`%Z` shows each job's working directory. A legacy `gkx-fit` array can still occupy resources in `$GKX_ROOT/repo` while the new controller submits jobs in `$GKX_RUN`. The two runs keep separate outputs. Slurm counts both against the applicable user and account limits. A session name, a lock file or a log line saying `fitting` does not establish completion.

`tmux ls` lists sessions on the login node you are using. An old shell in another session is harmless. Inspect its foreground program and child processes to see what it is doing. A session shown as Bash can have an active Python child. Attach from the login node printed by `start`. Press **Ctrl+B**, release, then **D** to detach and leave the controller running.

```bash
tmux list-panes -a -F '#{session_name}  pid=#{pane_pid}  cwd=#{pane_current_path}'
# Example for a session named gkx-data
pstree -p "$(tmux display-message -p -t gkx-data '#{pane_pid}')"
bash "$KIT" attach
```

Each run uses the resolved path of `GKX_RUN` to name its tmux session. A lock in that directory permits one controller across login nodes. Separately submitted jobs and controllers using other directories have their own lifecycles. Pulling a Git commit does not deploy changes into an active run's frozen `ops/` or `code/`.

## Start a campaign from the repository

From a checkout containing this guide, run the following on Midway. A separate checkout lets you update the launcher while an older job uses another working tree. Set `WRDS_USER` to **your WRDS login**. The example uses this project's WRDS account name. `GKX_PYTHON` must name the Python executable in the project environment with the live-data dependencies from `requirements.txt`.

```bash
export GKX_ROOT="/project/finm32800/$USER/p12-gkx"
export GKX_RUN="$GKX_ROOT/latest-run"
export GKX_PYTHON="$HOME/envs/gkx-p12/bin/python"
export WRDS_USER=jiaruifeng
KIT="$(git rev-parse --show-toplevel)/scripts/midway_latest/gkx.sh"

bash "$KIT" --help
bash "$KIT" audit
bash "$KIT" result 1990 RF
bash "$KIT" init
bash "$KIT" limits
bash "$KIT" start
bash "$KIT" attach
```

1. `audit` lists your queued jobs and inspects published model files under the course root, its experiment directories and the selected run. It groups completed models by profile and year. The repository launcher also lists unpublished models in old whole-year staging directories.
2. `result YEAR MODEL` prints each matching experiment path, training, validation and test dates, selected parameters and the first three predictions. Match the path to the experiment you want.
3. `init` stores the Chicago as-of date, profile and science code provenance in `run.json` and `code/source.json`. It first looks for the model-year entry point in `$GKX_ROOT/model-year-v1/repo`, then `$GKX_ROOT/repo`. An explicit `GKX_REPO` selects a different working tree, including its local scientific edits. With neither default checkout available, initialization retrieves the pinned upstream implementation. Set `GKX_PROFILE=strict` before initializing if you want its grid. The default is `midway`.
4. `limits` displays the node resources, visible Slurm limits and association information used to evaluate requests. `start` launches a background tmux session or identifies the existing one on this host.
5. At the WRDS prompt, enter your password and approve Duo. An optional libpq passfile can be supplied through `PGPASSFILE` before starting. Give it mode 600. Workers use offline inputs. The controller resumes completed WRDS shards from disk and skips acquisition once it has the transfer inventory.

For a later data release, set `GKX_RUN` to a **new directory** before initialization. `GKX_ASOF=YYYY-MM-DD` optionally pins the requested release date. Existing runs keep their original date, interpreter, scientific source and operations. Use the repository launcher to access new read-only commands alongside an older frozen run.

## Understand the data cutoff

```bash
cat "$GKX_RUN/coverage.json"
tail -n 14 "$GKX_RUN/coverage-months.csv"
```

These files appear during preparation. `asof` is the acquisition boundary. `train_end` is the last contiguous target month with usable predictors and observed returns. `report_end` also requires the contemporary benchmarks. A partial final year is scored through the last observed target month. The program checks completed calendar months and rejects interior gaps.

| Source | How it constrains the run |
| --- | --- |
| Goyal macro workbook | All eight macro predictors must be observed in the formation month. December signals can support January predictions. The S&P 500 benchmark is needed in the target month for the comparison exhibits. |
| French FF3, FF5 and Momentum | The target month's risk-free rate is used for excess returns. The additional factors constrain the comparison exhibits. |
| CRSP monthly, daily and equal-weighted index | The target requires stock returns. Recent formation months require a complete, consistent trading calendar for the daily stock and selected EW series. |
| Compustat, CCM and FRED CPI | Effective links, annual and quarterly release lags, later reported RDQ dates and the applicable CPI month determine when accounting inputs can be used. |
| FRED USREC | Recession dates constrain the report window. |

The archived public check on December 7, 2026 found Goyal macro signals and S&P returns through December 2025, French data through September 2026, CPI through October 2026 and USREC through November 2026. With those files January 2026 is a candidate training month and December 2025 is the latest possible complete exhibit month. Each run checks the downloaded files and the account's WRDS coverage before selecting either date. The archived observations include per-series hashes. [Dated public coverage](public-coverage-2026-12-07.csv)

The controller records the actual vendor revisions retrieved. A historical as-of parameter caps observation dates and does not reconstruct vintages that were available on that earlier date. The bundled NYSE month-end calendar covers 2016–2026. The project uses `pandas-market-calendars` for later months.

## Monitor, tune and recover

```bash
bash "$KIT" status                  # One snapshot from shared files
bash "$KIT" watch                   # Refresh every 30 seconds. Ctrl+C closes the view
bash "$KIT" log prepare             # Follow an assigned Slurm attempt
bash "$KIT" log 1990/RF             # Task keys use YEAR/MODEL
bash "$KIT" result 1990 RF          # Result arguments use separate words
tail -n 40 "$GKX_RUN/logs/controller.log"
```

Each model-year becomes eligible after preparation. The controller interleaves early and late years, counts queued work and checks requests with `sbatch --test-only`. `PD` means pending and `R` means running. A pending job can have an ID before Slurm creates its log. Before an ID is assigned, inspect `status` or the controller log. `ledger.json` records the task key, attempts, Slurm IDs, partitions, CPU, memory, time requests and termination details.

Edit `$GKX_RUN/policy.json` for run-specific limits. Each class gives CPUs, GiB and starting hours, in that order. The supplied policy requests 12 CPUs and 112 GiB for RF, 2 CPUs and 112 GiB for GBRT, and initially submits up to 12 jobs per 60-second poll. An `inflight` of zero selects the discovered queue budgets. When submission limits are hidden, `unknown_submit_window` sets a fallback. The `beagle3-long` policy is eligible after a timeout. Effective partition, QoS, account and node limits and Slurm priorities determine which requests run. [RCC partitions and QoS](https://docs.rcc.uchicago.edu/slurm/partitions/)

The controller retries timeouts, memory exhaustion, node failures and preemption according to the resource policy and saved progress. Candidates, selected fits, supported GBRT tree batches and importance progress have checkpoints. Some individual fits must still finish within an allocation. A deterministic error or repeated lack of progress can leave a task `BLOCKED`. Other eligible tasks can continue.

After a lost controller, use the same run directory and `resume`. Previously submitted Slurm jobs survive an SSH disconnect. For a blocked task, inspect its log, correct the cause, then use `retry` **after the controller has exited**.

```bash
bash "$KIT" retry 1990/GLM           # For this blocked task, after fixing the cause
bash "$KIT" resume
bash "$KIT" attach
```

For an ordinary disconnect with a live controller, use `attach` alone. `retry all` reopens blocked tasks. An `UNKNOWN` submission needs reconciliation to prevent a second copy. Look up its unique token in `squeue` and `sacct`. With a known job ID, wait for accounting to report the terminal state. A single unknown-ID task can be reset explicitly after verifying Slurm never accepted it.

## Retain results from older whole-year jobs

The old worker writes a finished model under `years/.YYYY-attempt/YYYY/MODEL/` and publishes `years/YYYY/complete.json` only after all models for that year finish. Plain `ls` hides the staging directories. Inspect before cancelling jobs. The helper checks the four nonempty artifacts and the year/model identity in `fit.json`. The old worker writes that file last. For a live job the inspection is a point-in-time view.

From the repository checkout run the following. Keep the archive on the same project filesystem. Replace the example array ID in the archive name for a different campaign.

```bash
OLD_YEARS="$GKX_ROOT/_output/real/midway/years"
RETAIN="$(git rev-parse --show-toplevel)/scripts/midway_latest/legacy_staging.py"
ARCHIVE="$GKX_ROOT/legacy-salvage/64310264"
"$GKX_PYTHON" "$RETAIN" "$OLD_YEARS"
"$GKX_PYTHON" "$RETAIN" "$OLD_YEARS" --save-to "$ARCHIVE"
find "$ARCHIVE" -type f -name fit.json | wc -l
```

Each structurally complete model is published to the archive as a set of four hard links. Its data survives removal of the original temporary directory. An incomplete model is skipped and can be picked up by running the command again. Archives keep attempts separate and refuse conflicting contents. The linked files share their contents with the original files, so treat them as read-only. The archive has no signed annual completion marker. Forecasts can be inspected there. Scientific reuse in the refreshed run requires a published source and matching provenance and panels. See `reuse.json` for import decisions.

## Collect the results

```bash
cat "$GKX_RUN/finished.json"
head "$GKX_RUN/scores-all.csv"
tail "$GKX_RUN/scores-monthly.csv"
EXHIBITS=$("$GKX_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["exhibits"])' "$GKX_RUN/finished.json")
head "$EXHIBITS/model_summary.csv"
```

`finished.json` is written after the report is published. The pooled out-of-sample score is `100 × (1 − sum(squared prediction errors) / sum(squared realized excess returns))`. Monthly scores include the sample count. Benchmarked exhibits end at `report_end`. Use their validation table to inspect deviations from the paper.

To copy the pooled scores from **Windows PowerShell**, replace the RCC username with yours.

```powershell
$rccUser = 'jerryfeng'
scp "${rccUser}@midway3.rcc.uchicago.edu:/project/finm32800/$rccUser/p12-gkx/latest-run/scores-all.csv" "$HOME/Downloads/"
```

## Verify the automation offline

Run the following from the repository root with the project Python. The tests use synthetic inputs and simulated scheduler responses. The smoke run fits all 13 models and builds a report truncated to six target months.

```bash
python -m pytest -q scripts/midway_latest/tests
sample=$(mktemp -d)
GKX_REPO="$PWD" python scripts/midway_latest/tests/science_smoke.py "$sample/run"
```

Source releases are available from the providers. [Goyal](https://sites.google.com/view/agoyal145/) · [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) · [FRED CPI](https://fred.stlouisfed.org/series/CPIAUCNS) · [FRED USREC](https://fred.stlouisfed.org/series/USREC) · [WRDS CRSP](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/center-for-research-in-security-prices-crsp/)
