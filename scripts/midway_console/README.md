# GKX Midway research console

Start on the computer where you want the browser and downloaded files. Midway runs the fits. The local process maintains an SSH session for Slurm queries and file transfer. The console dispatcher and a newly requested WRDS campaign each have their own remote tmux session.

## Start the console

The project README has copyable commands for [Windows PowerShell](../../README.md#windows-powershell) and [macOS Terminal](../../README.md#macos-terminal), including an SSH login check. The local launcher needs Git and Python 3.12 with Paramiko. The full project environment also supports `python -m doit midway_console`.

Use `--user` for your CNetID and `--remote-python` if your project environment on Midway is at a different path from the default below. On first use, confirm the SSH host fingerprint with RCC or a trusted existing connection. Answer the Midway password and Duo prompts in the terminal. For public-key-only logins, load your key into the SSH agent. The browser opens a private localhost address. Keep the terminal open while using the browser. Relaunch after a lost SSH connection. Existing Slurm allocations and the remote dispatcher continue after the local process exits.

| Option | Project default or meaning |
| --- | --- |
| `--host` / `--user` | `midway3.rcc.uchicago.edu`, `jerryfeng` |
| `--account` / `--wrds-user` | Slurm account `finm32800`, WRDS user `jiaruifeng` |
| `--base` | `/project/finm32800/{user}/p12-gkx` |
| `--run` | Observed campaign `{base}/latest-run` |
| `--remote-data` | Snapshot or scan root, initially `{base}/_data` |
| `--campaigns-dir` | Parent for named WRDS refreshes, initially `{base}/gkx-console/campaigns` |
| `--remote-python` | `/home/{user}/envs/gkx-p12/bin/python` |
| `--local-data` | Checkout's `_data` directory, a prepared snapshot or a download directory |
| `--inspect` | Print JSON inventory and visible limits, then exit |
| `--port` / `--no-browser` | Loopback HTTP port 8766 and optional manual opening |

For the login node on which Jerry already has tmux sessions, use the node's FQDN printed by `hostname -f` if directly reachable. A load-balanced SSH hostname can land on a different login node. Slurm and shared filesystem results span the cluster. The tmux session list applies to the connected node.

```powershell
.\.venv\Scripts\python.exe scripts\midway_console\app.py --remote-data "/project/finm32800/jerryfeng/p12-gkx/_data" --local-data "D:\finm32800\gkx-data"
```

The transfer page uploads native prepared snapshots, including the manifest and all its listed Parquet/CSV files. Each uploaded snapshot becomes an immutable remote import. Download copies a prepared snapshot into a directory named by its manifest SHA-256 and verifies the content on your PC. Slurm jobs must read a cluster-visible path. The example local directory can be initially empty. To acquire raw data into another cluster filesystem, specify `--campaigns-dir /absolute/path/to/campaigns`. Each new named campaign owns a `_data/transfers` directory for raw WRDS CSVs/receipts and a `_data/inputs` directory for typed inputs and public series. Confirm enough storage for a full vintage.

## Connect an existing run

1. Open **Cluster overview**. It shows live and recently finished Slurm jobs, including older arrays, reported partition CPU capacity and visible user/account limits. Elapsed and wall time come from Slurm. The stage comes from the last available log line. A missing limit or stage remains unknown. The queue is sampled every 30 seconds, allocation limits approximately every four minutes.
2. Open **Experiments**. Choose the prepared snapshot, forecast year(s), model and profile. The eligible years come from the snapshot. The worker verifies labelled months. A final year can contain fewer than twelve months.
3. In **Parameter performance**, select a year and compare the default and custom settings already evaluated. Smaller validation MSE is better. Each fit marks its selected setting. The console compares like vintages and science revisions and lists historical fits of unverified lineage separately. A hidden staging folder in the old whole-year run is usable here when its four required model files are present and the year/model metadata agrees. Its score is evidence of that individual fit.
4. To establish a default benchmark, leave **Full default grid** selected. To compare custom settings, select **independent jobs** or **shared fit**, check candidate boxes or edit the JSON array, enter e.g. `1987, 1990-1992`, then click **Queue trials**. A repeated identical request returns its existing identity. Individual batches accept up to 512 jobs. A joint grid supports all 4,000 strict GBRT settings in one year. Default and custom jobs use the project's standard training windows, validation selection and seed.
5. Select a console trial to see its attempts, partition, resource request, last log, result path and first predictions. Use **Download fit and forecasts** to copy the fit metadata, predictions, importance and a receipt to the configured local data directory. The selected fit also reports realized zero-benchmark OOS R², labelled stock-months and months covered. The methodological comparison is the validation score. Using realized test performance to choose the next year's historical model would introduce look-ahead.
6. **Console scheduling policy** controls the in-flight ceiling (0 = automatic), dispatch rate, poll interval, CPU, memory and walltime by model class. The scheduler considers all jobs visible under the SSH user, checks advertised partition/association/QoS and node limits, and tests feasible combinations with Slurm. The scheduler decides start times. A high CPU count alone cannot accelerate serial boosting. Independent years or parameter sets provide the outer parallelism.
7. Pause suppresses new submissions, requests a user hold on an owned pending allocation, or asks a running worker to stop after a durable checkpoint. Resume reopens the same result. Saving occurs at estimator-dependent boundaries. GBRT supports increments of five trees with the recognized model implementation. Other models may run through the entire current fit before reaching a checkpoint. Pending holds occupy submission slots. OOM and time-limit retries use larger feasible requests or the last saved checkpoint. A definitively blocked job can be retried after adjusting its resources. Ambiguous submissions stay visible for reconciliation to avoid duplicate work.

For trees, use a shared fit for different tree counts at the same GBRT depth/rate. PCR and PLS share their component paths. With the recognized estimator code a shared GLM fit computes the training quartiles and spline design once across penalties, in bounded blocks. Use independent jobs for independent RF depths, elastic-net penalties or neural learning rates if allocation allows. For isolated OLS-3 the current research code reads three predictors and retains a replay-compatible checkpoint. Concurrent RF jobs use the CPUs allocated to each worker, with joblib and BLAS thread budgets set on each node.

## Refresh data and inspect provenance

**Data & access → Start / reconnect** starts the acquisition → preparation → year/model fits → reporting pipeline in a named campaign. On Windows, **Open WRDS terminal** opens an SSH window. On macOS, paste the displayed SSH command into a second Terminal window. The command attaches to the campaign's tmux session on its owner login node. Complete any Midway SSH prompts, then enter your WRDS password and approve its Duo challenge. Detach with Ctrl+B then D. Existing snapshots can be inspected directly.

The data-source table gives the dataset, key, use, observed file count/size and path, and coverage or receipt information when available. **Inspect metadata** reads only Parquet footers and the manifest. SHA-256 values in this display are the declared digests. The worker verifies the snapshot content before its first use and rechecks changed file stamps. The coverage report distinguishes the date being requested from the last consecutive supported labelled return month and the last month with all exhibit inputs. An incomplete calendar month and missing lagged macro or report series can make those dates different.

## Runtime layout and compatibility

The local launcher deploys the committed Git HEAD into `{base}/gkx-console/releases/<commit>`. The release has its own checkout. Isolated trials reside under `{base}/gkx-console/experiments/<release>-<configuration>/requests/<id>/`. Their manifest records the snapshot hash, research code hash, grid, profile, year and seed. The console first checks the campaign’s frozen science, then compatible Midway working trees, then the deployed release. It preserves local changes. The historical estimator whose sole Git difference is the RF worker count receives the parallel RF setting in that private copy. When both the training implementation and estimator have the supported fingerprints, a private copy receives the tested OLS-3 projection. A new Git revision or connection scope opens its own trial ledger. Reopen the original revision/configuration to control its trials. Existing `latest-run`, `model-year-v1` and the original whole-year array are observed through their own files. They receive no pause or retry commands from this interface. Closing a browser never cancels jobs.

The optional operations task is registered in `dodo.py` and `chartbook.toml`. The default course pipeline remains acquisition/preparation → train → report/audit → PDF and ChartBook. Trial results have a separate output tree so custom model selection cannot enter the paper tables by accident.
