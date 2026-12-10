# Jerry's independent GKX replication

The research code and annual model parameters come from `jiarui/gkx-replication-v3` at `f280d6d`. The live campaign in the December 9 interim export used `e2b1978`; its frozen `code/` and `ops/` take precedence for recovery. The combined repository keeps the import names used by existing checkpoints.

| Directory | Contents |
| --- | --- |
| `src/gkx/data.py`, `features.py`, `accounting.py`, `market_features.py` | Historical inputs, formation-month signals and snapshot construction |
| `src/gkx/models.py`, `neural.py`, `training.py` | Original grids, estimators, annual splitting, validation, weights and predictions |
| `src/gkx/pipeline/` | Annual fits, restart signatures and exhibit assembly |
| `src/gkx/tables/`, `figures/`, `publication/` | Jerry's tables, figures, notebook and report |
| `scripts/midway_latest/`, `scripts/midway_console/` | Original campaign controller and optional interactive console |
| `acceleration/` | Recovery-only FP64 Huber working-set solver, streamed spline groups and optional C++ kernels |
| `../../scripts/team/` | Live status, Slurm repair arrays, checkpoint replay and two-source collection |

## Existing Midway campaign

From the **root of the integration checkout** on Midway3, set the paths once.

```bash
R=/project/finm32800/$USER/p12-gkx/latest-run
D="$(dirname "$(realpath "$R")")/gkx-repair-v1"
P=$(cat "$R/python.path")
"$P" scripts/team/campaign.py "$R" --repair "$D" --slurm
"$P" scripts/team/submit.py "$R" "$D"
```

To let the login-node supervisor cycle independently, run the following from the integration root. It submits a pilot for each penalized model, waits for local checkpoint replay, then releases the remaining eligible years. Each poll rereads the baseline ledger. A separate report allocation starts after all pairs are accepted. Its job ID is recorded in `D/report-submission.json`; completion and final exhibits are reported by Slurm and the report job. The running tmux session stores status in `D/status.csv` and its terminal output in `D/supervisor.log`.

```bash
mkdir -p "$D"
tmux new-session -d -s gkx-repair-v1 bash scripts/team/watch-repairs.sh "$R" "$D" "$PWD"
tail -n 18 "$D/supervisor.log"
```

To start one affected ENet year as a pilot, use the same command with a year filter. The next command dispatches the remaining eligible ENet and GLM years after the pilot has been reviewed. `--parallel` limits simultaneously running array elements per model. `--hours`, `--memory-gib`, `--cpus`, and `--partition` can be set for a specific allocation. The baseline controller continues managing waiting and submitted pairs. Accepted repairs stay in `D/accepted/YEAR/MODEL/` with their own hashes and replay results.

```bash
"$P" scripts/team/submit.py "$R" "$D" --models ENet --years 1995 --submit
"$P" scripts/team/submit.py "$R" "$D" --models GLM --years 2025 --submit
"$P" scripts/team/submit.py "$R" "$D" --models NN4 NN5 --parallel 2 --submit
"$P" scripts/team/campaign.py "$R" --repair "$D" --watch 60 --slurm
# In a second shell, reuse R, D, P once the pilot log reports ACCEPTED.
"$P" scripts/team/submit.py "$R" "$D" --models ENet GLM --parallel 3 --submit
```

The monitor prints Slurm elapsed time and time limits, recent log output, and an observed rate and remaining time for a tree path or importance pass when two progress counts are available.

The NN worker preserves the training order, optimizer and seeds. If folding batch normalization into the next affine layer fails the original numerical tolerance on the validation probe, it stores the original weights and normalization buffers and replays PyTorch inference in the original order. The checkpoint and test predictions must still pass replay. The repair worker can use the installed C++ compiler and also runs with NumPy and BLAS. The earlier benchmark launcher required Rust; the new worker runs with the existing Python environment.

The repair job reads the exact frozen training/validation/test windows, seed and validation grid. ENet and GLM use the same Huber threshold and penalties as the baseline. All candidates must satisfy a full-design KKT residual tolerance of `1e-7`. Fitted values can change after convergence. The GLM evaluates four spline terms per active group and limits the FP64 cache. A C++ spline kernel must match the NumPy basis on the fold. The optional GBRT `--cpp-trees` backend requires scikit-learn 1.5.2, a memory budget, identical tree splits and validation predictions on a subset, and a shorter pilot time. Its full-sample speed and equivalence still depend on the fold. Existing GBRT workers use their frozen implementation.

`submit.py` records an intent before invoking Slurm. An interrupted acknowledgement leaves the token in `D/submissions/`; reconcile the token with `squeue` and `sacct` before retrying. Another invocation skips submitted pairs. After Slurm reports a timeout, OOM, preemption or node failure, it can submit the outstanding pairs again using saved candidates. A deterministic failure needs its log and a corrected code version. Use a new repair directory for a changed protocol after a failed attempt. An existing acceptance remains available for comparison.

When RCC explicitly rejects the batch submission for insufficient shared SUs, the receipt preserves the scheduler response. That model-year becomes eligible again. On the same account and partition, the worker waits 15 minutes before validating a real request shape with `sbatch --test-only`. Once Slurm accepts the preflight, it tries a real submission and records its job ID. The submission lock coalesces simultaneous retries. The monitor continues polling the original ledger during the wait. Check the course account with `accounts balance`. After an allocation is restored, a manual submission may use `--check-allocation-now` to advance the next preflight. A receipt with an ambiguous acknowledgement still holds its model-years for reconciliation.

Run the audit on a compute node. It hashes the snapshot, checks each stock and target month, replays the serialized weights on the held-out panel, checks variable-importance identities and records SSE. The `quality.csv` and `quality.json` files support further targeted retries. For final assembly, the report job performs a fresh audit and requires every requested model-year to pass. On a historical `latest-run` through 2025-12 this requires 507 pairs. The renderer carries December 2016 holdings into the update turnover calculation. It then collects both implementations into `D/team-final` using the committed Ivonne results or the directory given by `GKX_IVONNE_RESULTS`. Three recoverable exits without newer solver or model checkpoints hold that pair for a resource review.

```bash
sbatch scripts/team/inspect.sbatch "$R" "$D"
sbatch scripts/team/study.sbatch "$R" "$D" "$D/final"
```

For a fresh campaign, use a new `GKX_RUN`, set `GKX_REPO="$PWD/replications/jerry"` at the integration repository root and follow `scripts/midway_latest/README.md` with the launcher under `replications/jerry/`. The live data account authorizes acquisition. Existing snapshots can be used offline. The frozen runs and the comparison package are private working material.
