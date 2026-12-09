# Deadline execution: 2026-12-10, 13:00 America/Chicago

Status: additive implementation; synthetic numerical tests are separate from
empirical Midway completion. This document does not claim the jobs have run.

## What changes

- The panel, full sample, chronological splits, features, target, Huber delta,
  penalties, complete grids, validation criterion, tolerance and ten-member
  neural ensembles are unchanged.
- All 38 years, 1987-2024, and all 13 models are planned: 494 model-year cases,
  including 390 original-period cases and 104 update cases. Existing matching
  completions are reused. The run refuses a truncated end year.
- The old all-model pilot gate is a resource-management restriction, not a
  statistical dependence between years. Under the user's request to accelerate
  the full replication, independent annual cases may now run concurrently.
  Every case still needs its own complete-grid and convergence validation.
  `--require-model-pilot` optionally restores a model-specific resource gate.
- Bounded default concurrency is 48 CPU cases (8 CPUs/64 GB each) and twelve
  GPU cases (4 CPUs/48 GB/one GPU each). Existing jobs consume these slots too.
  Availability, fair share, group allocations and Slurm limits still apply;
  requesting concurrency does not guarantee those resources are available.
- GLM annual cases use the existing checkpointed APG equations, ten penalties,
  original 10,000-iteration cap and 1e-7 full-row certificate. The new annual
  wrapper explicitly records its own solver/source identity. Slow GLM cases
  start early instead of waiting for the 1987 pilot to finish.
- OLS+H uses the already independently tested unpenalized Huber IRLS solver,
  now explicitly versioned for formal annual fitting. This is a numerical
  implementation change, not an assertion of identical APG iterates. It solves
  the same unpenalized convex objective and must pass the same full-row
  stationarity tolerance; no hidden ridge term or relaxed tolerance is added.
- GBRT+H retains sklearn's exact Huber tree grower and all 4,000 candidates.
  Four independent depth/rate paths run concurrently. Each path saves the full
  estimator and RNG state every 25 trees; warm starts retain every tree.
  Validation scores are evaluated in the original deterministic order.
- Other models retain their existing kernels. ENet uses its already accepted
  cached-Huber runner. Neural networks retain the verified CUDA environment, full ten-member
  ensembles, original seeds, per-member minibatch streams, separate BatchNorm
  moments, Adam states and early stopping. The same float32 CPU scaling is
  cached once on node-local scratch; training inputs are also cached on GPU
  when actual free VRAM leaves at least 2 GiB for workspaces. The ten independent
  members retain their original-shaped networks and independent optimizers,
  using up to four CUDA streams per allocated GPU; no losses or gradients are
  pooled between members. Every parameter candidate retains all ten members.
  A hardware/wheel/source-specific synthetic CUDA check compares the concurrent
  implementation with the original trainer before its first formal use.
  If that numerical check fails, execution explicitly falls back to the original
  sequential trainer with cached inputs; no grid/member reduction is allowed.
  Completed full-ensemble parameter candidates are checkpointed for reuse.
- A failed case is recorded without stopping unrelated cases. GLM/GBRT timeout
  attempts can automatically resume their committed checkpoints up to twice.
  Other failures remain visible for review; nonconvergence is never completion.
- Existing model locks, active job names and amended OLS protocol locks are
  respected. No running job is cancelled and no frozen legacy file is edited.

## Install and run on the existing Midway checkout

The self-contained `P12_Acceleration_Installer_v2.sh` is the primary handoff.
The current GitHub connection rejected branch creation with HTTP 403; no
published acceleration branch or remote job start is implied.

Transfer the installer from your computer to the existing Midway project
folder, then run from `/project/finm32800/hanyangliu/p12_gu_kelly_xiu_2020`:

```bash
bash P12_Acceleration_Installer_v2.sh --start
```

Omit `--start` to install the additive files and review them before launching.
The installer checks all frozen legacy sources against the tested revision
before installation, and refuses to replace an existing differing new file.
It does not checkout/reset/pull the active branch, edit the protocol, rebuild
the panel or change existing job receipts.

The launcher first prints coverage and performs Slurm `sbatch --test-only`
resource checks. Actual work still uses `srun`, since this project's earlier
`sbatch` spooling failed. A named detached tmux controller continues after SSH
disconnects; its host, plan, session and log are printed and saved.

Useful options:

```bash
# Check installation/coverage/resource requests without submitting training.
"$HOME/.venvs/p12/bin/python" scripts/accelerate_history.py --dry-run

# Read full model-year coverage, separately for the paper and update.
"$HOME/.venvs/p12/bin/python" scripts/accelerate_history.py --status --compact

# After a controller has ended, reuse its plan and committed checkpoints.
"$HOME/.venvs/p12/bin/python" scripts/accelerate_history.py --resume
```

Keep runtime source files unchanged while a controller is alive. New plan
instances cannot start a competing controller for the same panel/protocol.
The default cutoff leaves 20 minutes for evaluation; a newly dispatched
allocation's wall-time request is capped by the remaining window. Queue delays
can still push completion later, so the cutoff is not a completion guarantee.

## Evaluation

Once all 494 required forecasts exist, the controller automatically runs
`scripts/evaluate_accelerated_b.py` on a CPU allocation. It uses the original
Tables 1/3/5 computation and explicitly accepted new numerical lineages, checks
all model-year artifacts and common stock-month universes, and writes separate
1987-2016 and 2017-2024 outputs. It does not generate a full-period table from
an incomplete pilot. All used solver/protocol identities remain in the export.
The annual checkpoint/forecast files also remain available to the team's
portfolio, importance, report and transaction-cost stages; those additional
exhibits still require their own final generation and verification.

## Numerical verification

Run `python -m pytest tests/test_deadline_acceleration.py`. Checks compare the
IRLS objective/predictions to both the frozen APG implementation and independent
SciPy optimization, including rank deficiency. Boosting tests compare every
requested prefix score and selected prediction against the original single-fit
sklearn runner with one/four workers, and after an interrupted warm-start path.
Other tests reject reduced grids/corrupted checkpoints and verify complete
year/model coverage, active-job recognition and one-GPU allocation requests.
These synthetic checks do not establish runtime on the empirical stock panel.

## Real timing received on 2026-12-09 (Central)

The user confirmed that v1 was not installed or started. The 1987 pilot now
has 11/13 completed models; only GLM is running and GBRT remains incomplete.
The old arrays 64602122 and 64602124 have DependencyNeverSatisfied and belong
to the failed earlier input run. The launcher cancels precisely those arrays only
when every visible element is still owned by the current user, pending, and
marked DependencyNeverSatisfied. This releases submission slots while leaving
current GLM job 64790217 intact. It records the query and cancellation receipt.
The dispatcher now expands Slurm arrays with `squeue --array`, so each pending
array element counts against admission capacity.

The five completed neural models took 20.7973 GPU-hours together in 1987.
Holding those per-year costs and hardware constant gives these compute-only
estimates, before queue delays or growing training windows:

| Scope remaining | GPU-hours | 10 GPUs | 12 GPUs |
| --- | ---: | ---: | ---: |
| Original years 1988-2016 | 603.12 | 60.31 h | 50.26 h |
| All years 1988-2024 | 769.50 | 76.95 h | 64.12 h |

Thus v1's concurrency alone is insufficient for the roughly 37-hour window
remaining when that snapshot arrived. At 12 GPUs and a verified threefold
per-case speedup, the same extrapolation is 16.75 hours for the original neural
period or 21.37 hours for all neural years. These are conditional scenarios,
not measured empirical completion promises, and do not include GLM/GBRT or
final exhibits. Real CUDA epoch/candidate timing and the first completed
accelerated annual case are required to update the estimate.

`tests/test_deadline_neural.py` compares every NN depth at both learning rates
against Torch 2.5.1's original sequential training, including all ten seeds,
per-member stopping epochs, validation histories, final predictions and full
parameter-grid checkpoint reuse. CPU numerical equivalence is separate from
performance on the actual Midway GPU and empirical panel.

The neural regression checks also include 10,001 rows (merged final singleton)
and 10,002 rows (a two-row final minibatch). The independent-stream implementation
retains the original tensor shapes and passes exact CPU prediction and member
stopping-epoch comparisons at these boundaries. Actual CUDA equivalence is
still separately checked on Midway before enabling concurrent streams.
