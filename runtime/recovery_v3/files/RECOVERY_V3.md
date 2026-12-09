# Additive recovery after the overnight 2026-12-09 run

At the supplied 13:02 Central snapshot, 185/494 model-years were accepted:
142 neural fits and 43 CPU fits. The remaining neural queue was empty because
48 cases had failed: 36 CUDA out-of-memory errors and 12 strict portable-export
checks. These were execution failures, not successful model results.

The numerical-export example was NN5 in 1990: one of 32 probe observations
differed by 3.755e-6 after folding post-ReLU batch normalization into the next
linear layer. The failed memory example was NN2 in 2011, on a 15.77-GiB V100
with 15.11 GiB of active Torch allocations. Raising system RAM alone would
not address that GPU-memory error.

## Recovery implementation

- All existing frozen source files, protocols, accepted forecasts, and original
  failed attempts remain in place. A combined matcher accepts each unique old
  valid forecast or a newly versioned recovered forecast, never both and never
  by comparing their investment performance.
- Failed neural cases retain the same training/validation windows, CPU scaling,
  ten parameter candidates, ten independent member seeds, Adam/L1 loss,
  batch size 10,000, maximum 100 epochs and patience five.
- The recovery stores original unfolded Linear/ReLU/BatchNorm state dictionaries.
  After a pickle round trip, every member must reproduce its CPU Torch forward
  output exactly. The old tolerance is not loosened. This changes the numerical
  inference representation and is explicitly recorded under a new solver ID;
  small floating-point differences from previously folded inference are possible.
- GPU train and validation caches share a total budget of the smaller of 8 GiB
  and half the measured free VRAM. Other data stays in a float32 memmap with a
  free-space check. A fixed pool of at most four CUDA streams is reused across
  the full grid. Cached inputs and CPU inference do not reduce sample coverage.
- Hardware-specific synthetic CUDA checks compare parallel and sequential
  training before formal use. These are not empirical project results.
- Old folded candidate checkpoints are retained. Failed cases use a separate
  full-grid checkpoint namespace, because old checkpoints cannot reconstruct
  the original unfused BatchNorm states.
- Two actual failed cases, early NN5 and late NN5, run as pilots before the
  neural lane expands to four allocations. Recovery jobs use distinct names
  and no reduced `TimeMin`; the old overnight helper cannot shorten them.
- A separate CPU lane can request up to 32 additional non-GLM cases, with a
  total-user caslake ceiling of 80 allocations. It balances model families,
  reserves capacity for short models, uses the original worker and case locks,
  and skips currently active, accepted or unresolved failed CPU cases.
  Existing 48 CPU jobs continue. Requested capacity is subject to actual
  scheduler availability and account limits.
- Completed sidecar cases that the original controller later queues again are
  recognized by their formal receipts; pending no-op allocations receive a
  ten-minute backfill minimum. They do not fit another model.

## Review and completion

Run `scripts/show_recovery_progress.py` with the existing CPU Python to read
combined coverage. The old overnight summary cannot recognize the new solver
and will continue listing original failed attempts.

Only complete coverage of all 494 cases permits the separate allocated
combined evaluator to generate full-period Tables 1, 3 and 5. Its lineage
records every numerical solver used. Other project figures, model importance,
portfolio exhibits and the final report still require their own execution and
review. No empirical completion or deadline guarantee is implied by local tests.
