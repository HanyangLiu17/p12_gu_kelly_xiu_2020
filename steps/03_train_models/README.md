# Step 3: Train models

[All steps](../README.md) | [Progress summary](../../PROJECT_STATUS.md) | [Workflow](../../WORKFLOW.md)

## Status and responsibility

- **Status:** Not recorded.
- **Owner:** Not recorded.
- **Reviewer:** Not recorded.
- **Completion:** Not recorded; inspect the actual work before changing status.

## Scope and acceptance

**Work**

Follow the paper's chronological training, validation, and testing design. Fit OLS, penalized linear models, dimension-reduction models, random forests, boosted trees, and neural networks; select parameters using validation data. The original out-of-sample evaluation period is 1987-2016; report the update separately.

Split Midway jobs by forecast year and model. Record resources, runtime, and job status; diagnose failed or timed-out jobs before resuming them. Document any computational reductions and their effects.

**Handoff**

Model checkpoints, fitted preprocessing rules, parameter-selection records, random seeds, software and code versions, training and validation dates, completion records, and file hashes.

- [ ] Test-period realized returns were not used for training or parameter selection.
- [ ] Every required model-year fit has a verifiable completion record.
- [ ] Deviations from the paper and the computational scope are documented.

## Evidence and handoff record

| Item | Recorded evidence |
| --- | --- |
| Input artifacts and versions | Pending |
| Implementation branch/commit or reviewed PR | Pending |
| Run/check command and environment | Pending |
| Output artifacts and hashes | Pending |
| Test/validation report | Pending |
| Reviewer and review result | Pending |

## Open issues and next action

To be recorded by the stage owner. Existing implementation may be on a development branch; link and inspect it before starting duplicate work.

[Next: Step 4](../04_generate_forecasts/README.md)
