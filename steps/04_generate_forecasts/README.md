# Step 4: Generate out-of-sample forecasts

[All steps](../README.md) | [Progress summary](../../PROJECT_STATUS.md) | [Workflow](../../WORKFLOW.md)

## Status and responsibility

- **Status:** Not recorded.
- **Owner:** Not recorded.
- **Reviewer:** Not recorded.
- **Completion:** Not recorded; inspect the actual work before changing status.

## Scope and acceptance

**Work**

For each test month, use the available inputs and the corresponding fitted model to predict next-month returns. Apply agreed sample, date, and field definitions across models. Freeze forecasts before aligning them with realized returns for evaluation.

For example, use information available at the end of January to predict February returns. Realized February returns are used afterward for evaluation.

**Handoff**

Forecast files identify the stock, information month, target-return month, model, and predicted return, and link to the corresponding data, model, and configuration versions. Join realized returns, market equity, and other evaluation fields using shared rules.

- [ ] Forecasts cover the required models and test months; unique keys and date alignment have been checked.
- [ ] Common comparison samples and missing-data treatment are documented.
- [ ] Saved models reproduce the corresponding forecasts within an agreed tolerance.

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

[Next: Step 5](../05_reproduce_results/README.md)
