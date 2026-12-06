# Step 2: Construct and validate features

[All steps](../README.md) | [Progress summary](../../PROJECT_STATUS.md) | [Workflow](../../WORKFLOW.md)

## Status and responsibility

- **Status:** Not recorded.
- **Owner:** Not recorded.
- **Reviewer:** Not recorded.
- **Completion:** Not recorded; inspect the actual work before changing status.

## Scope and acceptance

**Work**

Build a panel with one row per stock and formation month. Compute the 94 stock characteristics and add macro predictors, industry indicators, and interactions. Apply the paper's information-lag, linking, delisting-return, missing-value, and preprocessing conventions.

Check stock-month uniqueness, characteristic formulas, return alignment, and information availability. Reconcile selected measures against independent sources or accounting identities, and examine filter losses and coverage over time.

**Handoff**

A fixed cleaned-panel version, a feature dictionary, a validation report, and at least one coverage/validation table and one coverage/validation figure. Captions explain the findings and their implications for confidence in the results.

- [ ] Key validation checks run as tests with tolerances set before inspecting results.
- [ ] Coverage changes, missingness, and filter losses have documented explanations.
- [ ] The data version, feature order, and eligible training sample are fixed.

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

[Next: Step 3](../03_train_models/README.md)
