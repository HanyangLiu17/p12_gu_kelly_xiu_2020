# Project Progress and Completion Record

Use this page to see the status of all seven stages and open the evidence record for each one.

This is a manually maintained team record. The initial **Not recorded** status means the team has not entered verified progress here; it does not mean the work has not started. Existing code, running jobs, and completed outputs should be recorded separately.

## How to update this page

1. Open the relevant step below and record its owner, reviewer, current status, and evidence.
2. Use these statuses consistently: **Not recorded**, **Not started**, **In progress**, **Blocked**, **Ready for review**, or **Done**.
3. Link the output version, validation results, and relevant PR or job record. For restricted artifacts, provide authorized retrieval instructions and a manifest/hash.
4. Check the step's completion box only after its [workflow acceptance checks](WORKFLOW.md) and evidence have been reviewed.
5. Update both the summary row and the detailed record in the same PR. In a Markdown file, edit `[ ]` to `[x]` to check a box; this does not happen automatically when code is pushed.

Never paste credentials or licensed raw data into this page. GitHub CI status and Midway job status are separate evidence to record; this page does not monitor them automatically.

## Summary

| Step | Status | Owner | Reviewer | Last updated |
| --- | --- | --- | --- | --- |
| [1. Acquire raw data](#step-1) | Not recorded | Unassigned | Unassigned | Not recorded |
| [2. Construct and validate features](#step-2) | Not recorded | Unassigned | Unassigned | Not recorded |
| [3. Train models](#step-3) | Not recorded | Unassigned | Unassigned | Not recorded |
| [4. Generate out-of-sample forecasts](#step-4) | Not recorded | Unassigned | Unassigned | Not recorded |
| [5. Reproduce the paper's results](#step-5) | Not recorded | Unassigned | Unassigned | Not recorded |
| [6. Update and extend](#step-6) | Not recorded | Unassigned | Unassigned | Not recorded |
| [7. Prepare the submission](#step-7) | Not recorded | Unassigned | Unassigned | Not recorded |

<a id="step-1"></a>

## Step 1: Acquire raw data

- [ ] Step 1 complete: acceptance checks and supporting evidence reviewed.
- **Status:** Not recorded
- **Owner:** Unassigned
- **Reviewer:** Unassigned
- **Last updated:** Not recorded
- **Acceptance checks:** [Workflow, step 1](WORKFLOW.md#1-acquire-raw-data)

**Evidence to link**

- Raw-data manifest: source/query, retrieval time, date coverage, row counts, file hashes, and authorized retrieval instructions.
- Completed-download or audit report; note unresolved sources or interrupted transfers.

**Recorded evidence:** To be added.

**Open issues / next action:** To be recorded.

<a id="step-2"></a>

## Step 2: Construct and validate features

- [ ] Step 2 complete: acceptance checks and supporting evidence reviewed.
- **Status:** Not recorded
- **Owner:** Unassigned
- **Reviewer:** Unassigned
- **Last updated:** Not recorded
- **Acceptance checks:** [Workflow, step 2](WORKFLOW.md#2-construct-and-validate-features)

**Evidence to link**

- Panel version and feature dictionary; include the panel completion report.
- Validation test results, coverage/validation table, and coverage/validation figure.
- Document missingness, filter losses, availability-date checks, and unexplained coverage changes.

**Recorded evidence:** To be added.

**Open issues / next action:** To be recorded.

<a id="step-3"></a>

## Step 3: Train models

- [ ] Step 3 complete: acceptance checks and supporting evidence reviewed.
- **Status:** Not recorded
- **Owner:** Unassigned
- **Reviewer:** Unassigned
- **Last updated:** Not recorded
- **Acceptance checks:** [Workflow, step 3](WORKFLOW.md#3-train-models)

**Evidence to link**

- Model-by-forecast-year run inventory with job status, failures/timeouts, and rerun ownership.
- Completed-fit manifests and checkpoint locations, with data/configuration/code versions.
- Training and validation dates, selected parameters, seeds, software versions, runtime, and any computational reductions.

**Recorded evidence:** To be added.

**Open issues / next action:** To be recorded.

<a id="step-4"></a>

## Step 4: Generate out-of-sample forecasts

- [ ] Step 4 complete: acceptance checks and supporting evidence reviewed.
- **Status:** Not recorded
- **Owner:** Unassigned
- **Reviewer:** Unassigned
- **Last updated:** Not recorded
- **Acceptance checks:** [Workflow, step 4](WORKFLOW.md#4-generate-out-of-sample-forecasts)

**Evidence to link**

- Forecast manifest and authorized file locations linked to the exact fitted models and data.
- Stock-month/model coverage and unique-key/date-alignment checks.
- Checkpoint replay result within the declared tolerance and documented common evaluation sample.

**Recorded evidence:** To be added.

**Open issues / next action:** To be recorded.

<a id="step-5"></a>

## Step 5: Reproduce the paper's results

- [ ] Step 5 complete: acceptance checks and supporting evidence reviewed.
- **Status:** Not recorded
- **Owner:** Unassigned
- **Reviewer:** Unassigned
- **Last updated:** Not recorded
- **Acceptance checks:** [Workflow, step 5](WORKFLOW.md#5-reproduce-the-papers-results)

**Evidence to link**

- Links to Tables 1, 3, 4, 5, 7, and 8 and Figures 4, 5, and 9, with their generating outputs.
- Paper-version mapping, predeclared match tolerances, test results, and numerical comparison.
- Portfolio and metric definitions, plus explanations of material differences from the paper.

**Recorded evidence:** To be added.

**Open issues / next action:** To be recorded.

<a id="step-6"></a>

## Step 6: Update and extend

- [ ] Step 6 complete: acceptance checks and supporting evidence reviewed.
- **Status:** Not recorded
- **Owner:** Unassigned
- **Reviewer:** Unassigned
- **Last updated:** Not recorded
- **Acceptance checks:** [Workflow, step 6](WORKFLOW.md#6-update-and-extend)

**Evidence to link**

- Verified common update endpoint and separate updated-period exhibits and conclusions.
- Instructor-agreed extension scope recorded in the README.
- Transaction-cost results, turnover/cost definitions, and zero-cost and cost-monotonicity test results.

**Recorded evidence:** To be added.

**Open issues / next action:** To be recorded.

<a id="step-7"></a>

## Step 7: Prepare the submission

- [ ] Step 7 complete: acceptance checks and supporting evidence reviewed.
- **Status:** Not recorded
- **Owner:** Unassigned
- **Reviewer:** Unassigned
- **Last updated:** Not recorded
- **Acceptance checks:** [Workflow, step 7](WORKFLOW.md#7-prepare-the-submission)

**Evidence to link**

- Final report/PDF, executed notebook, and published ChartBook site links.
- Clean-clone reproduction record, environment and data-access instructions, measured runtimes, and CI results.
- Reviewed/merged PR records, final main commit, and submission/meeting information.

**Recorded evidence:** To be added.

**Open issues / next action:** To be recorded.
