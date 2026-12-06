# Step 1: Acquire raw data

[All steps](../README.md) | [Progress summary](../../PROJECT_STATUS.md) | [Workflow](../../WORKFLOW.md)

## Status and responsibility

- **Status:** In progress - source implementation documented; real-data handoff not verified.
- **Owner:** Not recorded.
- **Reviewer:** Not recorded.
- **Completion:** Pending the real-file checks below.

## Implementation adopted from Jiarui's branch

Reference branch: `jiarui/gkx-replication-v3`.

Pinned reference commit: [`e2b1978d48ac1859ccf79903b5a8a407761dc6a6`](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/commit/e2b1978d48ac1859ccf79903b5a8a407761dc6a6).

This step reuses and cites that implementation. It does not copy its entire research pipeline into this documentation branch. Run the referenced commands in a checkout of the pinned implementation, using its documented environment.

| Reference | Relevant behavior |
| --- | --- |
| [src/gkx/data.py](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/blob/e2b1978d48ac1859ccf79903b5a8a407761dc6a6/src/gkx/data.py) | Real WRDS/public-source retrieval, query-keyed raw cache, snapshot creation, and source hashes |
| [src/gkx/__main__.py](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/blob/e2b1978d48ac1859ccf79903b5a8a407761dc6a6/src/gkx/__main__.py) | Explicit `prepare --data real` and `status --data real` entry points |
| [src/gkx/pipeline/__init__.py](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/blob/e2b1978d48ac1859ccf79903b5a8a407761dc6a6/src/gkx/pipeline/__init__.py) | Routes preparation separately from model training |
| [src/settings.py](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/blob/e2b1978d48ac1859ccf79903b5a8a407761dc6a6/src/settings.py) | Committed analysis dates and local data/output locations |
| [dodo.py](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/blob/e2b1978d48ac1859ccf79903b5a8a407761dc6a6/dodo.py) | `prepare` task; the default data mode is `debug` |
| [README.md](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/blob/e2b1978d48ac1859ccf79903b5a8a407761dc6a6/README.md) | Environment instructions and the branch's stated completion status |

The pinned settings use analysis target dates **1957-03 through 2016-12**. Raw queries include earlier history for feature warm-up. Determine actual source coverage from the raw partitions and source records, rather than assuming it equals the analysis interval.

The pinned README reports a completed **synthetic** demonstration and pending historical estimates. This Step 1 record does not import another branch's download-completion claims.

## Sources covered by the existing implementation

| Source | Inputs acquired or accepted |
| --- | --- |
| CRSP on WRDS | CIZ monthly and daily stock observations; equal-weighted daily index data with documented fallback handling |
| Compustat on WRDS | Annual `funda` and quarterly `fundq` statements |
| CRSP-Compustat links on WRDS | `ccmxpf_lnkhist` |
| Amit Goyal's data | Workbook used to construct the eight macro predictors |
| Ken French Data Library | FF3, FF5, and momentum files used by the analysis |
| FRED | CPI and recession data |
| Audited supplied inputs | Optional `monthly.parquet` and `market_daily.parquet`; document their own provenance if used |

Data access remains subject to the corresponding source permissions. Store licensed raw data outside Git.

## Where the files belong

The implementation resolves paths through `DATA_DIR` or an isolated `--root`.

### Team-reported existing location

On 2026-12-05, the team supplied a Midway source-input directory. The exact location is omitted from this public record and should be shared through the authorized team handoff.

This is a filesystem location on Midway, not a web URL. Actual contents, file hashes, coverage, and teammate read access have not yet been checked in this record.

The team also reported that the update is not yet available. Clarify whether this refers to raw inputs, the prepared panel, or model/backtest outputs, and record the actual last available month. This statement does not establish the current files' coverage dates.

| Location | Expected contents |
| --- | --- |
| `<DATA_DIR>/inputs/`, or explicit `--inputs` | Public-source downloads and supplied inputs |
| `<inputs>/wrds/` | Raw yearly Parquet partitions named with source, query digest, and year |
| `<DATA_DIR>/real/<start>_<end>_<signature>/manifest.json` | Real snapshot metadata and hashes |
| Same real snapshot directory | Prepared `panel.parquet`, `monthly.parquet`, `coverage.parquet`, and accounting-calendar audit |

The prepared snapshot also belongs to Step 2. Its existence is useful evidence for Step 1, but Step 1 does not require model training.

## Use existing data first

Ask the person who ran the real preparation for the source-input directory, real snapshot manifest, and authorized access instructions. If these files already exist, inspect and verify them before starting a new retrieval.

In the pinned Jiarui checkout:

```bash
python src/run_gkx.py status --data real --root /path/to/experiment
```

This command reports the configured snapshot location and manifest presence. A `prepared` flag alone is not a file-integrity or coverage audit.

If a new real preparation is actually required, follow the pinned README setup and run:

```bash
python src/run_gkx.py prepare --data real --wrds-user YOUR_WRDS_USERNAME --root /path/to/experiment --inputs /path/to/source_inputs
```

The `prepare` command retrieves inputs **and constructs characteristics**; it spans Steps 1 and 2 and can be expensive. It does not train models. Default/debug runs generate synthetic observations and do not complete the real-data requirement.

## Evidence and handoff record

Fill this table with the actual run's evidence. A file name in the source code is not evidence that the file exists.

| Item | Recorded evidence |
| --- | --- |
| Reference implementation | Pinned Jiarui commit linked above |
| Actual run code commit and environment | Pending |
| Real source-input directory and authorized access | Location supplied by the team; exact path omitted from the public record. Contents and read access pending verification. |
| Real snapshot manifest and manifest hash | Pending |
| Source coverage and raw row-count inventory | Pending |
| Raw/public file-hash verification report | Pending |
| Retrieval/query provenance and substitutions | Pending |
| Next-stage access check and reviewer | Pending |

In the existing manifest, inspect `config.debug`, `source`, `source_files_sha256`, and `WRDS_partitions`. Real evidence must have `config.debug = false`; synthetic evidence is labelled `seeded synthetic stock-months`.

Raw-partition records include query names, years, and hashes. Add raw row counts and retrieval/query details where the existing record does not provide them. The snapshot creation time is not necessarily the retrieval time of every reused raw file.

## Acceptance checks

- [x] The Jiarui source commit and relevant acquisition entry points have been identified.
- [x] Inputs, expected locations, real/debug modes, and handoff requirements have been documented.
- [ ] Required real WRDS and public inputs are present for the agreed scope.
- [ ] The actual run's code/configuration versions and source substitutions are recorded.
- [ ] Source fields, coverage, raw row counts, and retrieval/query provenance have been checked.
- [ ] Actual raw and public files match the manifest hashes; incomplete files are excluded.
- [ ] A teammate can obtain the same inputs using the handoff instructions.
- [ ] A reviewer has checked the evidence and marked this step Done.

## Handoff to Step 2

Provide the verified raw/public source locations, manifest and hashes, coverage/row-count inventory, and access instructions. Continue in [Step 2](../02_construct_validate_features/README.md) for characteristic construction and independent data validation.
