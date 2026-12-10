# Step 7: Prepare the submission

Build and inspect the reviewed PDF, executed data tours and ChartBook from a clean clone. Follow the [README setup](../../README.md#reproduce-the-project), then run:

```bash
uv run --locked --python 3.12 python -m doit review_site
```

| Output | Where to verify |
| --- | --- |
| Reviewed research report | `_output/gkx-reviewed/report.pdf` |
| Data tours and ChartBook | `_output/reviewed-site/index.html` |
| Historical validation | `_output/gkx-reviewed/validation_audit.json` |
| Aggregate source and cost inputs | [Historical publication](../../publication/p12), [monthly handoff manifest](../../publication/p12/transaction_cost_inputs/manifest.json) |

## Publication and submission checks

- [x] The reviewed PDF and ChartBook build succeeded in the [recorded Actions run](https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020/actions/runs/48614596577).
- [ ] A repository admin selects GitHub Actions under **Settings → Pages**. Rerun [Publish historical ChartBook](../../.github/workflows/publish_chartbook.yml) on `main` and open the public site.
- [ ] Confirm the presentation arrangements and submission with the team. The course grades the state of `main` 24 hours before the scheduled meeting. Follow the [course rubric](https://finm-32800.github.io/FinalProject/final_project_rubric.html) for the final handoff.

See the [project status](../../PROJECT_STATUS.md) for the evidence across all seven steps.
