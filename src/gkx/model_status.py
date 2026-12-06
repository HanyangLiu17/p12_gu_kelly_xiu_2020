"""Small read-only progress snapshots; completion is not a reported result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


MODEL_FILES = ["model_runs.py", "annual_models.py", "nonlinear_models.py", "linear_models.py", "spline_design.py",
               "industry_design.py", "training_inputs.py", "splits.py"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def code_hashes(root):
    return {name: hashlib.sha256((Path(root)/"src/gkx"/name).read_bytes()).hexdigest() for name in MODEL_FILES}


def read_progress(root, inputs_job):
    """Count matching receipts without rereading every large model/input file.

    The final evaluator separately verifies all artifact hashes. Old receipts
    from another panel, protocol or implementation cannot count as current.
    """
    root = Path(root)
    candidates = [path.parent for path in (root/"_output/model_scheduling").glob("*/inputs_submitted.json")
                  if str(read_json(path).get("job_id")) == str(inputs_job)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one run-set for inputs job {inputs_job}; found {len(candidates)}.")
    directory = candidates[0]
    specs = {stage: read_json(directory/f"{stage}_cases.json") for stage in ["cpu", "gpu"]
             if (directory/f"{stage}_cases.json").exists()}
    if not specs:
        raise ValueError(f"No model cases were recorded; inspect {directory} before further submission.")
    spec = next(iter(specs.values()))
    panel = read_json(spec["panel_report"])
    code = code_hashes(root)
    jobs = {stage: str(read_json(directory/f"{stage}_submitted.json")["job_id"])
            for stage in specs if (directory/f"{stage}_submitted.json").exists()}
    rows = []
    for stage, value in specs.items():
        if value["panel_report"] != spec["panel_report"] or value["protocol_sha256"] != spec["protocol_sha256"]:
            raise ValueError("The CPU and GPU run-sets refer to different research inputs.")
        for case_id, case in enumerate(value["cases"]):
            model, year = case["model"], case["year"]
            slug = model.replace("+", "p").replace("-", "_")
            matches = []
            for path in (root/f"_output/annual_models/{slug}/{year}").glob("*/complete_*.json"):
                report = read_json(path)
                identity = report.get("identity", {})
                if (report.get("complete") and report.get("formal_run")
                        and report.get("source_origin") == "original_wrds_rebuild"
                        and identity.get("model") == model and identity.get("year") == year
                        and identity.get("panel_identity") == panel["identity_sha256"]
                        and identity.get("protocol_sha256") == spec["protocol_sha256"]
                        and identity.get("code") == code):
                    for name in [report["checkpoint_file"], report["forecast_file"]]:
                        if Path(name).name != name or not (path.parent/name).is_file():
                            raise ValueError(f"Completion receipt has a missing/invalid artifact: {path}")
                    matches.append((path, report))
            if len(matches) > 1:
                raise ValueError(f"Multiple current completion receipts for {year} {model}; review before evaluation.")
            rows.append({**case, "stage": stage, "case_id": case_id, "complete": bool(matches),
                         "seconds": matches[0][1].get("seconds") if matches else None,
                         "log": str(directory/f"{stage}-{jobs[stage]}_{case_id}.log") if stage in jobs else None})
    receipt = root/f"_output/training_inputs/job-{inputs_job}.json"
    inputs = read_json(receipt) if receipt.exists() else {}
    probe_job = str(spec["gpu_probe_job_id"])
    probes = [read_json(path) for path in (root/"_output/neural_probe").glob(f"probe_{probe_job}_*.json")]
    return {"directory": str(directory), "submission_complete": (directory/"submitted.json").exists(),
            "inputs_job_id": str(inputs_job), "array_jobs": jobs,
            "pilot_only": spec["pilot_only"], "inputs_complete": bool(inputs.get("complete")),
            "formation_audit": inputs.get("formation_audit"), "gpu_probe_job_id": probe_job,
            "gpu_verified_receipt_present": any(item.get("cuda_verified") for item in probes),
            "completed_cases": sum(row["complete"] for row in rows), "total_cases": len(rows), "cases": rows,
            "final_artifact_hashes_verified": False}
