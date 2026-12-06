"""Lightweight orchestration only; numerical work always runs inside srun."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.direct_runs import CPU_MODELS, GPU_MODELS, execute_stage, run_lanes, validate_plan, write_immutable
from gkx.slurm_submission import submission_lock, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan = validate_plan(args.plan, ROOT)
    locks = ROOT/"_output/direct_controller_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks/f"{plan['semantic_key']}.lock"):
        input_result = execute_stage(args.plan, ROOT, "inputs", "inputs", resume=args.resume)
        cases, specs = {}, {}
        for kind, models in [("cpu", CPU_MODELS), ("gpu", GPU_MODELS)]:
            values = [{"year": year, "model": model} for year in plan["years"] for model in models]
            path = args.plan.parent/f"{kind}_cases.json"
            write_immutable(path, {"source_origin": "original_wrds_rebuild", "pilot_only": plan["pilot_only"],
                "inputs_job_id": input_result["slurm_job_id"], "gpu_probe_job_id": plan["gpu_probe_job_id"],
                "panel_report": plan["panel_report"], "protocol_file": plan["protocol_file"],
                "protocol_sha256": plan["protocol_file_sha256"], "cases": values})
            specs[kind] = path
            cases[kind] = [{"case_id": i, **value} for i, value in enumerate(values)]

        def execute(kind, value):
            case = {key: value[key] for key in ["year", "model"]}
            return execute_stage(args.plan, ROOT, kind, f"{kind}_{value['case_id']:04d}", case=case,
                                  run_set=specs[kind], case_id=value["case_id"], resume=args.resume)

        results, errors = run_lanes(cases, execute)
        report = {"complete": not errors and len(results) == sum(len(values) for values in cases.values()),
                  "created_utc": datetime.now(timezone.utc).isoformat(), "completed_model_cases": len(results),
                  "expected_model_cases": sum(len(values) for values in cases.values()), "errors": errors,
                  "panel_identity": plan["panel_identity"], "inputs_job_id": input_result["slurm_job_id"]}
        path = args.plan.parent/f"controller_end_{uuid.uuid4().hex}.json"
        write_new(path, report)
        print(f"DIRECT_CONTROLLER_FINISHED: {path}; complete={report['complete']}", flush=True)
        if errors:
            for error in errors:
                print(error, flush=True)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
