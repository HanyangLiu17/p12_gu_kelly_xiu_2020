"""Run one reviewed annual-model case from an immutable private run-set."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.artifacts import file_sha256, signature
from gkx.model_runs import run_annual
from gkx.slurm_submission import submission_lock


def run_case(run_set, case_id):
    spec = json.loads(Path(run_set).read_text(encoding="utf-8"))
    if not 0 <= case_id < len(spec["cases"]):
        raise ValueError("Annual case is outside this run-set.")
    case = spec["cases"][case_id]
    if file_sha256(spec["protocol_file"]) != spec["protocol_sha256"]:
        raise ValueError("Estimation protocol changed after this run-set was scheduled.")
    stage = json.loads((ROOT / f"_output/training_inputs/job-{spec['inputs_job_id']}.json").read_text(encoding="utf-8"))
    if not stage.get("complete"):
        raise ValueError("Shared training inputs have not completed.")
    if Path(stage["panel_report"]).resolve() != Path(spec["panel_report"]).resolve():
        raise ValueError("Run-set and shared inputs refer to different panel reports.")
    if case["model"].startswith("NN"):
        reports = []
        for path in (ROOT / "_output/neural_probe").glob(f"probe_{spec['gpu_probe_job_id']}_*.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("cuda_verified") and value.get("python_executable") == sys.executable:
                reports.append(value)
        if len(reports) != 1:
            raise ValueError("Actual CUDA/checkpoint verification for this exact environment has not passed.")
    locks = ROOT/"_output/model_case_locks"
    locks.mkdir(parents=True, exist_ok=True)
    key = signature({"panel_report_sha256": file_sha256(stage["panel_report"]), "protocol_sha256": spec["protocol_sha256"], **case})
    with submission_lock(locks/f"{key}.lock"):
        return run_annual(stage["panel_report"], stage["inputs_report"], case["year"], case["model"], spec["protocol_file"],
                          ROOT / "_output/annual_models", threads=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                          device="cuda" if case["model"].startswith("NN") else "cpu", progress=lambda message: print(message, flush=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-set", type=Path, required=True)
    parser.add_argument("--case", type=int)
    args = parser.parse_args()
    case_id = args.case if args.case is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    return run_case(args.run_set, case_id)


if __name__ == "__main__":
    main()
