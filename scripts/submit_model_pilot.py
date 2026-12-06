"""Schedule the full first test year for all 13 models, then inspect resources.

Uses full paper-range tuning and ten neural members; this is not a reduced-grid
smoke test. Partial-year progress must not be labeled a completed replication.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.artifacts import file_sha256, signature

CPU_MODELS = ["OLS-3+H", "PLS", "PCR", "ENet+H", "OLS+H", "GLM+H", "RF", "GBRT+H"]
GPU_MODELS = ["NN1", "NN2", "NN3", "NN4", "NN5"]


def one_matching(paths, predicate, description):
    matches = [(path, value) for path in paths
               for value in [json.loads(path.read_text(encoding="utf-8"))] if predicate(value)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {description}; found {len(matches)}.")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-job", required=True)
    parser.add_argument("--full-history", action="store_true", help="Use only after the first full-grid year is validated.")
    args = parser.parse_args()
    panel_path, panel = one_matching((ROOT / "_data/panel_prepared").glob("*/panel_complete_*.json"),
        lambda r: str(r.get("slurm_job_id")) == args.panel_job and r.get("ready_for_model_fitting"), "ready panel for the specified job")
    expected = {name: file_sha256(ROOT/name) for name in ["requirements-neural-core.txt", "requirements-neural-gpu.txt"]}
    environment_path, environment = one_matching((ROOT / "_data/environments").glob("gpu_*/complete.json"),
        lambda r: r.get("complete") and r.get("requirements_sha256") == expected, "completed matching GPU environment")
    subprocess.run([environment["python_executable"], "-c",
                    "import torch; torch.set_num_threads(1); p=torch.nn.Parameter(torch.ones(1)); "
                    "o=torch.optim.Adam([p]); p.square().sum().backward(); o.step(); "
                    "assert torch.isfinite(p).all(); print('CPU optimizer software check passed.')"], check=True)
    _, probe = one_matching((ROOT / "_output/neural_probe").glob("submission_*.json"),
        lambda r: r.get("environment_report") == str(environment_path), "GPU verification submission")
    # A failed/missing GPU check must be resolved before scheduling neural work.
    verified_probes = list((ROOT / "_output/neural_probe").glob(f"probe_{probe['job_id']}_*.json"))
    if not verified_probes:
        queue = subprocess.run(["squeue", "-h", "-j", probe["job_id"], "-o", "%T"], capture_output=True, text=True)
        if queue.returncode or not queue.stdout.strip():
            raise RuntimeError(f"GPU check has no completed report and is not queued; inspect {probe['log']}.")
        print(f"GPU verification is queued/running: {probe['job_id']}", flush=True)
    else:
        one_matching(verified_probes, lambda r: r.get("cuda_verified") and
                     r.get("python_executable") == environment["python_executable"], "successful CUDA verification")
    years = list(range(1987, int(panel["last_target_month"][:4])+1)) if args.full_history else [1987]
    protocol = ROOT / "config/estimation_protocol.json"
    if args.full_history:
        found = set()
        for path in (ROOT / "_output/annual_models").glob("*/1987/*/complete_*.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            identity = value.get("identity", {})
            if (value.get("complete") and value.get("formal_run")
                    and identity.get("panel_identity") == panel["identity_sha256"]
                    and identity.get("protocol_sha256") == file_sha256(protocol)):
                found.add(identity.get("model"))
        missing = sorted(set(CPU_MODELS+GPU_MODELS)-found)
        if missing:
            raise RuntimeError(f"Complete the first-year full-grid fits before all years. Missing models: {missing}")
    identity = {"panel_identity": panel["identity_sha256"], "years": years, "protocol_sha256": file_sha256(protocol),
                "environment_report_sha256": file_sha256(environment_path),
                "staging_code": {"formation_audit.py": file_sha256(ROOT / "src/gkx/formation_audit.py"),
                                 "prepare_training_inputs.py": file_sha256(ROOT / "scripts/prepare_training_inputs.py")},
                "code": {name: file_sha256(ROOT / "src/gkx" / name) for name in
                         ["annual_models.py", "model_runs.py", "training_inputs.py", "linear_models.py", "nonlinear_models.py", "spline_design.py"]}}
    directory = ROOT / "_output/model_scheduling" / signature(identity)[:24]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"submitted.json").exists():
        print("This exact run-set was already submitted; no duplicate jobs created.", flush=True)
        print((directory/"submitted.json").read_text(encoding="utf-8"), flush=True)
        return

    def submit(stage, command):
        completed = directory/f"{stage}_submitted.json"
        started = directory/f"{stage}_started.json"
        if completed.exists():
            return json.loads(completed.read_text(encoding="utf-8"))["job_id"]
        if started.exists():
            raise RuntimeError(f"An interrupted {stage} submission requires review before retrying; no task resubmitted.")
        subprocess.run([command[0], "--test-only", *command[1:]], cwd=ROOT, check=True)
        with started.open("x", encoding="utf-8") as stream:
            json.dump({"command": command, "created_utc": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
        result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
        job = result.stdout.strip().split(";", 1)[0]
        if not job.isdigit():
            raise ValueError(f"Unexpected Slurm response: {result.stdout}")
        with completed.open("x", encoding="utf-8") as stream:
            json.dump({"job_id": job, "stage": stage}, stream, indent=2)
        print(f"Submitted {stage}: {job}", flush=True)
        return job

    inputs = submit("inputs", ["sbatch", "--parsable", f"--chdir={ROOT}", f"--output={directory}/inputs-%j.log",
                                str(ROOT / "hpc/training_inputs.sbatch"), "--panel-report", str(panel_path)])
    jobs, specs = {}, {}
    for stage, models, concurrency in [("cpu", CPU_MODELS, 2), ("gpu", GPU_MODELS, 1)]:
        spec_path = directory/f"{stage}_cases.json"
        if not spec_path.exists():
            spec = {"source_origin": "original_wrds_rebuild", "pilot_only": not args.full_history,
                    "inputs_job_id": inputs, "gpu_probe_job_id": probe["job_id"], "panel_report": str(panel_path),
                    "protocol_file": str(protocol), "protocol_sha256": file_sha256(protocol),
                    "cases": [{"year": year, "model": model} for year in years for model in models]}
            with spec_path.open("x", encoding="utf-8") as stream:
                json.dump(spec, stream, indent=2)
        else:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        dependency = f"afterok:{inputs}"+(f":{probe['job_id']}" if stage == "gpu" and not verified_probes else "")
        command = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--array=0-{len(spec['cases'])-1}%{concurrency}",
                   f"--dependency={dependency}", f"--output={directory}/{stage}-%A_%a.log",
                   str(ROOT / f"hpc/annual_{stage}.sbatch"), str(spec_path)]
        if stage == "gpu":
            command.append(environment["python_executable"])
        jobs[stage], specs[stage] = submit(stage, command), str(spec_path)
    report = {"submitted": True, "pilot_only": not args.full_history, "years": years,
              "inputs_job_id": inputs, "cpu_array_job_id": jobs["cpu"], "gpu_array_job_id": jobs["gpu"],
              "gpu_probe_job_id": probe["job_id"], "run_sets": specs, "directory": str(directory), "identity": identity}
    with (directory/"submitted.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    print("First-year/full-history model completion must be checked before reporting tables.", flush=True)


if __name__ == "__main__":
    main()
