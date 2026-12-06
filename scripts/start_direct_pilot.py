"""Start a persistent, bounded srun controller after batch spooling failed."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.artifacts import file_sha256, signature
from gkx.direct_runs import CPU_MODELS, GPU_MODELS, RESOURCES, write_immutable
from gkx.model_status import MODEL_FILES, code_hashes
from gkx.slurm_submission import audit_recovery, read_json, submission_lock, write_new
from gkx.training_inputs import PanelSnapshot

FROZEN_FILES = [*["src/gkx/"+name for name in MODEL_FILES], "src/gkx/direct_runs.py", "src/gkx/slurm_submission.py",
                "src/gkx/formation_audit.py", "src/gkx/formation_policy.py", "scripts/train_annual.py",
                "scripts/direct_worker.py", "scripts/run_direct_controller.py", "scripts/prepare_training_inputs.py"]


def unique(paths, predicate, description):
    matches = [(path, value) for path in paths for value in [read_json(path)] if predicate(value)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {description}; found {len(matches)}.")
    return matches[0]


def require_completed_pilot(panel, protocol_sha, codes):
    for model in [*CPU_MODELS, *GPU_MODELS]:
        slug = model.replace("+", "p").replace("-", "_")
        matches = []
        for path in (ROOT/f"_output/annual_models/{slug}/1987").glob("*/complete_*.json"):
            value = read_json(path)
            identity = value.get("identity", {})
            if (value.get("complete") and value.get("formal_run") and value.get("source_origin") == "original_wrds_rebuild"
                    and identity.get("model") == model and identity.get("year") == 1987 and identity.get("panel_identity") == panel.cache.key
                    and identity.get("protocol_sha256") == protocol_sha and identity.get("code") == codes):
                matches.append((path, value))
        if len(matches) != 1:
            raise ValueError(f"Complete and review the first-year {model} fit before full-history expansion.")
        path, report = matches[0]
        for name, expected in report["files_sha256"].items():
            if Path(name).name != name or file_sha256(path.parent/name) != expected:
                raise ValueError("A completed first-year artifact changed.")


def check_batch_attempts(panel_path, panel_job, directory, allow_completed_pilot=False):
    """An earlier uncertain batch request must not race the direct controller."""
    for path in (ROOT/"_output/model_scheduling").glob("*/inputs_started.json"):
        started = read_json(path)
        command = started["command"]
        if "--panel-report" not in command:
            continue
        source = Path(command[command.index("--panel-report")+1])
        if source.resolve() != Path(panel_path).resolve():
            continue
        if (path.parent/"inputs_submitted.json").exists():
            if allow_completed_pilot:
                ids = [str(read_json(receipt)["job_id"]) for receipt in path.parent.glob("*_submitted.json")]
                queue = subprocess.run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i|%T"], capture_output=True, text=True)
                if not queue.stdout.strip() and (queue.returncode == 0 or "invalid job id" in queue.stderr.lower()):
                    continue
            raise ValueError(f"This panel already has a batch input receipt; reconcile it before switching mode: {path.parent}")
        evidence = audit_recovery(path.parent, "inputs", command, started, ROOT, "p12-model-inputs", panel_job)
        write_new(directory/f"batch_migration_{uuid.uuid4().hex}.json", evidence)
        if not evidence["clear_to_retry"]:
            print(json.dumps({key: evidence[key] for key in ["matching_jobs", "issues"]}, indent=2), flush=True)
            raise RuntimeError("An older batch attempt is not fully reconciled; no direct run started.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-job", required=True)
    parser.add_argument("--full-history", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume after reviewing a failed direct attempt; retain its files.")
    args = parser.parse_args()
    if os.name != "posix" or not args.panel_job.isdigit():
        parser.error("Run on Midway with the numeric completed panel job ID.")
    if not shutil.which("tmux") or not shutil.which("srun"):
        raise RuntimeError("Both tmux and srun must be available before starting a persistent run.")
    panel_path, _ = unique((ROOT/"_data/panel_prepared").glob("*/panel_complete_*.json"),
                           lambda value: str(value.get("slurm_job_id")) == args.panel_job and value.get("ready_for_model_fitting"), "ready panel")
    panel = PanelSnapshot(panel_path)
    audit = read_json(panel.report["formation_audit_report"])
    if not audit.get("passed") or audit.get("panel_identity") != panel.cache.key:
        raise ValueError("Require a passed final formation audit for this panel.")
    requirements = {name: file_sha256(ROOT/name) for name in ["requirements-neural-core.txt", "requirements-neural-gpu.txt"]}
    environment_path, environment = unique((ROOT/"_data/environments").glob("gpu_*/complete.json"),
        lambda value: value.get("complete") and value.get("requirements_sha256") == requirements, "matching completed GPU environment")
    _, probe = unique((ROOT/"_output/neural_probe").glob("probe_*.json"),
        lambda value: value.get("cuda_verified") and value.get("portable_checkpoint_verified")
        and value.get("python_executable") == environment["python_executable"], "actual CUDA/checkpoint probe")
    protocol = ROOT/"config/estimation_protocol.json"
    codes = code_hashes(ROOT)
    if args.full_history:
        require_completed_pilot(panel, file_sha256(protocol), codes)
    years = list(range(1987, int(panel.report["last_target_month"][:4])+1)) if args.full_history else [1987]
    semantic = signature({"panel": panel.cache.key, "protocol": file_sha256(protocol)})
    identity = {"panel_identity": panel.cache.key, "years": years, "protocol_sha256": file_sha256(protocol),
                "resources": RESOURCES, "concurrency": {"cpu": 2, "gpu": 1}, "model_code": codes,
                "frozen_code": {name: file_sha256(ROOT/name) for name in FROZEN_FILES},
                "gpu_environment_sha256": file_sha256(environment_path), "cpu_python": sys.executable}
    key = signature(identity)
    directory = ROOT/"_output/direct_runs"/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    plan = {**identity, "identity_sha256": key, "source_origin": "original_wrds_rebuild", "semantic_key": semantic,
            "project_root": str(ROOT), "panel_report": str(panel_path), "panel_report_sha256": file_sha256(panel_path),
            "protocol_file": str(protocol), "protocol_file_sha256": file_sha256(protocol),
            "gpu_environment_report": str(environment_path), "gpu_environment_report_sha256": file_sha256(environment_path),
            "gpu_python": environment["python_executable"], "gpu_probe_job_id": probe["slurm_job_id"],
            "pilot_only": not args.full_history, "session": "p12d_"+key[:16]}
    plan_path = directory/"plan.json"
    write_immutable(plan_path, plan)
    lock_dir = ROOT/"_output/direct_launch_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with submission_lock(lock_dir/f"{semantic}.lock"):
        session = subprocess.run(["tmux", "has-session", "-t", "="+plan["session"]], capture_output=True, text=True)
        if session.returncode == 0:
            print(f"DIRECT_SESSION_ALREADY_RUNNING: {plan['session']}; plan={plan_path}", flush=True)
            return
        controllers = ROOT/"_output/direct_controller_locks"
        controllers.mkdir(parents=True, exist_ok=True)
        # A different code revision may not start another controller for this data/protocol.
        with submission_lock(controllers/f"{semantic}.lock"):
            pass
        check_batch_attempts(panel_path, args.panel_job, directory, allow_completed_pilot=args.full_history)
        log = directory/f"controller_{uuid.uuid4().hex}.log"
        with log.open("xb"):
            pass
        command = [sys.executable, "-u", str(ROOT/"scripts/run_direct_controller.py"), "--plan", str(plan_path)]
        if args.resume:
            command.append("--resume")
        body = "set -e\nmodule load python\nexec "+shlex.join(command)
        shell_command = "exec /bin/bash -l -c "+shlex.quote(body)+" >> "+shlex.quote(str(log))+" 2>&1"
        started = subprocess.run(["tmux", "new-session", "-d", "-s", plan["session"], "-c", str(ROOT), shell_command],
                                 capture_output=True, text=True)
        if started.returncode:
            raise RuntimeError("tmux could not start the controller: "+started.stderr.strip())
        receipt = {"created_utc": datetime.now(timezone.utc).isoformat(), "session": plan["session"], "plan": str(plan_path),
                   "controller_log": str(log), "panel_job_id": args.panel_job, "years": years,
                   "expected_model_cases": 13*len(years), "ssh_may_disconnect": True,
                   "resource_concurrency": {"cpu": 2, "gpu": 1}, "resume_requested": args.resume}
        write_new(directory/f"launch_{uuid.uuid4().hex}.json", receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        print("DIRECT_CONTROLLER_STARTED: background session created; model completion is checked separately.", flush=True)


if __name__ == "__main__":
    main()
