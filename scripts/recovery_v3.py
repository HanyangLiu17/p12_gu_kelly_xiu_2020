"""Git-delivered Recovery v3; verify existing sources and add only missing files."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT/"_output/accelerated_history/e782906c10903b3d9437b3b3/plan.json"


def source_bytes(path):
    data = Path(path).read_bytes()
    return data.replace(b"\r\n", b"\n") if os.name == "nt" else data


def digest(path):
    return hashlib.sha256(source_bytes(path)).hexdigest()


def inside(root, name):
    path = root/name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Recovery source path is outside the project: "+name)
    return path


def inspect_install(root=ROOT):
    root = Path(root)
    package = root/"runtime/recovery_v3"
    manifest = json.loads((package/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != 1:
        raise ValueError("Unknown recovery package format.")
    missing = []
    # Validate the entire payload and all existing files before writing anything.
    for name, expected in manifest["legacy_sha256"].items():
        path = inside(root, name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError("Existing frozen source differs: "+name+"; no runtime file installed.")
    for name, expected in manifest["files_sha256"].items():
        source = inside(package/"files", name)
        target = inside(root, name)
        if not source.is_file() or digest(source) != expected:
            raise ValueError("Versioned recovery payload differs: "+name)
        if target.exists():
            if not target.is_file() or digest(target) != expected:
                raise ValueError("Existing runtime source differs: "+name+"; no file overwritten.")
        else:
            missing.append((name, source, target))
    return manifest, missing


def install_missing(root=ROOT):
    manifest, missing = inspect_install(root)
    for name, source, target in missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also protects against another login host installing.
        try:
            with target.open("xb") as stream:
                stream.write(source_bytes(source))
        except FileExistsError:
            if digest(target) != manifest["files_sha256"][name]:
                raise ValueError("Concurrent recovery installation differs: "+name)
    print(f"RECOVERY_V3_INSTALLED: {len(missing)} missing files added; existing source files retained.", flush=True)
    return manifest


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cli(root, script, *args, run=subprocess.run):
    result = run([sys.executable, str(root/script), *map(str, args)], cwd=root, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        raise RuntimeError("Cannot read controller receipt; inspect before retrying:\n"+result.stdout+result.stderr)


def recorded_neural_launch(root, plan_path):
    existing = []
    plan_sha = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
    script_sha = digest(root/"scripts/rescue_neural_history.py")
    for path in (root/"_output/neural_rescue").glob("*/spec.json"):
        value = read_json(path)
        if value.get("main_plan_sha256") == plan_sha and value.get("script_sha256") == script_sha:
            intent = path.parent/"launch_intent.json"
            if intent.exists():
                existing.append(read_json(intent))
    if len(existing) > 1:
        raise ValueError("Several recorded neural recovery launches require review.")
    return existing[0] if existing else None


def resource_checks(root, run=subprocess.run):
    for lane, partition, cores, memory, duration in [("cpu", "caslake", 8, "64G", "18:00:00"),
                                                     ("gpu", "gpu", 4, "64G", "08:00:00")]:
        command = ["sbatch", "--test-only", "--account=finm32800", "--partition="+partition,
                   "--nodes=1", "--ntasks=1", "--cpus-per-task="+str(cores), "--mem="+memory,
                   "--time="+duration, "--wrap=true"]
        if lane == "gpu":
            command.append("--gres=gpu:1")
        result = run(command, cwd=root, capture_output=True, text=True, timeout=60)
        print("RESOURCE_CHECK "+lane+": "+(result.stdout+result.stderr).strip(), flush=True)
        if result.returncode:
            raise RuntimeError("Resource precheck failed; no recovery controllers started.")


def start_recovery(root, plan_path, *, run=subprocess.run, sleep=time.sleep, monotonic=time.monotonic):
    root, plan_path = Path(root), Path(plan_path)
    if not plan_path.is_file():
        raise ValueError("The existing full-history plan was not found: "+str(plan_path))
    sys.path[:0] = [str(root/"src"), str(root/"scripts")]
    history = importlib.import_module("accelerate_history")
    history.validate_plan(plan_path)
    previous = recorded_neural_launch(root, plan_path)
    neural = ({"status": "already_recorded", "intent": previous} if previous else
              cli(root, "scripts/rescue_neural_history.py", "--plan", plan_path, run=run))
    cpu = cli(root, "scripts/supplement_cpu_history.py", "--plan", plan_path, run=run)
    print("RECOVERY_PLAN: "+json.dumps({"neural_cases": neural.get("targets", []),
          "cpu_extra": cpu.get("cpu_jobs"), "cpu_global_cap": cpu.get("global_cpu_jobs")}), flush=True)
    resource_checks(root, run)
    if neural.get("status") not in {"already_recorded", "nothing_to_rescue"}:
        neural = cli(root, "scripts/rescue_neural_history.py", "--plan", plan_path, "--start", run=run)
    cpu = cli(root, "scripts/supplement_cpu_history.py", "--plan", plan_path, "--start", run=run)
    print("RECOVERY_START_REQUESTS: "+json.dumps({"neural": neural, "cpu": cpu}), flush=True)
    checks, end = {}, monotonic()+20
    while True:
        for label, value in [("neural", neural), ("cpu", cpu)]:
            if value.get("status") == "nothing_to_rescue":
                checks[label] = True
                continue
            receipt = value.get("intent", value)
            session = receipt.get("session")
            spec = Path(receipt.get("spec", ""))
            latest = spec.parent/"latest.json"
            state = {}
            if latest.is_file():
                try:
                    state = read_json(latest)
                except json.JSONDecodeError:
                    pass
            live = False
            if session:
                result = run(["tmux", "has-session", "-t", "="+session], cwd=root,
                             capture_output=True, text=True, timeout=5)
                live = result.returncode == 0
            checks[label] = live and bool(state) and not state.get("error") and not state.get("stopped_same_failure")
        if all(checks.values()) or monotonic() >= end:
            break
        sleep(1)
    print("RECOVERY_V3_STARTED" if all(checks.values()) else "RECOVERY_CHECK_REQUIRED", flush=True)
    print(json.dumps({"checks": checks, "neural": neural, "cpu": cpu,
        "progress_command": '"$HOME/.venvs/p12/bin/python" scripts/recovery_v3.py --status',
        "note": "Controller startup does not prove allocation or successful empirical GPU pilots."}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Read-only package and source compatibility check (default).")
    mode.add_argument("--install-only", action="store_true", help="Add missing source files without submitting jobs.")
    mode.add_argument("--start", action="store_true", help="Install missing helpers and request bounded recovery controllers.")
    mode.add_argument("--status", action="store_true", help="Read combined model-year progress.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    args = parser.parse_args()
    try:
        if not any([args.install_only, args.start, args.status]):
            manifest, missing = inspect_install()
            print(json.dumps({"status": "RECOVERY_V3_READY", "files": len(manifest["files_sha256"]),
                              "missing_files": [name for name, _, _ in missing], "jobs_submitted": False}, indent=2))
            return
        if os.name == "posix":
            os.umask(0o077)
        install_missing()
        if args.install_only:
            return
        if args.status:
            result = subprocess.run([sys.executable, str(ROOT/"scripts/show_recovery_progress.py"), "--plan", str(args.plan)], cwd=ROOT)
            raise SystemExit(result.returncode)
        if os.name != "posix":
            raise ValueError("Start recovery from the existing Midway login terminal.")
        start_recovery(ROOT, args.plan)
    except (ValueError, RuntimeError, OSError) as error:
        print("RECOVERY_CHECK_REQUIRED: "+str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
