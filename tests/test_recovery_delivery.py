"""Git delivery must preserve installed/live files and prevent duplicate starts."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import pytest

import recovery_v3 as delivery


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def fixture(root):
    legacy = write(root/"src/legacy.py", "original frozen source\n")
    package = root/"runtime/recovery_v3"
    files = {"scripts/installed.py": "installed runtime\n", "scripts/new.py": "new helper\n"}
    for name, text in files.items():
        write(package/"files"/name, text)
    manifest = {"format": 1, "legacy_sha256": {"src/legacy.py": delivery.digest(legacy)},
                "files_sha256": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}}
    write(package/"manifest.json", json.dumps(manifest))
    return manifest


def test_existing_source_retained_and_missing_installation_is_idempotent(tmp_path):
    fixture(tmp_path)
    installed = write(tmp_path/"scripts/installed.py", "installed runtime\n")
    before = installed.read_bytes()
    delivery.install_missing(tmp_path)
    assert installed.read_bytes() == before
    assert (tmp_path/"scripts/new.py").read_text() == "new helper\n"
    assert delivery.inspect_install(tmp_path)[1] == []
    delivery.install_missing(tmp_path)
    assert installed.read_bytes() == before


def test_runtime_conflict_stops_before_writing_any_missing_file(tmp_path):
    fixture(tmp_path)
    existing = write(tmp_path/"scripts/new.py", "local source must survive\n")
    with pytest.raises(ValueError, match="no file overwritten"):
        delivery.install_missing(tmp_path)
    assert existing.read_text() == "local source must survive\n"
    assert not (tmp_path/"scripts/installed.py").exists()


def test_frozen_source_or_payload_change_is_rejected(tmp_path):
    fixture(tmp_path)
    write(tmp_path/"runtime/recovery_v3/files/scripts/new.py", "tampered payload\n")
    with pytest.raises(ValueError, match="payload differs"):
        delivery.install_missing(tmp_path)
    assert not (tmp_path/"scripts/installed.py").exists()
    write(tmp_path/"src/legacy.py", "changed frozen source\n")
    with pytest.raises(ValueError, match="frozen source differs"):
        delivery.install_missing(tmp_path)


def test_package_path_cannot_escape_project(tmp_path):
    manifest = fixture(tmp_path)
    manifest["files_sha256"]["../outside.py"] = "fixture"
    write(tmp_path/"runtime/recovery_v3/manifest.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="outside the project"):
        delivery.install_missing(tmp_path)
    assert not (tmp_path/"scripts/installed.py").exists()


def test_resource_precheck_failure_never_starts_controllers(tmp_path):
    plan = write(tmp_path/"plan.json", "{}")
    write(tmp_path/"scripts/rescue_neural_history.py", "fixture")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert "--start" not in command
        if command[0] == "sbatch":
            return SimpleNamespace(returncode=1, stdout="", stderr="fixture runtime rejected")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "ready", "targets": [],
            "cpu_jobs": 32, "global_cpu_jobs": 80}), stderr="")
    with patch.object(delivery.importlib, "import_module", return_value=SimpleNamespace(validate_plan=lambda _: {})), \
         patch.object(sys, "path", sys.path.copy()):
        with pytest.raises(RuntimeError, match="no recovery controllers started"):
            delivery.start_recovery(tmp_path, plan, run=run)
    assert calls[-1][0] == "sbatch"


def test_repeated_start_reuses_recorded_neural_intent(tmp_path, capsys):
    plan = write(tmp_path/"plan.json", "{}")
    script = write(tmp_path/"scripts/rescue_neural_history.py", "fixture")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] in {"sbatch", "tmux"}:
            return SimpleNamespace(returncode=0, stdout="precheck fixture", stderr="")
        neural = Path(command[1]).name == "rescue_neural_history.py"
        directory = tmp_path/("_output/neural_rescue/fixture" if neural else "_output/cpu_supplement/fixture")
        spec = directory/"spec.json"
        value = {"status": "ready", "targets": [{"year": 1990, "model": "NN5"}], "cpu_jobs": 32, "global_cpu_jobs": 80}
        if "--start" in command:
            write(spec, json.dumps({"main_plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
                                   "script_sha256": delivery.digest(script)}))
            value = {"status": "launch_requested", "session": "fixture_neural" if neural else "fixture_cpu", "spec": str(spec)}
            write(directory/"launch_intent.json", json.dumps(value))
            write(directory/"latest.json", json.dumps({"active": [{"year": 1990, "model": "NN5"}]}))
        return SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr="")
    with patch.object(delivery.importlib, "import_module", return_value=SimpleNamespace(validate_plan=lambda _: {})), \
         patch.object(sys, "path", sys.path.copy()):
        for _ in range(2):
            delivery.start_recovery(tmp_path, plan, run=run, sleep=lambda _: pytest.fail("No wait expected"))
    starts = [command for command in calls if "--start" in command and Path(command[1]).name == "rescue_neural_history.py"]
    assert len(starts) == 1
    assert capsys.readouterr().out.count("RECOVERY_V3_STARTED") == 2
