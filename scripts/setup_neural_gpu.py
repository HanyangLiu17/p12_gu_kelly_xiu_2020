"""Prepare a separate CUDA environment on an Internet-connected login node.

Retain existing environments, including unsuccessful attempts. Reuse only a
completed matching environment. Submit one short allocated-hardware fixture
check; no empirical model or research data enters that check.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
CHECK = ("import json,sys,importlib.metadata,numpy,pandas,scipy,sklearn,pyarrow,torch; "
         "torch.from_numpy(numpy.ones((2,2),dtype='float32')); "
         "print(json.dumps(dict(python=sys.version.split()[0],pip=importlib.metadata.version('pip'),torch=torch.__version__,cuda=torch.version.cuda,"
         "numpy=numpy.__version__,pandas=pandas.__version__,scipy=scipy.__version__,"
         "sklearn=sklearn.__version__,pyarrow=pyarrow.__version__)))")


def bootstrap_empty_environment(directory, log_stream=None):
    """Install modern pip into a new pipless environment, without an uninstall.

    The base environment's old pip only downloads the unambiguous 'pip' package
    into the empty target. All dependency resolution then uses pip 25.3, whose
    metadata-name handling accepts the CUDA index's typing_extensions/Jinja2.
    """
    directory = Path(directory)
    if any(directory.iterdir()):
        raise ValueError("Bootstrap requires a new empty environment directory.")
    output = {"stdout": log_stream, "stderr": subprocess.STDOUT if log_stream is not None else None}
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(directory)], check=True, **output)
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = Path(subprocess.check_output([str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
    if not site.resolve().is_relative_to(directory.resolve()):
        raise ValueError("The new environment's package target is outside its own directory.")
    if any(site.iterdir()):
        raise ValueError("The new environment's package directory must be empty.")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", "--only-binary=:all:",
                    "--target", str(site), "pip==25.3"], check=True, **output)
    version = subprocess.check_output([str(python), "-c", "import pip; print(pip.__version__)"], text=True).strip()
    if version != "25.3":
        raise ValueError("Modern pip bootstrap did not produce version 25.3.")
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if os.name != "posix" or sys.version_info[:2] != (3, 9):
        raise RuntimeError("Run with the verified Midway Python 3.9 environment on the login node.")
    os.umask(0o077)
    requirements = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                    for name in ["requirements-neural-core.txt", "requirements-neural-gpu.txt"]}
    parent = ROOT / "_data/environments"
    parent.mkdir(parents=True, exist_ok=True)
    matches = []
    for path in parent.glob("gpu_*/complete.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("requirements_sha256") == requirements and value.get("complete"):
            matches.append((path, value))
    if len(matches) > 1:
        raise ValueError("Multiple completed GPU environments require explicit review.")
    if matches:
        environment_report, metadata = matches[0]
        python = Path(metadata["python_executable"])
        versions = json.loads(subprocess.check_output([str(python), "-c", CHECK], text=True))
        if versions != metadata["versions"]:
            raise ValueError("Completed GPU environment package versions changed.")
        print(f"Verified existing independent CUDA environment: {python}", flush=True)
    else:
        if shutil.disk_usage(parent).free < 8*2**30:
            raise OSError("Need at least 8 GiB free for the independent CUDA environment.")
        directory = parent / ("gpu_"+uuid.uuid4().hex[:16])
        directory.mkdir()
        logs = ROOT / "_output/environment_setup"
        logs.mkdir(parents=True, exist_ok=True)
        install_log = logs / f"{directory.name}.log"
        print(f"Preparing a new independent GPU environment. Installation log: {install_log}", flush=True)
        try:
            with install_log.open("x", encoding="utf-8") as stream:
                python = bootstrap_empty_environment(directory, stream)
                print("Verified pip 25.3 in the new environment.", flush=True)
                for name in requirements:
                    print(f"Installing {name} ...", flush=True)
                    subprocess.run([str(python), "-m", "pip", "install", "--no-cache-dir", "--only-binary=:all:",
                                    "-r", str(ROOT/name)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError:
            print("\n".join(install_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]), flush=True)
            raise
        versions = json.loads(subprocess.check_output([str(python), "-c", CHECK], text=True))
        if versions["torch"] != "2.5.1+cu118" or versions["cuda"] != "11.8" or versions["pip"] != "25.3":
            raise ValueError("Installed CUDA/PyTorch version differs from the fixed environment.")
        metadata = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "requirements_sha256": requirements, "python_executable": str(python), "versions": versions}
        environment_report = directory / "complete.json"
        with environment_report.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)
        print(json.dumps(metadata, indent=2), flush=True)
    print(f"NEURAL_ENVIRONMENT_COMPLETED: {environment_report}", flush=True)
    if args.prepare_only:
        return
    logs = ROOT / "_output/neural_probe"
    logs.mkdir(parents=True, exist_ok=True)
    # A saved submission record prevents accidental repeat GPU fixture jobs.
    for receipt in logs.glob("submission_*.json"):
        submitted = json.loads(receipt.read_text(encoding="utf-8"))
        if submitted.get("environment_report") == str(environment_report):
            print(f"Existing GPU fixture job: {submitted['job_id']}\nLog: {submitted['log']}", flush=True)
            return
    command = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--output={logs}/gpu-%j.log",
               str(ROOT / "hpc/neural_probe.sbatch"), str(python)]
    subprocess.run([command[0], "--test-only", *command[1:]], cwd=ROOT, check=True)
    result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    job = result.stdout.strip().split(";", 1)[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected Slurm response: {result.stdout}")
    receipt = {"environment_report": str(environment_report), "job_id": job, "log": str(logs/f"gpu-{job}.log")}
    with (logs/f"submission_{uuid.uuid4().hex}.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    print(f"Submitted GPU fixture job: {job}\nLog: {receipt['log']}", flush=True)


if __name__ == "__main__":
    main()
