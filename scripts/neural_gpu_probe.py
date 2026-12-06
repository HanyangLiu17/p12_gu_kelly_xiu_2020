"""Verify actual allocated CUDA hardware and portable network checkpoints.

The data are labeled fixtures. This is not empirical training or a paper result.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.nonlinear_models import train_network


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this CUDA check in an allocated GPU compute job.")
    if not torch.cuda.is_available():
        raise RuntimeError("Allocated GPU is not usable by the selected PyTorch environment.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(32800)
    x = rng.normal(0, 1, (192, 920)).astype("float32")
    y = (.01*x[:, 0]+rng.normal(0, .02, len(x))).astype("float32")
    start = time.monotonic()
    fitted = train_network("NN3", {"l1": 1e-5, "learning_rate": .001}, x[:128], y[:128], x[128:], y[128:],
                           seed=32800, profile="strict", debug=True, device="cuda")
    prediction = fitted.predict(x[128:])
    if prediction.shape != (64,) or not np.isfinite(prediction).all():
        raise RuntimeError("Invalid portable neural prediction on the fixture.")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "slurm_job_id": os.environ["SLURM_JOB_ID"],
              "input_origin": "synthetic_fixture_only", "formal_model_run": False, "cuda_verified": True,
              "python_executable": sys.executable, "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
              "gpu_name": torch.cuda.get_device_name(0), "compute_capability": list(torch.cuda.get_device_capability(0)),
              "portable_checkpoint_verified": True, "probe_seconds": time.monotonic()-start,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
    output = ROOT / "_output/neural_probe"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"probe_{os.environ['SLURM_JOB_ID']}_{uuid.uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    print(f"GPU_PROBE_COMPLETED: {path}", flush=True)


if __name__ == "__main__":
    main()
