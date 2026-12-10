"""Run the Midway tests against this checkout or an explicit research working tree."""

import os
import sys
from pathlib import Path

# The Midway launcher runs GNU/Linux commands, including GNU realpath.
if not sys.platform.startswith("linux"):
    collect_ignore_glob = ["test_*.py"]

kit = Path(__file__).resolve().parents[1]
repo = Path(os.environ.get("GKX_REPO", kit.parents[1]))
sys.path[:0] = [str(kit), str(repo / "src")]
