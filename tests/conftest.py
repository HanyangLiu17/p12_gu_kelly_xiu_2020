"""Project and subprocess imports; verification fixtures are retained for review."""
import os
from pathlib import Path
import sys
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[1]
paths = [str(ROOT/"src"), str(ROOT/"scripts")]
sys.path[:0] = paths
os.environ["PYTHONPATH"] = os.pathsep.join(paths+([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
# Linux scheduling fixtures need an identity on Windows too. This is confined
# to the test process; production launchers continue using Midway's real UID.
if not hasattr(os, "getuid"):
    os.getuid = lambda: 0


@pytest.fixture
def tmp_path():
    path = ROOT/"_output/verification"/("t_"+uuid.uuid4().hex[:16])
    path.mkdir(parents=True)
    return path
