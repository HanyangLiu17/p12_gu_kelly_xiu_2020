"""Find the course settings when a standalone template example is launched by path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from settings import config as config
