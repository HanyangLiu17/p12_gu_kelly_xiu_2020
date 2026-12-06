"""A new login host cannot establish that the original controller died."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from gkx.direct_status import allocation_snapshot, session_snapshot


class DirectStatusTests(unittest.TestCase):
    def test_missing_local_socket_leaves_remote_controller_liveness_unknown(self):
        def run(*args, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="no server running")
        with patch("gkx.direct_status.socket.gethostname", return_value="midway3-login6"):
            result = session_snapshot("fixture_session", "midway3-login1", run=run)
        self.assertFalse(result["session_visible_on_current_login_node"])
        self.assertIsNone(result["session_running"])
        self.assertEqual(result["current_login_node"], "midway3-login6")

    def test_slurm_reports_active_compute_job_independently_of_login_host(self):
        def run(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout="64637110|fixture_gpu|RUNNING|1:03:38|midway3-0283\n", stderr="")
        result = allocation_snapshot(Path.cwd(), {"fixture_gpu"}, run=run)
        self.assertTrue(result["slurm_query_ok"])
        self.assertEqual(result["active_slurm_jobs"][0]["state"], "RUNNING")


if __name__ == "__main__":
    unittest.main()
