"""Host-local tmux visibility and cluster-wide allocation snapshots."""

from __future__ import annotations

import getpass
import os
import socket
import subprocess


def session_snapshot(session, recorded_host=None, run=subprocess.run):
    current_host = socket.gethostname()
    result = run(["tmux", "has-session", "-t", "="+session], capture_output=True, text=True, timeout=15)
    visible = result.returncode == 0
    # No tmux socket on another login host is evidence about this host only.
    return {"session": session, "current_login_node": current_host, "session_host_recorded": recorded_host,
            "session_visible_on_current_login_node": visible, "session_running": True if visible else None,
            "session_liveness_note": "visible on this host" if visible else "not visible here; inspect Slurm jobs and saved logs"}


def allocation_snapshot(root, names, run=subprocess.run):
    if not names:
        return {"active_slurm_jobs": [], "slurm_query_ok": True}
    result = run(["squeue", "-h", "-u", os.environ.get("USER") or getpass.getuser(), "--name", ",".join(sorted(names)),
                  "-o", "%i|%j|%T|%M|%R"], cwd=root, capture_output=True, text=True, timeout=30)
    jobs = []
    for line in result.stdout.splitlines():
        parts = line.strip().split("|", 4)
        if len(parts) == 5 and parts[1] in names:
            jobs.append(dict(zip(["job_id", "name", "state", "elapsed", "node_or_reason"], parts)))
    return {"active_slurm_jobs": jobs, "slurm_query_ok": result.returncode == 0,
            **({"slurm_query_error": result.stderr.strip()} if result.returncode else {})}
