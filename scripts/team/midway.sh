#!/usr/bin/env bash
# Run from a Midway login node. All paths refer to the existing frozen campaign.
set -euo pipefail
umask 077
team=$(cd "$(dirname "$0")" && pwd)
checkout=$(cd "$team/../.." && pwd)
run=$(realpath "${GKX_RUN:-/project/finm32800/$USER/p12-gkx/latest-run}")
repair=$(realpath -m "${GKX_REPAIR:-$(dirname "$run")/gkx-repair-v1}")
py=$(cat "$run/python.path")
case "${1:-status}" in
  status|watch)
    options=(--slurm --json "$HOME/gkx-midway-status.json")
    if [[ "${1:-status}" == watch ]]; then options+=(--watch "${2:-60}"); fi
    exec "$py" -u "$team/campaign.py" "$run" --repair "$repair" "${options[@]}"
    ;;
  audit)
    cd "$checkout"
    mkdir -p "$repair"
    exec sbatch --output "$repair/replay-%j.log" "$team/inspect.sbatch" "$run" "$repair"
    ;;
  plan) exec "$py" "$team/submit.py" "$run" "$repair" ;;
  start)
    mkdir -p "$repair"
    exec 9>"$repair/activation.lock"
    flock -w 60 9
    release=$(cksum "$team/supervise.py" "$team/submit.py" "$team/campaign.py" | cksum | cut -d' ' -f1)
    campaign=$(echo "$repair" | cksum | cut -d' ' -f1)
    session="gkx-review-$campaign-$release"
    if tmux has-session -t "=$session" 2>/dev/null; then
      echo "Review supervisor already running. Log: $repair/supervisor.log"
      exit 0
    fi
    # On upgrades, stop only the previous supervisor for this exact campaign and repair directory.
    # Serialize with submissions; existing Slurm jobs, their receipts and weights keep their owners.
    "$py" - "$run" "$repair" <<'PY'
import os
import signal
import sys
from pathlib import Path
from filelock import FileLock, Timeout

run, repair = map(Path, sys.argv[1:])
with FileLock(str(repair / "submit.lock"), timeout=90):
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            for i, arg in enumerate(args[:-2]):
                if arg.endswith(b"/scripts/team/supervise.py") and [Path(os.fsdecode(x)).resolve() for x in args[i+1:i+3]] == [run, repair]:
                    os.kill(int(proc.name), signal.SIGTERM)
                    print("Handing over supervisor", proc.name, flush=True)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    try:
        with FileLock(str(repair / "supervisor.lock"), timeout=8):
            pass
    except Timeout:
        raise SystemExit("A supervisor owns this campaign on another login node. Run start on its login node.")
PY
    tmux new-session -d -s "$session" -c "$checkout" bash "$team/watch-repairs.sh" "$run" "$repair" "$checkout" 9>&-
    echo "tmux session: $session"
    echo "Supervisor: $repair/supervisor.log"
    echo "Verified reports: $repair/report-verified.json"
    ;;
  *) echo "Usage: bash scripts/team/midway.sh [status|watch [seconds]|plan|start|audit]" >&2; exit 2 ;;
esac
