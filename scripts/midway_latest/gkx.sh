#!/usr/bin/env bash
set -euo pipefail
umask 077
export USER="${USER:-$(id -un)}"
dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export GKX_ROOT="${GKX_ROOT:-/project/finm32800/$USER/p12-gkx}"
export GKX_RUN="${GKX_RUN:-$GKX_ROOT/latest-run}"
GKX_ROOT=$(realpath -m "$GKX_ROOT"); GKX_RUN=$(realpath -m "$GKX_RUN")
py="${GKX_PYTHON:-$HOME/envs/gkx-p12/bin/python}"
if [[ -f "$GKX_RUN/python.path" ]]; then py=$(cat "$GKX_RUN/python.path"); fi
[[ -x "$py" ]] || { echo "Set GKX_PYTHON to your existing Python 3.12 environment." >&2; exit 1; }
hash=$(printf '%s' "$GKX_RUN" | cksum | cut -d' ' -f1)
session="gkx-latest-$hash"
ops="$GKX_RUN/ops"
action="${1:-status}"
case "$action" in
  audit) exec "$py" "$dir/engine.py" audit ;;
  result) exec "$py" "$dir/engine.py" result "${2:?supply a year}" "${3:?supply a model such as RF}" ;;
  log)
    key="${2:?supply prepare, report, or YEAR/MODEL}"
    path=$("$py" -c 'import json,sys,pathlib; r=pathlib.Path(sys.argv[1]); t=json.loads((r/"ledger.json").read_text())["tasks"][sys.argv[2]]; a=t["attempts"][-1] if t["attempts"] else {}; print(r/"logs"/(a.get("token","pending")+"-"+str(a.get("job","unknown"))+".log"))' "$GKX_RUN" "$key")
    printf '%s\n' "$path"; exec tail -n 25 -F "$path" ;;
  init|start|resume|foreground)
    if [[ ! -f "$GKX_RUN/run.json" ]]; then
      "$py" -c 'import sys, numpy, pandas, pyarrow, sklearn, torch, filelock, psycopg, openpyxl, decouple, pypdf; assert sys.version_info >= (3,11)'
    fi
    "$py" "$dir/common.py"
    if [[ ! -f "$GKX_RUN/python.path" ]]; then
      printf '%s\n' "$py" > "$GKX_RUN/python.path.$$"; mv "$GKX_RUN/python.path.$$" "$GKX_RUN/python.path"
    fi
    if [[ "$action" == init ]]; then
      "$py" -c 'import sys; sys.path.insert(0,sys.argv[1]); from controller import policy; policy()' "$ops"
      exit 0
    fi
    if [[ "$action" == foreground ]]; then
      set +e
      "$py" -u "$ops/controller.py" loop 2>&1 | tee -a "$GKX_RUN/logs/controller.log"
      rc=${PIPESTATUS[0]}; exit "$rc"
    fi
    if tmux has-session -t "=$session" 2>/dev/null; then
      printf 'Already started on %s. Attach with: tmux attach -t %s\n' "$(hostname -f)" "$session"; exit 0
    fi
    # A tmux server from an older SSH login may have a different environment.
    launch=(env "GKX_RUN=$GKX_RUN" "GKX_ROOT=$GKX_ROOT" "GKX_PYTHON=$py")
    if [[ -n "${PGPASSFILE:-}" ]]; then launch+=("PGPASSFILE=$PGPASSFILE"); fi
    launch+=(bash "$ops/gkx.sh" foreground)
    printf -v words '%q ' "${launch[@]}"
    tmux new-session -d -s "$session" -c "$GKX_RUN" "$words"
    printf 'Host %s, session %s. Now run bash %q attach for the WRDS prompt.\n' "$(hostname -f)" "$session" "$dir/gkx.sh"
    ;;
  attach) exec tmux attach-session -t "=$session" ;;
  status) if [[ -d "$ops" ]]; then exec "$py" "$ops/controller.py" status; else exec "$py" "$dir/controller.py" status; fi ;;
  limits) exec "$py" "$ops/controller.py" limits ;;
  retry) exec "$py" "$ops/controller.py" retry "${2:?provide prepare, report, YEAR/MODEL, or all}" ;;
  watch) exec watch -n 30 -t bash "$dir/gkx.sh" status ;;
  *) echo 'Use audit | result YEAR MODEL | log KEY | init | limits | start | attach | status | watch | resume | retry KEY | foreground' >&2; exit 2 ;;
esac
