#!/usr/bin/env bash
set -euo pipefail
umask 077

usage() {
    cat <<'USAGE'
Usage: bash gkx.sh COMMAND [ARGUMENTS]

  audit              List queued jobs, published fits and legacy staging directories.
  result YEAR MODEL  Show a published model's fit and the first three predictions.
  init               Freeze code and the as-of date in GKX_RUN. Create policy.json.
  limits             Inspect visible Slurm limits for this initialized run.
  start | resume     Start the controller in tmux or locate its existing session.
  attach             Open this run's tmux session on its login node.
  status | watch     Print progress once or refresh every 30 seconds.
  log KEY            Follow the latest assigned Slurm attempt for a task.
  retry KEY | all    Reopen blocked work after resolving its cause; then resume.
  foreground         Run the controller in this terminal (also used by tmux).

KEY is prepare, report or YEAR/MODEL, for example 1990/RF. The default command is
status. GKX_ROOT is the project directory; GKX_RUN defaults to GKX_ROOT/latest-run.
USAGE
}

action=${1:-status}
case "$action" in
    -h|--help|help) usage; exit 0 ;;
    result) expected=2 ;;
    log|retry) expected=1 ;;
    audit|init|limits|start|resume|attach|status|watch|foreground) expected=0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 0 )); then shift; fi
if (( $# != expected )); then
    printf 'Unexpected arguments for %s.\n' "$action" >&2
    usage >&2
    exit 2
fi

export USER="${USER:-$(id -un)}"
kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
GKX_ROOT=$(realpath -m "${GKX_ROOT:-/project/finm32800/$USER/p12-gkx}")
GKX_RUN=$(realpath -m "${GKX_RUN:-$GKX_ROOT/latest-run}")
export GKX_ROOT GKX_RUN
ops="$GKX_RUN/ops"
session="gkx-latest-$(printf '%s' "$GKX_RUN" | cksum | cut -d' ' -f1)"

case "$action" in
    attach) exec tmux attach-session -t "=$session" ;;
    watch) exec watch -n 30 -t -x bash "$kit/gkx.sh" status ;;
esac

python=${GKX_PYTHON:-$HOME/envs/gkx-p12/bin/python}
if [[ -f "$GKX_RUN/python.path" ]]; then
    IFS= read -r python < "$GKX_RUN/python.path"
fi
if [[ ! -x "$python" ]]; then
    printf 'Cannot run %s. Check the saved interpreter or set GKX_PYTHON before init.\n' "$python" >&2
    exit 1
fi

case "$action" in
    audit|result) exec "$python" "$kit/engine.py" "$action" "$@" ;;
    log)
        path=$("$python" "$kit/controller.py" log-path "$1")
        printf '%s\n' "$path"
        exec tail -n 25 -F -- "$path"
        ;;
    status)
        controller="$ops/controller.py"
        [[ -f "$controller" ]] || controller="$kit/controller.py"
        exec "$python" "$controller" status
        ;;
    limits|retry)
        if [[ ! -f "$ops/controller.py" ]]; then
            echo 'Initialize this run with gkx.sh init first.' >&2
            exit 1
        fi
        exec "$python" "$ops/controller.py" "$action" "$@"
        ;;
esac

"$python" "$kit/common.py"
if [[ "$action" == init ]]; then exit 0; fi
if [[ "$action" == foreground ]]; then
    "$python" -u "$ops/controller.py" loop 2>&1 | tee -a "$GKX_RUN/logs/controller.log"
    exit 0
fi

if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'Already started on %s. Attach with: tmux attach -t %s\n' "$(hostname -f)" "$session"
    exit 0
fi
# An existing tmux server may have inherited a different login environment.
launch=(env "GKX_RUN=$GKX_RUN" "GKX_ROOT=$GKX_ROOT" "GKX_PYTHON=$python")
if [[ -n "${PGPASSFILE:-}" ]]; then launch+=("PGPASSFILE=$PGPASSFILE"); fi
launch+=(bash "$ops/gkx.sh" foreground)
printf -v command '%q ' "${launch[@]}"
tmux new-session -d -s "$session" -c "$GKX_RUN" "$command"
printf 'Host %s, session %s. Run bash %q attach for the WRDS prompt.\n' "$(hostname -f)" "$session" "$kit/gkx.sh"
