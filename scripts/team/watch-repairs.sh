#!/usr/bin/env bash
set -euo pipefail
umask 077
run=$(realpath "$1")
repair=$(realpath -m "$2")
checkout=$(realpath "$3")
mkdir -p "$repair"
py=$(cat "$run/python.path")
exec "$py" -u "$checkout/scripts/team/supervise.py" "$run" "$repair" --cpp-trees >> "$repair/supervisor.log" 2>&1
