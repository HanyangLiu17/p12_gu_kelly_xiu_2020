#!/usr/bin/env bash
set -euo pipefail
umask 077
export USER="${USER:-$(id -un)}"
export GKX_RUN="$1"
shift

# Bound native libraries and joblib workers to this Slurm allocation.
export GKX_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$GKX_THREADS" OPENBLAS_NUM_THREADS="$GKX_THREADS"
export MKL_NUM_THREADS="$GKX_THREADS" NUMEXPR_NUM_THREADS="$GKX_THREADS"
export LOKY_MAX_CPU_COUNT="$GKX_THREADS" POLARS_MAX_THREADS="$GKX_THREADS"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/gkx-mpl-${USER}-${SLURM_JOB_ID:-$$}"
mkdir -p "$MPLCONFIGDIR"
unset PGPASSWORD PGPASSFILE
IFS= read -r python < "$GKX_RUN/python.path"
exec "$python" -u "$GKX_RUN/ops/engine.py" "$@"
