#!/usr/bin/env bash
set -euo pipefail
umask 077
run=$1
out=$2
plan=$3
checkout=$4
export GKX_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$GKX_THREADS" MKL_NUM_THREADS="$GKX_THREADS" OPENBLAS_NUM_THREADS="$GKX_THREADS" LOKY_MAX_CPU_COUNT="$GKX_THREADS" NUMEXPR_NUM_THREADS="$GKX_THREADS" POLARS_MAX_THREADS="$GKX_THREADS"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
py=$(cat "$run/python.path")
exec "$py" -u "$checkout/scripts/team/repair.py" "$run" "$out" "$plan" "${SLURM_ARRAY_TASK_ID:?array task required}"
