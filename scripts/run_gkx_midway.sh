#!/usr/bin/env bash
# Run one forecast year per array task against a shared prepared panel.
#SBATCH --job-name=gkx-course
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-gkx-%A_%a.out

set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: sbatch --array=0-LAST scripts/run_gkx_midway.sh PREPARED OUTPUT FIRST_YEAR [MODEL ...]" >&2
    exit 2
fi

prepared=$1
output=$2
first_year=$3
shift 3
task_index=${SLURM_ARRAY_TASK_ID:?Submit this wrapper as a Slurm job array}
if [[ ! $first_year =~ ^[1-9][0-9]{3}$ || ! $task_index =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "Use a four-digit first year and zero-based integer array indices" >&2
    exit 2
fi
year=$((first_year + task_index))

# Slurm copies the script to a spool directory and preserves the submission directory.
cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
python=${GKX_PYTHON:-.venv/bin/python}
workers=${SLURM_CPUS_PER_TASK:-1}

scratch=$(mktemp -d -- "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/gkx-course-${year}.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
export GKX_GBRT_SCRATCH="$scratch"
export OPENBLAS_NUM_THREADS="$workers"
export OMP_NUM_THREADS="$workers"

args=(--first-year "$year" --last-year "$year" --jobs "$workers" --device "${GKX_DEVICE:-cpu}")
if (( $# )); then
    args+=(--models "$@")
fi

# train skips completed model-year checkpoints and publishes each result atomically.
"$python" -u src/gkx_training.py --prepared "$prepared" --output "$output" --profile course train "${args[@]}"
