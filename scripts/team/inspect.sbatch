#!/usr/bin/env bash
#SBATCH --account=finm32800
#SBATCH --partition=caslake
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=gkx-replay-audit
set -euo pipefail
umask 077
run=$(realpath "$1")
out=$(realpath -m "$2")
py=$(cat "$run/python.path")
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
exec "$py" -u "$SLURM_SUBMIT_DIR/scripts/team/verify_fit.py" "$run" "$out" --repair "$out"
