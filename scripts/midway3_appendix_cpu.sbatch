#!/bin/bash
#SBATCH --job-name=gkx-v3-cpu
#SBATCH --account=finm32800
#SBATCH --partition=amd
#SBATCH --array=0-38
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/midway_%A_%a.out
#SBATCH --error=logs/midway_%A_%a.err

# Usage on Midway3 (from repo root in /scratch/midway3/$USER/p12_gu_kelly_xiu_2020):
#   mkdir -p logs
#   # Array A (39 tasks x 32 cores): RF + GBRT
#   MODELS="RF GBRT" sbatch --job-name=gkx-trees --cpus-per-task=32 --mem=96G scripts/midway3_appendix_cpu.sbatch
#   # Array B (39 tasks x 16 cores): OLS + OLS-3 + PLS + PCR + ENet + GLM
#   MODELS="OLS OLS-3 PLS PCR ENet GLM" sbatch --job-name=gkx-lin --cpus-per-task=16 --mem=64G scripts/midway3_appendix_cpu.sbatch

set -euo pipefail

YEAR=$((1987 + SLURM_ARRAY_TASK_ID))
PROFILE="${PROFILE:-appendix}"
MODELS="${MODELS:-RF GBRT}"
JOBS="${SLURM_CPUS_PER_TASK:-16}"
REPO_DIR="${REPO_DIR:-$PWD}"
DATA_ROOT="${DATA_ROOT:-/scratch/midway3/$USER/gkx-v3}"
OUT_ROOT="${OUT_ROOT:-$DATA_ROOT/output}"

if (( YEAR <= 2016 )); then
    PREPARED="$DATA_ROOT/prepared-original-v3"
    OUTPUT="$OUT_ROOT/gkx-replication-v3"
else
    PREPARED="$DATA_ROOT/prepared-update-v3"
    OUTPUT="$OUT_ROOT/gkx-update-appendix-v3"
fi

SCRATCH_DIR="$DATA_ROOT/scratch/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$SCRATCH_DIR" "$OUTPUT"
cleanup() { rm -rf "$SCRATCH_DIR"; }
trap cleanup EXIT

export GKX_DESIGN_SCRATCH="$SCRATCH_DIR"
export GKX_GBRT_REUSE_BINS=1
export OMP_NUM_THREADS="$JOBS"
export OPENBLAS_NUM_THREADS="$JOBS"
export MKL_NUM_THREADS="$JOBS"
export PYTHONPATH="$REPO_DIR/src"

PYTHON_BIN="$REPO_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: $PYTHON_BIN not found. Run 'uv sync --locked --python 3.12' once before sbatch." >&2
    exit 1
fi

echo "[$(date -Is)] Host=$(hostname) Year=$YEAR Profile=$PROFILE Jobs=$JOBS Models=($MODELS)"
read -r -a MODEL_ARR <<< "$MODELS"
"$PYTHON_BIN" -u "$REPO_DIR/src/gkx_training.py" \
    --prepared "$PREPARED" \
    --output "$OUTPUT" \
    --profile "$PROFILE" \
    train \
    --years "$YEAR" \
    --models "${MODEL_ARR[@]}" \
    --device cpu \
    --jobs "$JOBS"
echo "[$(date -Is)] Done Year=$YEAR Models=($MODELS)"
