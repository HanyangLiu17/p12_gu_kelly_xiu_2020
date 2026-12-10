#!/usr/bin/env bash
# Run the 7 earliest NN1-NN5 appendix years (1987-1993) on the local RTX 4070 Ti SUPER
# with strict disk-memmap memory hygiene (< 5 GB RAM).

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${PROFILE:-appendix}"
YEARS=(1987 1988 1989 1990 1991 1992 1993)
MODELS=(NN1 NN2 NN3 NN4 NN5)
JOBS="${JOBS:-6}"

SCRATCH_DIR="$REPO_DIR/_output/.scratch-local-gpu"
mkdir -p "$SCRATCH_DIR" "$REPO_DIR/_output/gkx-replication-v3"
trap 'rm -rf "$SCRATCH_DIR"' EXIT

export GKX_DESIGN_SCRATCH="$SCRATCH_DIR"
export GKX_COMPACT_CUDA_NN=1
export OMP_NUM_THREADS="$JOBS"
export OPENBLAS_NUM_THREADS="$JOBS"
export PYTHONPATH="$REPO_DIR/src"

echo "[$(date -Is)] Starting local GPU worker: Profile=$PROFILE Years=(${YEARS[*]}) Models=(${MODELS[*]})"
"$REPO_DIR/.venv/bin/python" -u "$REPO_DIR/src/gkx_training.py" \
    --prepared "$REPO_DIR/_output/gkx-original/prepared-v3" \
    --output "$REPO_DIR/_output/gkx-replication-v3" \
    --profile "$PROFILE" \
    train \
    --years "${YEARS[@]}" \
    --models "${MODELS[@]}" \
    --device cuda \
    --jobs "$JOBS"
echo "[$(date -Is)] Local GPU worker complete!"
