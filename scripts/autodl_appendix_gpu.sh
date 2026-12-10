#!/usr/bin/env bash
# Launch balanced multi-GPU NN1-NN5 appendix training on AutoDL (years 1994-2025).
#
# Usage (from repo root on AutoDL, e.g. /root/autodl-tmp/p12_gu_kelly_xiu_2020):
#   DATA_ROOT=/root/autodl-tmp/gkx-v3 bash scripts/autodl_appendix_gpu.sh
#
# Override years or GPUs if needed:
#   FIRST_YEAR=1994 LAST_YEAR=2025 NUM_GPUS=4 PROFILE=appendix bash scripts/autodl_appendix_gpu.sh

set -euo pipefail

REPO_DIR="${REPO_DIR:-$PWD}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/gkx-v3}"
OUT_ROOT="${OUT_ROOT:-$DATA_ROOT/output}"
PROFILE="${PROFILE:-appendix}"
FIRST_YEAR="${FIRST_YEAR:-1994}"
LAST_YEAR="${LAST_YEAR:-2025}"
MODELS=(NN1 NN2 NN3 NN4 NN5)
JOBS_PER_GPU="${JOBS_PER_GPU:-4}"

if [[ -z "${NUM_GPUS:-}" ]]; then
    NUM_GPUS=$(nvidia-smi -L | wc -l)
fi
if (( NUM_GPUS < 1 )); then
    echo "ERROR: No CUDA GPUs detected." >&2
    exit 1
fi

PYTHON_BIN="$REPO_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: $PYTHON_BIN not found. Run 'uv sync --locked --python 3.12' first." >&2
    exit 1
fi

mkdir -p "$OUT_ROOT/gkx-replication-v3" "$OUT_ROOT/gkx-update-appendix-v3" "$DATA_ROOT/logs" "$DATA_ROOT/scratch"

echo "Launching AutoDL GPU fleet: GPUs=$NUM_GPUS Profile=$PROFILE Years=$FIRST_YEAR..$LAST_YEAR Models=(${MODELS[*]})"

run_gpu_worker() {
    local gpu_id="$1"
    local scratch_dir="$DATA_ROOT/scratch/gpu_${gpu_id}"
    local log_file="$DATA_ROOT/logs/gpu_${gpu_id}.log"
    mkdir -p "$scratch_dir"
    trap 'rm -rf "$scratch_dir"' RETURN

    local orig_years=()
    local upd_years=()
    local y
    for (( y = FIRST_YEAR; y <= LAST_YEAR; y++ )); do
        if (( (y - FIRST_YEAR) % NUM_GPUS == gpu_id )); then
            if (( y <= 2016 )); then
                orig_years+=("$y")
            else
                upd_years+=("$y")
            fi
        fi
    done

    {
        echo "[$(date -Is)] GPU=$gpu_id starting | original=(${orig_years[*]:-none}) | update=(${upd_years[*]:-none})"
        if (( ${#orig_years[@]} > 0 )); then
            CUDA_VISIBLE_DEVICES="$gpu_id" \
            GKX_DESIGN_SCRATCH="$scratch_dir" \
            GKX_COMPACT_CUDA_NN=1 \
            OMP_NUM_THREADS="$JOBS_PER_GPU" \
            OPENBLAS_NUM_THREADS="$JOBS_PER_GPU" \
            PYTHONPATH="$REPO_DIR/src" \
            "$PYTHON_BIN" -u "$REPO_DIR/src/gkx_training.py" \
                --prepared "$DATA_ROOT/prepared-original-v3" \
                --output "$OUT_ROOT/gkx-replication-v3" \
                --profile "$PROFILE" \
                train \
                --years "${orig_years[@]}" \
                --models "${MODELS[@]}" \
                --device cuda \
                --jobs "$JOBS_PER_GPU"
        fi
        if (( ${#upd_years[@]} > 0 )); then
            CUDA_VISIBLE_DEVICES="$gpu_id" \
            GKX_DESIGN_SCRATCH="$scratch_dir" \
            GKX_COMPACT_CUDA_NN=1 \
            OMP_NUM_THREADS="$JOBS_PER_GPU" \
            OPENBLAS_NUM_THREADS="$JOBS_PER_GPU" \
            PYTHONPATH="$REPO_DIR/src" \
            "$PYTHON_BIN" -u "$REPO_DIR/src/gkx_training.py" \
                --prepared "$DATA_ROOT/prepared-update-v3" \
                --output "$OUT_ROOT/gkx-update-appendix-v3" \
                --profile "$PROFILE" \
                train \
                --years "${upd_years[@]}" \
                --models "${MODELS[@]}" \
                --device cuda \
                --jobs "$JOBS_PER_GPU"
        fi
        echo "[$(date -Is)] GPU=$gpu_id ALL DONE!"
    } > "$log_file" 2>&1
}

PIDS=()
for (( g = 0; g < NUM_GPUS; g++ )); do
    run_gpu_worker "$g" &
    PIDS+=("$!")
    echo "  Started GPU $g worker (PID ${PIDS[-1]}) -> $DATA_ROOT/logs/gpu_${g}.log"
done

echo "Monitor progress with: tail -f $DATA_ROOT/logs/gpu_*.log"
FAILED=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAILED=1
    fi
done

if (( FAILED != 0 )); then
    echo "ERROR: One or more GPU workers failed. Inspect $DATA_ROOT/logs/gpu_*.log" >&2
    exit 1
fi
echo "All $NUM_GPUS AutoDL GPU workers finished cleanly!"
