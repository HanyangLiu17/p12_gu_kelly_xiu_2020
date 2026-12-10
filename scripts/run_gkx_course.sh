#!/usr/bin/env bash
# Run the historical course fits in serial, with fresh workers for short blocks.
set -Eeuo pipefail

if (( $# != 4 )); then
    echo "Usage: bash scripts/run_gkx_course.sh ORIGINAL_PANEL ORIGINAL_OUTPUT UPDATED_PANEL UPDATED_OUTPUT" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
original_panel=$(realpath -e -- "$1")
original_output=$(realpath -m -- "$2")
updated_panel=$(realpath -e -- "$3")
updated_output=$(realpath -m -- "$4")
cd "$root"
python="$root/.venv/bin/python"
device=${GKX_COURSE_DEVICE:-cpu}
workers=${GKX_COURSE_JOBS:-6}
rf_workers=${GKX_COURSE_RF_JOBS:-$workers}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

mkdir -p -- "$original_output" "$updated_output"
exec 9>"$original_output/.course-run.lock"
flock -n 9 || { echo "A course runner is already active for $original_output" >&2; exit 75; }
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'code=$?; printf "Course runner exited with status %s at %s\n" "$code" "$(date --iso-8601=seconds)"' EXIT
export GKX_GBRT_SCRATCH="$original_output/.course-gbrt-scratch"
export GKX_DESIGN_SCRATCH="${GKX_DESIGN_SCRATCH:-$original_output/.course-design-scratch}"
export GKX_GBRT_REUSE_BINS="${GKX_GBRT_REUSE_BINS:-1}"
mkdir -p -- "$GKX_GBRT_SCRATCH" "$GKX_DESIGN_SCRATCH"
if [[ "$device" == "cuda" ]]; then
    export GKX_CUDA_SPLINES="${GKX_CUDA_SPLINES:-1}"
    export GKX_COMPACT_CUDA_NN="${GKX_COMPACT_CUDA_NN:-1}"
    export GKX_COMPACT_CUDA_ENET="${GKX_COMPACT_CUDA_ENET:-1}"
    if [[ -z "${TRITON_PTXAS_PATH:-}" ]]; then
        ptxas_bin=$("$python" -c "from pathlib import Path; import triton; p=Path(triton.__file__).parent/'backends/nvidia/bin/ptxas'; print(p if p.is_file() else '')" 2>/dev/null || true)
        if [[ -n "$ptxas_bin" ]]; then
            ln -sf -- "$ptxas_bin" /tmp/gkx-ptxas
            export TRITON_PTXAS_PATH=/tmp/gkx-ptxas
        fi
    fi
fi
# The runner lock excludes active users of its private scratch directory.
find "$GKX_GBRT_SCRATCH" -mindepth 1 -maxdepth 1 -type d -name '.gkx-gbrt-*' -exec rm -rf -- {} +

original=("$python" -u src/gkx_training.py --prepared "$original_panel" --output "$original_output" --profile course)
updated=("$python" -u src/gkx_training.py --prepared "$updated_panel" --output "$updated_output" --profile course)

read -r first_year original_last updated_last <<< "$("$python" - "$original_panel" "$updated_panel" <<'PY'
import json
import sys
from pathlib import Path

original, updated = [
    json.loads((Path(folder) / "manifest.json").read_text()) for folder in sys.argv[1:]
]
original_month = original["committed_end_return"]
updated_month = updated["committed_end_return"]
if not (original_month.endswith("-12") and original_month < updated_month):
    raise SystemExit("The prepared update must extend a December-ending original sample")
print(original["first_test"], original_month[:4], updated_month[:4])
PY
)"
if [[ -z "$first_year" || -z "$original_last" || -z "$updated_last" ]]; then
    exit 2
fi
first_update=$((original_last + 1))

train_stage() {
    local sample=$1 first=$2 last=$3 block=$4 target_device=$5
    shift 5
    local -n runner=$sample
    local year end
    for ((year = first; year <= last; year += block)); do
        end=$((year + block - 1))
        if (( end > last )); then end=$last; fi
        printf '%s %s %s–%s (%s)\n' "$(date --iso-8601=seconds)" "$sample" "$year" "$end" "$*"
        "${runner[@]}" train --first-year "$year" --last-year "$end" --device "$target_device" --jobs "$workers" --models "$@"
    done
}

inherit_original() {
    "${updated[@]}" inherit --prefix-prepared "$original_panel" --prefix-output "$original_output"
}


train_sample() {
    local sample=$1 first=$2 last=$3 linear_block=$4
    train_stage "$sample" "$first" "$last" "$linear_block" cpu OLS-3 OLS PLS PCR
    train_stage "$sample" "$first" "$last" 1 "$device" ENet GLM
    train_stage "$sample" "$first" "$last" 1 "$device" NN1 NN2 NN3 NN4 NN5
    if [[ "$rf_workers" == "$workers" ]]; then
        train_stage "$sample" "$first" "$last" 1 cpu RF GBRT
    else
        local year
        for ((year = first; year <= last; year++)); do
            workers="$rf_workers" train_stage "$sample" "$year" "$year" 1 cpu RF
            train_stage "$sample" "$year" "$year" 1 cpu GBRT
        done
    fi
}

render_sample() {
    local sample=$1 output=$2
    local -n runner=$sample
    "${runner[@]}" assemble
    "$python" -u src/gkx_transaction_costs.py --assembled "$output" --out "$output/transaction_costs"
    "$python" -u src/gkx_report.py pdf "$output"
    "$python" -u src/gkx_report.py site "$output" --manifest "$root/chartbook.toml" --site-dir "$output/site"
}

check_sample() {
    local folder=$1
    shift
    if ! "$python" -u src/gkx_diagnostics.py "$@" "$folder/validation.csv" >"$folder/acceptance.log" 2>&1; then
        acceptance=3
    fi
    printf '%s\n' "$folder/acceptance.log"
}

acceptance=0
inherit_original
train_sample original "$first_year" "$original_last" 2

grid=component_grid_sensitivity.csv
"$python" -u scripts/check_gkx_component_grid.py --prepared "$original_panel" --output "$original_output"
# Run the comparison on the device recorded by the first NN4 checkpoint.
ensemble=nn_ensemble_sensitivity.csv
if [[ ! -s "$original_output/$ensemble" ]]; then
    if ! "$python" -u scripts/check_gkx_nn_ensemble.py --prepared "$original_panel" --output "$original_output" >"$original_output/nn-ensemble.log" 2>&1; then
        printf 'NN ensemble comparison failed. See %s/nn-ensemble.log\n' "$original_output" >&2
    fi
fi

render_sample original "$original_output"
check_sample "$original_output/original"
cp -- "$original_output/original/acceptance.log" "$original_output/acceptance.log"

inherit_original
train_sample updated "$first_update" "$updated_last" 1
cp -- "$original_output/$grid" "$updated_output/$grid"
if [[ -s "$original_output/$ensemble" ]]; then
    cp -- "$original_output/$ensemble" "$updated_output/$ensemble"
fi
render_sample updated "$updated_output"
check_sample "$updated_output/original"
cp -- "$updated_output/original/acceptance.log" "$updated_output/acceptance.log"
check_sample "$updated_output/update" --update
if [[ ${GKX_COURSE_FINALIZE:-0} == 1 ]]; then
    final_status=0
    "$python" -u scripts/finalize_gkx_course.py "$original_output" "$updated_output" || final_status=$?
    case "$final_status" in
        0) ;;
        3) acceptance=3 ;;
        *) exit "$final_status" ;;
    esac
fi
exit "$acceptance"
