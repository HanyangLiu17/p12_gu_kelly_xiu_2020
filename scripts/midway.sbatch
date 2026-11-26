#!/usr/bin/env bash
# Run from an activated environment on the Midway login node:
# bash scripts/midway.sbatch submit debug midway /absolute/shared/run FIRST_YEAR LAST_YEAR
# Set SBATCH_ACCOUNT/SBATCH_PARTITION as appropriate before submission.
set -euo pipefail

if [[ ${1:-} == submit ]]; then
    if [[ $# != 6 ]]; then
        echo 'Usage: midway.sbatch submit debug|real midway|strict ROOT FIRST_YEAR LAST_YEAR' >&2
        exit 2
    fi
    data=$2 profile=$3 root=$4 first=$5 last=$6
    [[ $data == debug || $data == real ]] || { echo 'Unknown data mode' >&2; exit 2; }
    [[ $profile == midway || $profile == strict ]] || { echo 'Unknown budget' >&2; exit 2; }
    [[ $first =~ ^[12][0-9]{3}$ && $last =~ ^[12][0-9]{3}$ && $last -ge $first ]] || { echo 'Invalid year range' >&2; exit 2; }
    mkdir -p "$root/slurm"
    root=$(cd "$root" && pwd -P)
    repo=$(cd "$(dirname "$0")/.." && pwd -P)
    script="$repo/scripts/midway.sbatch"
    common=(--parsable --chdir="$repo" --output="$root/slurm/%x-%j.log" --export=ALL)
    # Build real data on an authorized network-enabled machine and stage the
    # finished snapshot on shared storage. Compute nodes use it offline.
    depends=()
    time=04:00:00 mem=16G report_time=02:00:00 report_mem=8G
    if [[ $data == debug ]]; then
        prepare=$(sbatch "${common[@]}" --job-name=gkx-data --time=00:15:00 --mem=2G "$script" prepare "$data" "$profile" "$root")
        depends=(--dependency="afterok:${prepare%%;*}")
    else
        [[ -d "$root/_data/real" ]] || { echo 'Prepare the real snapshot on a network-enabled host first.' >&2; exit 2; }
        time=24:00:00 mem=96G report_time=08:00:00 report_mem=64G
    fi
    budget=(--time="${GKX_TIME:-$time}" --cpus-per-task="${GKX_CPUS:-4}" --mem="${GKX_MEM:-$mem}")
    if [[ ${GKX_GPUS:-0} != 0 ]]; then budget+=(--gres="gpu:$GKX_GPUS"); fi
    jobs=$(sbatch "${common[@]}" "${budget[@]}" "${depends[@]}" --job-name=gkx-fit \
        --array="0-$((last-first))%${GKX_PARALLEL:-4}" "$script" train "$data" "$profile" "$root" "$first")
    final=$(sbatch "${common[@]}" --job-name=gkx-report --time="${GKX_REPORT_TIME:-$report_time}" --mem="${GKX_REPORT_MEM:-$report_mem}" \
        --dependency="afterok:${jobs%%;*}" "$script" report "$data" "$profile" "$root" "$first" "$last")
    printf 'Annual fits: %s\nReport: %s\nLogs: %s/slurm/\n' "$jobs" "$final" "$root"
    exit 0
fi

if [[ $# -lt 4 ]]; then echo 'Use the submit command from the login node.' >&2; exit 2; fi
action=$1 data=$2 profile=$3 root=$4
args=("$action" --data "$data" --profile "$profile" --root "$root")
case $action in
    prepare) ;;
    report) args+=(--years "$(seq -s, "$5" "$6")");;
    train)
        args+=(--year "$(($5 + SLURM_ARRAY_TASK_ID))")
        if [[ ${GKX_GPUS:-0} != 0 ]]; then args+=(--device cuda); fi;;
    *) echo 'Unknown Slurm stage' >&2; exit 2;;
esac
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec "${GKX_PYTHON:-python}" -u src/run_gkx.py "${args[@]}"
