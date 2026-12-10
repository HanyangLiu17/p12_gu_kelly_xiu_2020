#!/usr/bin/env bash
#SBATCH --account=finm32800
#SBATCH --partition=caslake
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --job-name=gkx-dual-report
set -euo pipefail
umask 077
run=$(realpath "$1")
repair=$(realpath -m "$2")
target=$(realpath -m "$3")
py=$(cat "$run/python.path")
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MPLBACKEND=Agg
"$py" -u "$SLURM_SUBMIT_DIR/scripts/team/verify_fit.py" "$run" "$repair" --repair "$repair" --fresh
"$py" -u "$SLURM_SUBMIT_DIR/scripts/team/finalize_jerry.py" "$run" "$repair" "$target"
ivonne=${GKX_IVONNE_RESULTS:-$SLURM_SUBMIT_DIR/publication/p12}
team=${4:-$repair/team-final}
args=(--ivonne "$ivonne" --jerry "$target" --output "$team")
costs=${GKX_COST_RESULTS:-$SLURM_SUBMIT_DIR/extension/transaction_costs}
[[ ! -f "$costs/run_summary.json" ]] || args+=(--costs "$costs")
exec "$py" -u "$SLURM_SUBMIT_DIR/scripts/team/collect.py" "${args[@]}"
