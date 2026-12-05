#!/bin/bash -l
#SBATCH --job-name=p12-market
#SBATCH --account=finm32800
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00

set -euo pipefail
umask 077
module load python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
P12_PYTHON="${P12_PYTHON:-$HOME/.venvs/p12/bin/python}"
"$P12_PYTHON" -u scripts/build_market.py "$@"
