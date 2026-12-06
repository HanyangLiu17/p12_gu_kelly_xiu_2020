#!/bin/bash -l
#SBATCH --job-name=p12-annual-cpu
#SBATCH --account=finm32800
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail
umask 077
module load python
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
"${P12_PYTHON:-$HOME/.venvs/p12/bin/python}" -u scripts/train_annual.py --run-set "${1:?Pass a run-set JSON}"
