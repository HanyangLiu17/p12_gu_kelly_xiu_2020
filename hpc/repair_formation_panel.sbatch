#!/bin/bash -l
#SBATCH --job-name=p12-formation-repair
#SBATCH --account=finm32800
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -euo pipefail
umask 077
module load python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
"${P12_PYTHON:-$HOME/.venvs/p12/bin/python}" -u scripts/repair_formation_panel.py --plan "${1:?Pass the immutable review plan}"
