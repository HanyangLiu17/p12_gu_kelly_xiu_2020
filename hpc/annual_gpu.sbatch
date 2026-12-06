#!/bin/bash -l
#SBATCH --job-name=p12-annual-gpu
#SBATCH --account=finm32800
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -euo pipefail
umask 077
module load python
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
"${2:?Pass the verified CUDA environment Python}" -u scripts/train_annual.py --run-set "${1:?Pass a run-set JSON}"
