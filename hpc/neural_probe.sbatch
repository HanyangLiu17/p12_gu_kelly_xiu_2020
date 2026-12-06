#!/bin/bash -l
#SBATCH --job-name=p12-gpu-check
#SBATCH --account=finm32800
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00

set -euo pipefail
umask 077
module load python
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
P12_NEURAL_PYTHON="${1:?Pass the prepared neural-environment Python executable}"
"$P12_NEURAL_PYTHON" -u scripts/neural_gpu_probe.py
