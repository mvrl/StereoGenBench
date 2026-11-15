#!/bin/bash
#SBATCH --job-name=unseen_prep_disp
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/unseen/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/unseen/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
WORK_ROOT=${ROOT}/benchmark_model_evaluation/image_models/unseen
PYTHON=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
SCRIPT=${WORK_ROOT}/scripts/prepare_unseen_left_manifest.py

mkdir -p "${WORK_ROOT}/logs/slurm" "${WORK_ROOT}/logs"

"${PYTHON}" "${SCRIPT}" \
  --output-root "${WORK_ROOT}/GenStereo" \
  "$@"
