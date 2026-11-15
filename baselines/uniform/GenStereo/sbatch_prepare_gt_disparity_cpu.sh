#!/bin/bash
#SBATCH --job-name=prep_uniform_disp
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo
PYTHON=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
PREP_SCRIPT=$ROOT/prepare_uniform_left_right_gt_disparity.py

mkdir -p "$ROOT/logs/slurm" "$ROOT/logs"

"$PYTHON" "$PREP_SCRIPT" --output-root "$ROOT" "$@"
