#!/bin/bash
#SBATCH --job-name=prep_uniform_disp
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.out
#SBATCH --error=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/GenStereo
PYTHON=/path/to/workspace/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
PREP_SCRIPT=$ROOT/prepare_uniform_left_right_gt_disparity.py

mkdir -p "$ROOT/logs/slurm" "$ROOT/logs"

"$PYTHON" "$PREP_SCRIPT" --output-root "$ROOT" "$@"
