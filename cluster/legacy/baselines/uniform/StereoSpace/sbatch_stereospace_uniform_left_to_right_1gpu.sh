#!/bin/bash
#SBATCH --job-name=sspace_l2r
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/StereoSpace/logs/slurm/%x_%j.out
#SBATCH --error=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/StereoSpace/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/StereoSpace
PYTHON=/path/to/workspace/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereospace/bin/python
RUNNER=$ROOT/scripts/run_stereospace_uniform.py
MANIFEST=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv
CONFIG=$ROOT/configs/stereospace_local.yaml
PRED_ROOT=$ROOT/predictions/StereoSpace
LOG_ROOT=$ROOT/logs/stereospace

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$PRED_ROOT"

LOG=$LOG_ROOT/l2r_1gpu_${SLURM_JOB_ID}.log
STATUS=$LOG_ROOT/status_l2r_1gpu_${SLURM_JOB_ID}.jsonl

"$PYTHON" "$RUNNER" \
  --manifest "$MANIFEST" \
  --config "$CONFIG" \
  --output-root "$PRED_ROOT" \
  --source-view left \
  --num-shards 1 \
  --shard-index 0 \
  --status-jsonl "$STATUS" \
  --skip-existing \
  "$@" > "$LOG" 2>&1
