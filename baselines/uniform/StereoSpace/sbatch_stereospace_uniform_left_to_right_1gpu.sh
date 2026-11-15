#!/bin/bash
#SBATCH --job-name=sspace_l2r
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoSpace/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoSpace/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoSpace
PYTHON=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereospace/bin/python
RUNNER=$ROOT/scripts/run_stereospace_uniform.py
MANIFEST=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv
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
