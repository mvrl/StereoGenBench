#!/bin/bash
#SBATCH --job-name=scraft_gt_smoke
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/StereoCrafter/logs/slurm/%x_%j.out
#SBATCH --error=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/StereoCrafter/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/StereoCrafter
PYTHON=${PYTHON:-/path/to/workspace/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereocrafter_clean_20260420/bin/python}
RUNNER=$ROOT/scripts/run_stereocrafter_gt_disparity.py
MANIFEST=/path/to/workspace/benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv
LOG_ROOT=$ROOT/logs/stereocrafter
OUT_ROOT=$ROOT/predictions/StereoCrafterGT_smoke

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$OUT_ROOT"

SAMPLE_VIEW_ID=${SAMPLE_VIEW_ID:-AssetsvilleTown__scene_003__left}
MAX_FRAMES=${MAX_FRAMES:-8}
TARGET_SIZE=${TARGET_SIZE:-512}
LOG=$LOG_ROOT/gt_smoke_${SLURM_JOB_ID}.log
STATUS=$LOG_ROOT/status_gt_smoke_${SLURM_JOB_ID}.jsonl

"$PYTHON" "$RUNNER" \
  --manifest "$MANIFEST" \
  --output-root "$OUT_ROOT" \
  --status-jsonl "$STATUS" \
  --sample-view-ids "$SAMPLE_VIEW_ID" \
  --source-view left \
  --max-frames "$MAX_FRAMES" \
  --target-width "$TARGET_SIZE" \
  --target-height "$TARGET_SIZE" \
  --frames-chunk "$MAX_FRAMES" \
  --overlap 2 \
  --tile-num 1 \
  "$@" > "$LOG" 2>&1
