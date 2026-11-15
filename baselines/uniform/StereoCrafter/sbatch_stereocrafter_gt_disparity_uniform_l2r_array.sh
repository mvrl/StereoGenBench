#!/bin/bash
#SBATCH --job-name=scraftGT_l2r
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoCrafter/logs/slurm/%x_%A_%a.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoCrafter/logs/slurm/%x_%A_%a.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoCrafter
PYTHON=${PYTHON:-/storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/envs/stereocrafter_h100_clean/bin/python}
RUNNER=$ROOT/scripts/run_stereocrafter_gt_disparity.py
MANIFEST=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv
LOG_ROOT=$ROOT/logs/stereocrafter
OUT_ROOT=${OUT_ROOT:-$ROOT/predictions/StereoCrafterGT}

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$OUT_ROOT"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Manifest missing: $MANIFEST" >&2
  exit 1
fi

MISSING_LEFT_COUNT=$(MANIFEST="$MANIFEST" "$PYTHON" - <<'PY'
import csv
import os
from pathlib import Path

missing = 0
with Path(os.environ["MANIFEST"]).open("r", newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        if row["source_view"] != "left":
            continue
        if not Path(row["gt_disparity_npz"]).exists():
            missing += 1
print(missing)
PY
)

if [[ "$MISSING_LEFT_COUNT" != "0" ]]; then
  echo "Found $MISSING_LEFT_COUNT missing left-view GT disparity files." >&2
  exit 1
fi

NUM_SHARDS=${NUM_SHARDS:-4}
SHARD_INDEX=${SLURM_ARRAY_TASK_ID:-0}
MAX_FRAMES=${MAX_FRAMES:-81}
TARGET_SIZE=${TARGET_SIZE:-512}
FRAMES_CHUNK=${FRAMES_CHUNK:-8}
OVERLAP=${OVERLAP:-2}
TILE_NUM=${TILE_NUM:-1}
DEVICE=${DEVICE:-cpu}

if (( SHARD_INDEX < 0 || SHARD_INDEX >= NUM_SHARDS )); then
  echo "Invalid shard index $SHARD_INDEX for NUM_SHARDS=$NUM_SHARDS" >&2
  exit 1
fi

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

LOG=$LOG_ROOT/l2r_gt_shard_${SHARD_INDEX}_${SLURM_JOB_ID}.log
STATUS=$LOG_ROOT/status_l2r_gt_shard_${SHARD_INDEX}_${SLURM_JOB_ID}.jsonl

echo "StereoCrafterGT uniform left-to-right"
echo "  shard: $SHARD_INDEX / $NUM_SHARDS"
echo "  python: $PYTHON"
echo "  output: $OUT_ROOT"
echo "  max_frames: $MAX_FRAMES"
echo "  target_size: ${TARGET_SIZE}x${TARGET_SIZE}"
echo "  splat_device: $DEVICE"
echo "  log: $LOG"

"$PYTHON" "$RUNNER" \
  --manifest "$MANIFEST" \
  --output-root "$OUT_ROOT" \
  --status-jsonl "$STATUS" \
  --source-view left \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD_INDEX" \
  --max-frames "$MAX_FRAMES" \
  --target-width "$TARGET_SIZE" \
  --target-height "$TARGET_SIZE" \
  --frames-chunk "$FRAMES_CHUNK" \
  --overlap "$OVERLAP" \
  --tile-num "$TILE_NUM" \
  --device "$DEVICE" \
  --skip-existing \
  "$@" > "$LOG" 2>&1
