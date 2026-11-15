#!/bin/bash
#SBATCH --job-name=genstereo_1gpu
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo
PYTHON=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
RUN_SCRIPT=$ROOT/run_genstereo_uniform_gt_disparity.py
MANIFEST=$ROOT/manifests/uniform_left_right_views.csv
PRED_ROOT=$ROOT/predictions/GenStereo
LOG_ROOT=$ROOT/logs/genstereo

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$PRED_ROOT"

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
  echo "Finish preparation before launching left-to-right inference." >&2
  exit 1
fi

LOG_PATH=$LOG_ROOT/l2r_1gpu_${SLURM_JOB_ID}.log
STATUS_PATH=$LOG_ROOT/status_l2r_1gpu_${SLURM_JOB_ID}.jsonl

"$PYTHON" "$RUN_SCRIPT" \
  --manifest "$MANIFEST" \
  --output-root "$PRED_ROOT" \
  --source-view left \
  --num-shards 1 \
  --shard-index 0 \
  --status-jsonl "$STATUS_PATH" \
  --skip-existing \
  "$@" > "$LOG_PATH" 2>&1
