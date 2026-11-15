#!/bin/bash
#SBATCH --job-name=genstereo_l2r
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --gres=gpu:4
#SBATCH --time=48:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo
PYTHON=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
PREP_SCRIPT=$ROOT/prepare_uniform_left_right_gt_disparity.py
RUN_SCRIPT=$ROOT/run_genstereo_uniform_gt_disparity.py
MANIFEST=$ROOT/manifests/uniform_left_right_views.csv
PRED_ROOT=$ROOT/predictions/GenStereo
LOG_ROOT=$ROOT/logs/genstereo

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$PRED_ROOT"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Manifest missing: $MANIFEST" >&2
  echo "Run GT disparity preparation first:" >&2
  echo "  $PYTHON $PREP_SCRIPT --output-root $ROOT" >&2
  exit 1
fi

MISSING_LEFT_COUNT=$(MANIFEST="$MANIFEST" "$PYTHON" - <<'PY'
import csv
import os
from pathlib import Path

manifest = Path(os.environ["MANIFEST"])
missing = 0
with manifest.open("r", newline="", encoding="utf-8") as handle:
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

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [[ "${#GPU_IDS[@]}" -lt 4 ]]; then
  echo "Expected 4 visible GPUs, got CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}'" >&2
  exit 1
fi

pids=()
for SHARD in 0 1 2 3; do
  GPU_ID=${GPU_IDS[$SHARD]}
  LOG_PATH=$LOG_ROOT/l2r_shard_${SHARD}.log
  STATUS_PATH=$LOG_ROOT/status_l2r_shard_${SHARD}.jsonl
  echo "Launching left-to-right shard $SHARD on CUDA_VISIBLE_DEVICES=$GPU_ID"
  CUDA_VISIBLE_DEVICES=$GPU_ID "$PYTHON" "$RUN_SCRIPT" \
    --manifest "$MANIFEST" \
    --output-root "$PRED_ROOT" \
    --source-view left \
    --num-shards 4 \
    --shard-index "$SHARD" \
    --status-jsonl "$STATUS_PATH" \
    --skip-existing \
    "$@" > "$LOG_PATH" 2>&1 &
  pids+=($!)
done

FAIL=0
for PID in "${pids[@]}"; do
  if ! wait "$PID"; then
    FAIL=1
  fi
done

exit "$FAIL"
