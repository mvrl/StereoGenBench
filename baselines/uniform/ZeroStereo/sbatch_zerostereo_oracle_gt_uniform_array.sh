#!/bin/bash
#SBATCH --job-name=zstereoGT_l2r
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/ZeroStereo/logs/slurm/%x_%A_%a.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/ZeroStereo/logs/slurm/%x_%A_%a.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/ZeroStereo
PYTHON=${PYTHON:-/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_zerostereo/bin/python}
RUNNER=$ROOT/scripts/run_zerostereo_oracle_uniform.py
MANIFEST=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv
REPO=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/repos/ZeroStereo
STEREOGEN=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/weights/zerostereo/StereoGen
OUT_ROOT=${OUT_ROOT:-$ROOT/predictions/ZeroStereoOracleGT}
WORK_ROOT=${WORK_ROOT:-$ROOT/work/ZeroStereoOracleGT}
LOG_ROOT=$ROOT/logs/zerostereo

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$OUT_ROOT" "$WORK_ROOT"

NUM_SHARDS=${NUM_SHARDS:-4}
SHARD_INDEX=${SLURM_ARRAY_TASK_ID:-0}
CHUNK_SAMPLES=${CHUNK_SAMPLES:-4}
MAX_FRAMES=${MAX_FRAMES:-81}

if (( SHARD_INDEX < 0 || SHARD_INDEX >= NUM_SHARDS )); then
  echo "Invalid shard index $SHARD_INDEX for NUM_SHARDS=$NUM_SHARDS" >&2
  exit 1
fi

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

LOG=$LOG_ROOT/oracle_gt_shard_${SHARD_INDEX}_${SLURM_JOB_ID}.log
STATUS=$LOG_ROOT/status_oracle_gt_shard_${SHARD_INDEX}_${SLURM_JOB_ID}.jsonl

echo "ZeroStereo oracle GT disparity uniform left-to-right"
echo "  shard: $SHARD_INDEX / $NUM_SHARDS"
echo "  python: $PYTHON"
echo "  repo: $REPO"
echo "  weights: $STEREOGEN"
echo "  output: $OUT_ROOT"
echo "  work: $WORK_ROOT"
echo "  chunk_samples: $CHUNK_SAMPLES"
echo "  max_frames: $MAX_FRAMES"
echo "  log: $LOG"

"$PYTHON" "$RUNNER" \
  --manifest "$MANIFEST" \
  --output-root "$OUT_ROOT" \
  --work-root "$WORK_ROOT" \
  --repo "$REPO" \
  --python "$PYTHON" \
  --stereogen-weights "$STEREOGEN" \
  --source-view left \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD_INDEX" \
  --chunk-samples "$CHUNK_SAMPLES" \
  --max-frames "$MAX_FRAMES" \
  --status-jsonl "$STATUS" \
  --skip-existing \
  "$@" > "$LOG" 2>&1
