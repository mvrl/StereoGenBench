#!/bin/bash
#SBATCH --job-name=spilot_smoke
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoPilot/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoPilot/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoPilot
PYTHON=${PYTHON:-/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereopilot_clean_20260420/bin/python}
RUNNER=$ROOT/scripts/run_stereopilot_uniform.py
MANIFEST=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv
CONFIG=$ROOT/configs/stereopilot_local.toml
LOG_ROOT=$ROOT/logs/stereopilot
OUT_ROOT=$ROOT/predictions/StereoPilot_smoke

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$OUT_ROOT"

SAMPLE_VIEW_ID=${SAMPLE_VIEW_ID:-AssetsvilleTown__scene_003__left}
PROMPT=${PROMPT:-a stereo video}
DOMAIN_LABEL=${DOMAIN_LABEL:-0}
SEED=${SEED:-42}
LOG=$LOG_ROOT/smoke_${SLURM_JOB_ID}.log
STATUS=$LOG_ROOT/status_smoke_${SLURM_JOB_ID}.jsonl

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

"$PYTHON" "$RUNNER" \
  --manifest "$MANIFEST" \
  --config "$CONFIG" \
  --output-root "$OUT_ROOT" \
  --status-jsonl "$STATUS" \
  --sample-view-ids "$SAMPLE_VIEW_ID" \
  --source-view left \
  --prompt "$PROMPT" \
  --domain-label "$DOMAIN_LABEL" \
  --seed "$SEED" \
  --device cuda:0 \
  --skip-existing \
  --write-sbs \
  "$@" > "$LOG" 2>&1
