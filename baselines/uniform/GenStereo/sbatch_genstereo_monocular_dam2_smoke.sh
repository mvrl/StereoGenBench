#!/bin/bash
#SBATCH --job-name=genstereo_mono_smoke
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/GenStereo
PYTHON=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
RUN_SCRIPT=$ROOT/run_genstereo_uniform_monocular_dam2.py
MANIFEST=$ROOT/manifests/uniform_left_right_views.csv
PRED_ROOT=$ROOT/smoke/GenStereoMonocularDAM2Scale015
LOG_ROOT=$ROOT/logs/genstereo_monocular_smoke

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$PRED_ROOT"

"$PYTHON" "$RUN_SCRIPT" \
  --manifest "$MANIFEST" \
  --output-root "$PRED_ROOT" \
  --source-view left \
  --num-shards 1 \
  --shard-index 0 \
  --limit 1 \
  --max-frames 1 \
  --status-jsonl "$LOG_ROOT/status_${SLURM_JOB_ID}.jsonl" \
  --fail-fast \
  "$@"
