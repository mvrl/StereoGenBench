#!/bin/bash
#SBATCH --job-name=genstereo_mono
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
RUN_SCRIPT=$ROOT/run_genstereo_uniform_monocular_dam2.py
MANIFEST=$ROOT/manifests/uniform_left_right_views.csv
PRED_ROOT=$ROOT/predictions/GenStereoMonocularDAM2Scale015
LOG_ROOT=$ROOT/logs/genstereo_monocular

mkdir -p "$LOG_ROOT" "$ROOT/logs/slurm" "$PRED_ROOT"

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [[ "${#GPU_IDS[@]}" -lt 4 ]]; then
  echo "Expected 4 visible GPUs, got CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}'" >&2
  exit 1
fi

pids=()
for SHARD in 0 1 2 3; do
  GPU_ID=${GPU_IDS[$SHARD]}
  LOG_PATH=$LOG_ROOT/mono_dam2_shard_${SHARD}_${SLURM_JOB_ID}.log
  STATUS_PATH=$LOG_ROOT/status_mono_dam2_shard_${SHARD}_${SLURM_JOB_ID}.jsonl
  echo "Launching GenStereo monocular DAM2 shard $SHARD on CUDA_VISIBLE_DEVICES=$GPU_ID"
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
