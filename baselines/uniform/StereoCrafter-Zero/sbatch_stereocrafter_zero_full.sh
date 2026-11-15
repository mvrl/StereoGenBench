#!/bin/bash
#SBATCH --job-name=scz_full
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=96:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoCrafter-Zero/logs/slurm/%x_%A_%a.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereocrafter_zero/bin/python
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoCrafter-Zero/scripts/run_stereocrafter_zero_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoCrafter-Zero/logs/stereocrafter_zero

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoCrafter-Zero/logs/slurm"

export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export SCZ_DISABLE_XFORMERS=0

cd "${ROOT}"

"${PY}" "${SCRIPT}" \
  --num-shards "${SLURM_ARRAY_TASK_COUNT:-1}" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --skip-existing \
  --status-jsonl "${LOG_DIR}/status_single_frame_depthcrafter_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${SLURM_ARRAY_TASK_ID:-0}.jsonl"
