#!/bin/bash
#SBATCH --job-name=m2sG2_full
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=96:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/Mono2Stereo/logs/slurm/%x_%A_%a.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_mono2stereo/bin/python
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/Mono2Stereo/scripts/run_mono2stereo_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/Mono2Stereo/logs/mono2stereo

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/Mono2Stereo/logs/slurm"

export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "${ROOT}"

"${PY}" "${SCRIPT}" \
  --num-shards "${SLURM_ARRAY_TASK_COUNT:-1}" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --base-model "${BASE_MODEL:-${ROOT}/projects/Ice_temp/OpenSourceStereoModels/weights/stereodiffusion/stable-diffusion-2-1/v2-1_768-ema-pruned.ckpt}" \
  --skip-existing \
  --status-jsonl "${LOG_DIR}/status_monocular_official_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${SLURM_ARRAY_TASK_ID:-0}.jsonl"
