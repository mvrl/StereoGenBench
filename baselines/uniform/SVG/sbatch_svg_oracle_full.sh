#!/bin/bash
#SBATCH --job-name=svgG0_full
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/SVG/logs/slurm/%x_%A_%a.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_svg/bin/python
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/scripts/run_svg_oracle_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/logs/svg

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/logs/slurm"

export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

NUM_SHARDS=${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
SHARD_INDEX=${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}

cd "${ROOT}"

"${PY}" "${SCRIPT}" \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --skip-existing \
  --status-jsonl "${LOG_DIR}/status_oracle_inverse_depth_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${SHARD_INDEX}.jsonl" \
  "$@"
