#!/bin/bash
#SBATCH --job-name=scene_prompt_git
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/logs/text_prompts/slurm/%x_%A_%a.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_immersepro/bin/python
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/scripts/generate_uniform_scene_text_prompts.py
MANIFEST=${ROOT}/benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/logs/text_prompts

mkdir -p "${LOG_DIR}/slurm"

export HF_HOME=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/hf_home
export TOKENIZERS_PARALLELISM=false

cd "${ROOT}"

"${PY}" "${SCRIPT}" \
  --manifest "${MANIFEST}" \
  --model-id "${MODEL_ID:-microsoft/git-base-vatex}" \
  --num-frames "${NUM_FRAMES:-6}" \
  --max-length "${MAX_LENGTH:-40}" \
  --min-length "${MIN_LENGTH:-5}" \
  --num-beams "${NUM_BEAMS:-4}" \
  --device cpu \
  --num-shards "${SLURM_ARRAY_TASK_COUNT:-1}" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --status-jsonl "${LOG_DIR}/status_git_vatex_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${SLURM_ARRAY_TASK_ID:-0}.jsonl"
