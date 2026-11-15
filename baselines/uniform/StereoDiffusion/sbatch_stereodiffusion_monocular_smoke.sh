#!/bin/bash
#SBATCH --job-name=sdiffMono_smoke
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoDiffusion/logs/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereodiffusion/bin/python
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoDiffusion/scripts/run_stereodiffusion_oracle_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoDiffusion/logs/stereodiffusion

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoDiffusion/logs/slurm"

export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "${ROOT}"

"${PY}" "${SCRIPT}" \
  --sample-id "${SAMPLE_ID:-AssetsvilleTown__scene_003__left}" \
  --max-frames "${MAX_FRAMES:-1}" \
  --output-root "${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoDiffusion/smoke/StereoDiffusionMonocularDPT" \
  --work-root "${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoDiffusion/work/StereoDiffusionMonocularDPTSmoke" \
  --status-jsonl "${LOG_DIR}/status_monocular_smoke_${SLURM_JOB_ID}.jsonl" \
  --no-oracle-disparity \
  --overwrite-work
