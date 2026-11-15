#!/bin/bash
#SBATCH --job-name=m2sG2_smoke
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/Mono2Stereo/logs/slurm/%x_%j.out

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
  --sample-id "${SAMPLE_ID:-AssetsvilleTown__scene_003__left}" \
  --max-frames "${MAX_FRAMES:-1}" \
  --base-model "${BASE_MODEL:-${ROOT}/projects/Ice_temp/OpenSourceStereoModels/weights/stereodiffusion/stable-diffusion-2-1/v2-1_768-ema-pruned.ckpt}" \
  --output-root "${ROOT}/benchmark_model_evaluation/image_models/uniform/Mono2Stereo/predictions/Mono2StereoMonocularOfficialSmoke" \
  --work-root "${ROOT}/benchmark_model_evaluation/image_models/uniform/Mono2Stereo/work/Mono2StereoMonocularOfficialSmoke" \
  --status-jsonl "${LOG_DIR}/status_monocular_official_smoke_${SLURM_JOB_ID}.jsonl" \
  --overwrite-work
