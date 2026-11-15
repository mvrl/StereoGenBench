#!/bin/bash
#SBATCH --job-name=svgG0_smoke
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/SVG/logs/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_svg/bin/python
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/scripts/run_svg_oracle_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/logs/svg

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/logs/slurm"

export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "${ROOT}"

"${PY}" "${SCRIPT}" \
  --sample-id "${SAMPLE_ID:-AssetsvilleTown__scene_003__left}" \
  --max-chunks "${MAX_CHUNKS:-1}" \
  --num-inference-steps "${SVG_STEPS:-8}" \
  --resample "${SVG_RESAMPLE:-1}" \
  --last-view-resample "${SVG_LAST_VIEW_RESAMPLE:-1}" \
  --stage2-resample "${SVG_STAGE2_RESAMPLE:-1}" \
  --output-root "${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/predictions/SVGOracleInverseDepthSmoke" \
  --work-root "${ROOT}/benchmark_model_evaluation/image_models/uniform/SVG/work/SVGOracleInverseDepthSmoke" \
  --status-jsonl "${LOG_DIR}/status_oracle_inverse_depth_smoke_${SLURM_JOB_ID}.jsonl" \
  --overwrite-work
