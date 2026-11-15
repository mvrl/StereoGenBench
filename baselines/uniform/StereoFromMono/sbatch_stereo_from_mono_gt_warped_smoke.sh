#!/bin/bash
#SBATCH --job-name=sfm_gt_smoke
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoFromMono/logs/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereo_from_mono/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/scripts/run_stereo_from_mono_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/logs/stereo_from_mono
JOB_ID=${SLURM_JOB_ID:-local}

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/logs/slurm"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

cd "${ROOT}"

"${PY}" "${SCRIPT}" \
  --sample-id "${SAMPLE_ID:-AssetsvilleTown__scene_003__left}" \
  --max-frames "${MAX_FRAMES:-1}" \
  --stereo-input "${STEREO_INPUT:-gt_warped_right}" \
  --model-input-width "${MODEL_INPUT_WIDTH:-320}" \
  --model-input-height "${MODEL_INPUT_HEIGHT:-192}" \
  --variant "${VARIANT:-StereoFromMonoGTWarpedRightSmoke}" \
  --output-root "${OUTPUT_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/predictions/StereoFromMonoGTWarpedRightSmoke}" \
  --work-root "${WORK_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/work/StereoFromMonoGTWarpedRightSmoke}" \
  --status-jsonl "${LOG_DIR}/status_gt_warped_right_smoke_${JOB_ID}.jsonl" \
  --overwrite-work \
  --fail-fast
