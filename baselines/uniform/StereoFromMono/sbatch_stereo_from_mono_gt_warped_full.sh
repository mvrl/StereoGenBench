#!/bin/bash
#SBATCH --job-name=sfm_gt_full
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoFromMono/logs/slurm/%x_%A_%a.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_zerostereo/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/scripts/run_stereo_from_mono_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/logs/stereo_from_mono
VARIANT=${VARIANT:-StereoFromMonoGTWarpedRightBenchmarkTorch24_320x192}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/predictions/${VARIANT}}
WORK_ROOT=${WORK_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/work/${VARIANT}}
NUM_SHARDS=${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
SHARD_INDEX=${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
JOB_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/StereoFromMono/logs/slurm"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

cmd=(
  "${PY}" "${SCRIPT}"
  --stereo-input "${STEREO_INPUT:-gt_warped_right}"
  --warp-mode "${WARP_MODE:-remap}"
  --model-input-width "${MODEL_INPUT_WIDTH:-320}"
  --model-input-height "${MODEL_INPUT_HEIGHT:-192}"
  --variant "${VARIANT}"
  --output-root "${OUTPUT_ROOT}"
  --work-root "${WORK_ROOT}"
  --status-jsonl "${LOG_DIR}/status_${VARIANT}_${JOB_ID}_${SHARD_INDEX}.jsonl"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --skip-existing
  --fail-fast
)

if [[ -n "${MAX_FRAMES:-}" ]]; then
  cmd+=(--max-frames "${MAX_FRAMES}")
fi

if [[ -n "${SAMPLE_ID:-}" ]]; then
  cmd+=(--sample-id "${SAMPLE_ID}")
fi

cd "${ROOT}"
"${cmd[@]}"
