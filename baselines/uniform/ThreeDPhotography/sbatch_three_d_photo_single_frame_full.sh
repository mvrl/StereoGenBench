#!/bin/bash
#SBATCH --job-name=3dphoto_sf
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/ThreeDPhotography/logs/slurm/%x_%A_%a.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereocrafter_zero/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/ThreeDPhotography/scripts/run_three_d_photo_single_frame_uniform.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/ThreeDPhotography/logs/three_d_photo

VARIANT=${VARIANT:-ThreeDPhotographySingleFrame}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/uniform/ThreeDPhotography/predictions/${VARIANT}}
WORK_ROOT=${WORK_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/uniform/ThreeDPhotography/work/${VARIANT}}
NUM_SHARDS=${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
SHARD_INDEX=${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
LIMIT=${LIMIT:-}
X_SHIFT=${X_SHIFT:-0.015}
Y_SHIFT=${Y_SHIFT:-0.0}
Z_SHIFT=${Z_SHIFT:-0.0}
BASELINE_SIGN=${BASELINE_SIGN:-1.0}
CALIBRATED_METRIC_DEPTH=${CALIBRATED_METRIC_DEPTH:-0}
DEPTH_SCALE=${DEPTH_SCALE:-0.01}
DEPTH_MAX_M=${DEPTH_MAX_M:-}
FAR_DEPTH_M=${FAR_DEPTH_M:-0.0}
LONGER_SIDE_LEN=${LONGER_SIDE_LEN:-960}
FRAME_INDEX=${FRAME_INDEX:-center}

mkdir -p "${LOG_DIR}" "${ROOT}/benchmark_model_evaluation/image_models/uniform/ThreeDPhotography/logs/slurm"

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

cmd=(
  "${PY}" "${SCRIPT}"
  --python "${PY}"
  --variant "${VARIANT}"
  --output-root "${OUTPUT_ROOT}"
  --work-root "${WORK_ROOT}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --frame-index "${FRAME_INDEX}"
  --x-shift "${X_SHIFT}"
  --y-shift "${Y_SHIFT}"
  --z-shift "${Z_SHIFT}"
  --baseline-sign "${BASELINE_SIGN}"
  --depth-scale "${DEPTH_SCALE}"
  --far-depth-m "${FAR_DEPTH_M}"
  --longer-side-len "${LONGER_SIDE_LEN}"
  --status-jsonl "${LOG_DIR}/status_${VARIANT}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${SHARD_INDEX}.jsonl"
  --skip-existing
)

if [[ "${CALIBRATED_METRIC_DEPTH}" == "1" ]]; then
  cmd+=(--calibrated-metric-depth)
fi

if [[ -n "${DEPTH_MAX_M}" ]]; then
  cmd+=(--depth-max-m "${DEPTH_MAX_M}")
fi

if [[ -n "${LIMIT}" ]]; then
  cmd+=(--limit "${LIMIT}")
fi

cd "${ROOT}"
"${cmd[@]}" "$@"
