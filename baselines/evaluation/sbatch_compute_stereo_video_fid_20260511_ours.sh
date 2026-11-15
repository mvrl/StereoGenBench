#!/bin/bash
#SBATCH --job-name=stereo_fid
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-preempt-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/evaluation/logs/stereo_video_fid/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/anaconda/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/evaluation/compute_stereo_video_fid_20260511.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/evaluation/logs/stereo_video_fid

: "${DATASET_ROOT:?Set DATASET_ROOT}"
: "${PRED_DIR:?Set PRED_DIR}"
: "${MODEL_NAME:?Set MODEL_NAME}"
: "${VARIANT:?Set VARIANT}"

DATASET_NAME=${DATASET_NAME:-$(basename "${DATASET_ROOT}")}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/evaluation/stereo_video_fid_v1_current}
METADATA=${METADATA:-}
RIGHT_DIR=${RIGHT_DIR:-}
PRED_NAME_TEMPLATE=${PRED_NAME_TEMPLATE:-{left_name}}
PRED_CONCAT=${PRED_CONCAT:-0}
EVAL_FRAMES=${EVAL_FRAMES:-81}
HEIGHT=${HEIGHT:-480}
WIDTH=${WIDTH:-832}
FRAME_STRIDE=${FRAME_STRIDE:-1}
BATCH_SIZE=${BATCH_SIZE:-48}
LIMIT=${LIMIT:-}
DEVICE=${DEVICE:-cuda}
ALLOW_PARTIAL=${ALLOW_PARTIAL:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}

mkdir -p "${LOG_DIR}/slurm" "${LOG_DIR}/${DATASET_NAME}/${MODEL_NAME}/${VARIANT}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/torch_home
export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export XDG_CACHE_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/cache

cmd=(
  "${PY}" "${SCRIPT}"
  --dataset-root "${DATASET_ROOT}"
  --pred-dir "${PRED_DIR}"
  --model-name "${MODEL_NAME}"
  --variant "${VARIANT}"
  --dataset-name "${DATASET_NAME}"
  --pred-name-template "${PRED_NAME_TEMPLATE}"
  --eval-frames "${EVAL_FRAMES}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --frame-stride "${FRAME_STRIDE}"
  --batch-size "${BATCH_SIZE}"
  --device "${DEVICE}"
  --output-root "${OUTPUT_ROOT}"
)

if [[ -n "${METADATA}" ]]; then
  cmd+=(--metadata "${METADATA}")
fi

if [[ -n "${RIGHT_DIR}" ]]; then
  cmd+=(--right-dir "${RIGHT_DIR}")
fi

if [[ "${PRED_CONCAT}" == "1" || "${PRED_CONCAT}" == "true" || "${PRED_CONCAT}" == "TRUE" ]]; then
  cmd+=(--pred-concat)
fi

if [[ -n "${LIMIT}" ]]; then
  cmd+=(--limit "${LIMIT}")
fi

if [[ "${ALLOW_PARTIAL}" == "1" || "${ALLOW_PARTIAL}" == "true" || "${ALLOW_PARTIAL}" == "TRUE" ]]; then
  cmd+=(--allow-partial)
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA_ARGS} )
  cmd+=("${extra[@]}")
fi

cd "${ROOT}"
"${cmd[@]}"
