#!/bin/bash
#SBATCH --job-name=stereo_fvd
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-preempt-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/evaluation/logs/stereo_video_fvd/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/anaconda/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/evaluation/compute_stereo_video_fvd_20260511.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/evaluation/logs/stereo_video_fvd

: "${DATASET_ROOT:?Set DATASET_ROOT}"
: "${PRED_DIR:?Set PRED_DIR}"
: "${MODEL_NAME:?Set MODEL_NAME}"
: "${VARIANT:?Set VARIANT}"

DATASET_NAME=${DATASET_NAME:-$(basename "${DATASET_ROOT}")}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/benchmark_model_evaluation/image_models/evaluation/stereo_video_fvd_i3d_v1_current}
METADATA=${METADATA:-}
RIGHT_DIR=${RIGHT_DIR:-}
PRED_NAME_TEMPLATE=${PRED_NAME_TEMPLATE:-{left_name}}
PRED_CONCAT=${PRED_CONCAT:-0}
EVAL_FRAMES=${EVAL_FRAMES:-81}
FRAME_STRIDE=${FRAME_STRIDE:-1}
I3D_CACHE_DIR=${I3D_CACHE_DIR:-${ROOT}/projects/ECCV/EVAL/pretrained_models}
I3D_CLIP_STRIDE=${I3D_CLIP_STRIDE:-4}
I3D_CLIP_MODE=${I3D_CLIP_MODE:-first}
CLIP_BATCH_SIZE=${CLIP_BATCH_SIZE:-16}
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
  --frame-stride "${FRAME_STRIDE}"
  --i3d-cache-dir "${I3D_CACHE_DIR}"
  --i3d-clip-stride "${I3D_CLIP_STRIDE}"
  --i3d-clip-mode "${I3D_CLIP_MODE}"
  --clip-batch-size "${CLIP_BATCH_SIZE}"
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
