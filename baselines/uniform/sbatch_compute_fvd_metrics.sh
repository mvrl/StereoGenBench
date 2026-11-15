#!/bin/bash
#SBATCH --job-name=fvd_metrics
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/logs/fvd/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/anaconda/envs/foundation_stereo/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/compute_fvd_metrics.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/logs/fvd

: "${MODEL_NAME:?Set MODEL_NAME}"
: "${VARIANT:?Set VARIANT}"
: "${PRED_ROOT:?Set PRED_ROOT}"
: "${MANIFEST:?Set MANIFEST}"
: "${SPLIT:?Set SPLIT}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"

FRAME_STRIDE=${FRAME_STRIDE:-1}
MAX_FRAMES=${MAX_FRAMES:-}
I3D_CACHE_DIR=${I3D_CACHE_DIR:-${ROOT}/projects/ECCV/EVAL/pretrained_models}
I3D_CLIP_STRIDE=${I3D_CLIP_STRIDE:-4}
CLIP_BATCH_SIZE=${CLIP_BATCH_SIZE:-16}
EXTRA_ARGS=${EXTRA_ARGS:-}

mkdir -p "${LOG_DIR}/slurm" "${LOG_DIR}/${SPLIT}/${MODEL_NAME}/${VARIANT}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/torch_home
export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export XDG_CACHE_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/cache

cmd=(
  "${PY}" "${SCRIPT}"
  --manifest "${MANIFEST}"
  --pred-root "${PRED_ROOT}"
  --model-name "${MODEL_NAME}"
  --variant "${VARIANT}"
  --split "${SPLIT}"
  --output-root "${OUTPUT_ROOT}"
  --frame-stride "${FRAME_STRIDE}"
  --i3d-cache-dir "${I3D_CACHE_DIR}"
  --i3d-clip-stride "${I3D_CLIP_STRIDE}"
  --clip-batch-size "${CLIP_BATCH_SIZE}"
  --allow-partial
)

if [[ -n "${MAX_FRAMES}" ]]; then
  cmd+=(--max-frames "${MAX_FRAMES}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA_ARGS} )
  cmd+=("${extra[@]}")
fi

cd "${ROOT}"
"${cmd[@]}"
