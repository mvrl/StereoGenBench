#!/bin/bash
#SBATCH --job-name=eval_uniform_full
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --array=0-7
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/logs/evaluation_full/slurm/%x_%A_%a.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/anaconda/envs/foundation_stereo/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/uniform/evaluate_uniform_metrics_full.py
LOG_DIR=${ROOT}/benchmark_model_evaluation/image_models/uniform/logs/evaluation_full

: "${MODEL_NAME:?Set MODEL_NAME}"
: "${VARIANT:?Set VARIANT}"
: "${PRED_ROOT:?Set PRED_ROOT}"

NUM_SHARDS=${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
SHARD_INDEX=${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
METRIC_VALIDITY=${METRIC_VALIDITY:-target_view_aligned}
FRAME_STRIDE=${FRAME_STRIDE:-1}
MAX_FRAMES=${MAX_FRAMES:-}
HEIGHT=${HEIGHT:-480}
WIDTH=${WIDTH:-832}
METRICS=${METRICS:-psnr ssim lpips ematch p_psnr sd_gt sd_fs}
SAMPLE_ID=${SAMPLE_ID:-}
LIMIT=${LIMIT:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

mkdir -p "${LOG_DIR}/slurm" "${LOG_DIR}/${MODEL_NAME}/${VARIANT}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/torch_home
export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export XDG_CACHE_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/cache

cmd=(
  "${PY}" "${SCRIPT}"
  --model-name "${MODEL_NAME}"
  --variant "${VARIANT}"
  --pred-root "${PRED_ROOT}"
  --metric-validity "${METRIC_VALIDITY}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --frame-stride "${FRAME_STRIDE}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --metrics ${METRICS}
  --status-jsonl "${LOG_DIR}/${MODEL_NAME}/${VARIANT}/status_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${SHARD_INDEX}.jsonl"
  --skip-existing
)

if [[ -n "${MAX_FRAMES}" ]]; then
  cmd+=(--max-frames "${MAX_FRAMES}")
fi

if [[ -n "${SAMPLE_ID}" ]]; then
  cmd+=(--sample-id "${SAMPLE_ID}")
fi

if [[ -n "${LIMIT}" ]]; then
  cmd+=(--limit "${LIMIT}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA_ARGS} )
  cmd+=("${extra[@]}")
fi

cd "${ROOT}"
"${cmd[@]}" "$@"
