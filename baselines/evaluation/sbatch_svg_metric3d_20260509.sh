#!/bin/bash
#SBATCH --job-name=svg_metric3d
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-preempt-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/evaluation/svg_metric3d_20260509/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_svg/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/evaluation/run_svg_metric3d_inference_20260509.py

: "${DATASET:?Set DATASET=stereo4d or argoverse}"

VARIANT=${VARIANT:-metric3d_vit_small}
METRIC3D_MODEL=${METRIC3D_MODEL:-metric3d_vit_small}
LIMIT=${LIMIT:-}
START_INDEX=${START_INDEX:-}
END_INDEX=${END_INDEX:-}
MAX_FRAMES=${MAX_FRAMES:-81}
FOCAL=${FOCAL:-800}
EXTRA_ARGS=${EXTRA_ARGS:-}

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/torch_home
export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export XDG_CACHE_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/cache

mkdir -p "${ROOT}/benchmark_model_evaluation/image_models/evaluation/svg_metric3d_20260509/slurm"

cmd=(
  "${PY}" "${SCRIPT}"
  --dataset "${DATASET}"
  --variant "${VARIANT}"
  --metric3d-model "${METRIC3D_MODEL}"
  --max-frames "${MAX_FRAMES}"
  --focal "${FOCAL}"
)

if [[ -n "${LIMIT}" ]]; then
  cmd+=(--limit "${LIMIT}")
fi

if [[ -n "${START_INDEX}" ]]; then
  cmd+=(--start-index "${START_INDEX}")
fi

if [[ -n "${END_INDEX}" ]]; then
  cmd+=(--end-index "${END_INDEX}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA_ARGS} )
  cmd+=("${extra[@]}")
fi

cd "${ROOT}"
"${cmd[@]}"
