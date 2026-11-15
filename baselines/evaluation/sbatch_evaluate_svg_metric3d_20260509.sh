#!/bin/bash
#SBATCH --job-name=eval_svg_metric3d
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-preempt-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/evaluation/svg_metric3d_20260509/slurm/%x_%j.out

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
PY=${PY:-${ROOT}/anaconda/bin/python}
METRICS_PY=${METRICS_PY:-${ROOT}/anaconda/envs/foundation_stereo/bin/python}
SCRIPT=${ROOT}/benchmark_model_evaluation/image_models/evaluation/evaluate_svg_metric3d_results_20260509.py

VARIANT=${VARIANT:-metric3d_vit_small}
DATASETS=${DATASETS:-stereo4d argoverse}
EXTRA_ARGS=${EXTRA_ARGS:-}

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/torch_home
export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export XDG_CACHE_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/cache
export METRICS_PY

mkdir -p "${ROOT}/benchmark_model_evaluation/image_models/evaluation/svg_metric3d_20260509/slurm"

# shellcheck disable=SC2206
dataset_args=( ${DATASETS} )

cmd=(
  "${PY}" "${SCRIPT}"
  --datasets "${dataset_args[@]}"
  --variant "${VARIANT}"
)

if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA_ARGS} )
  cmd+=("${extra[@]}")
fi

cd "${ROOT}"
"${cmd[@]}"
