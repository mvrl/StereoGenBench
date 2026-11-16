#!/bin/bash
#SBATCH --job-name=resall11_score
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-263%16
#SBATCH --no-requeue
#SBATCH --open-mode=append

set -euo pipefail
umask 077

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"
: "${CONFIG_SHA:?CONFIG_SHA is required}"
: "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

ALLOWED_ROOT=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723/responses/closed_loop/experiments/pending_runs/EXP-RES-ALL11-01
PY=/path/to/workspace/anaconda/envs/foundation_stereo/bin/python
CONFIG="${TEMPLATE_ROOT}/all11_resolution_config.frozen.json"
PREPARE="${RUN_ROOT}/00_prepare"
SCORES="${RUN_ROOT}/10_scores"

ALLOWED_CANONICAL="$(realpath -m -- "${ALLOWED_ROOT}")"
RUN_CANONICAL="$(realpath -m -- "${RUN_ROOT}")"
[[ "${RUN_ROOT}" == "${RUN_CANONICAL}" ]] ||
    { echo "RUN_ROOT is not canonical" >&2; exit 64; }
[[ "$(dirname -- "${RUN_CANONICAL}")" == "${ALLOWED_CANONICAL}" ]] ||
    { echo "RUN_ROOT is not a direct child of the frozen allowed root" >&2; exit 64; }
[[ ! -L "${ALLOWED_ROOT}" ]] ||
    { echo "the frozen allowed root must not be a symlink" >&2; exit 64; }
[[ -d "${RUN_ROOT}" && ! -L "${RUN_ROOT}" ]] ||
    { echo "RUN_ROOT is missing or invalid" >&2; exit 66; }
[[ -d "${TEMPLATE_ROOT}" && ! -L "${TEMPLATE_ROOT}" ]] ||
    { echo "TEMPLATE_ROOT is missing or invalid" >&2; exit 66; }
[[ "$(realpath -m -- "${TEMPLATE_ROOT}")" == "${RUN_ROOT}/template_snapshot" ]] ||
    { echo "TEMPLATE_ROOT is not the run-owned snapshot" >&2; exit 64; }
[[ -f "${PREPARE}/INVENTORY_COMPLETION.json" ]] ||
    { echo "inventory completion is missing" >&2; exit 66; }
[[ -d "${SCORES}/tasks" && ! -L "${SCORES}/tasks" ]] ||
    { echo "score-task root is missing or invalid" >&2; exit 66; }

(cd "${TEMPLATE_ROOT}" && sha256sum -c TEMPLATE_SHA256SUMS)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=

"${PY}" "${TEMPLATE_ROOT}/run_all11_score_task.py" \
    --config "${CONFIG}" \
    --expected-config-sha256 "${CONFIG_SHA}" \
    --prepare-dir "${PREPARE}" \
    --scores-dir "${SCORES}" \
    --task-id "${SLURM_ARRAY_TASK_ID}"
