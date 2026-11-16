#!/bin/bash
#SBATCH --job-name=resall11_prepare
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append

set -euo pipefail
umask 077

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"
: "${CONFIG_SHA:?CONFIG_SHA is required}"

ALLOWED_ROOT=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723/responses/closed_loop/experiments/pending_runs/EXP-RES-ALL11-01
PY=/path/to/workspace/anaconda/envs/foundation_stereo/bin/python
CONFIG="${TEMPLATE_ROOT}/all11_resolution_config.frozen.json"
RESULT="${RUN_ROOT}/00_prepare"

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
[[ ! -e "${RESULT}" && ! -L "${RESULT}" ]] ||
    { echo "refusing to overwrite prepare output" >&2; exit 73; }

(cd "${TEMPLATE_ROOT}" && sha256sum -c TEMPLATE_SHA256SUMS)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=

"${PY}" "${TEMPLATE_ROOT}/verify_all11_contract.py" \
    --config "${CONFIG}" \
    --expected-config-sha256 "${CONFIG_SHA}"

"${PY}" "${TEMPLATE_ROOT}/prepare_all11_inventory.py" \
    --config "${CONFIG}" \
    --expected-config-sha256 "${CONFIG_SHA}" \
    --output-dir "${RESULT}"
