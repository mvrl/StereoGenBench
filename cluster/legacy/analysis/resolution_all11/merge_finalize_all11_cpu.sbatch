#!/bin/bash
#SBATCH --job-name=resall11_merge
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
PREPARE="${RUN_ROOT}/00_prepare"
SCORES="${RUN_ROOT}/10_scores"
MERGED="${RUN_ROOT}/20_merged"
FINAL="${RUN_ROOT}/RESOLUTION_ALL11_COMPLETION.json"
INCOMPLETE="${RUN_ROOT}/RESOLUTION_ALL11_INCOMPLETE.json"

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
[[ ! -e "${MERGED}" && ! -L "${MERGED}" ]] ||
    { echo "refusing to overwrite merge output" >&2; exit 73; }
[[ ! -e "${FINAL}" && ! -L "${FINAL}" ]] ||
    { echo "refusing to overwrite final completion" >&2; exit 73; }
[[ ! -e "${INCOMPLETE}" && ! -L "${INCOMPLETE}" ]] ||
    { echo "refusing to overwrite incomplete record" >&2; exit 73; }

(cd "${TEMPLATE_ROOT}" && sha256sum -c TEMPLATE_SHA256SUMS)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=

set +e
"${PY}" "${TEMPLATE_ROOT}/merge_all11_scores.py" \
    --config "${CONFIG}" \
    --expected-config-sha256 "${CONFIG_SHA}" \
    --prepare-dir "${PREPARE}" \
    --scores-dir "${SCORES}" \
    --output-dir "${MERGED}"
MERGE_EXIT=$?
set -e
if [[ "${MERGE_EXIT}" -ne 0 ]]; then
    "${PY}" "${TEMPLATE_ROOT}/record_all11_failure.py" \
        --config "${CONFIG}" \
        --expected-config-sha256 "${CONFIG_SHA}" \
        --run-root "${RUN_ROOT}" \
        --failed-stage merge \
        --exit-code "${MERGE_EXIT}" \
        --output "${INCOMPLETE}"
    exit "${MERGE_EXIT}"
fi

set +e
"${PY}" "${TEMPLATE_ROOT}/finalize_all11_tranche.py" \
    --config "${CONFIG}" \
    --expected-config-sha256 "${CONFIG_SHA}" \
    --template-root "${TEMPLATE_ROOT}" \
    --prepare-dir "${PREPARE}" \
    --scores-dir "${SCORES}" \
    --merged-dir "${MERGED}" \
    --submission-journal "${RUN_ROOT}/submission.tsv" \
    --output "${FINAL}"
FINALIZE_EXIT=$?
set -e
if [[ "${FINALIZE_EXIT}" -ne 0 ]]; then
    "${PY}" "${TEMPLATE_ROOT}/record_all11_failure.py" \
        --config "${CONFIG}" \
        --expected-config-sha256 "${CONFIG_SHA}" \
        --run-root "${RUN_ROOT}" \
        --failed-stage finalize \
        --exit-code "${FINALIZE_EXIT}" \
        --output "${INCOMPLETE}"
    exit "${FINALIZE_EXIT}"
fi
