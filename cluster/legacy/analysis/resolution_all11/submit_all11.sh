#!/bin/bash
# Submit the immutable CPU-only all-11 scorer chain.

set -euo pipefail
set -o noclobber
umask 077

: "${RUN_ROOT:?Set RUN_ROOT to a new child of the frozen experiment root}"

ALLOWED_ROOT=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723/responses/closed_loop/experiments/pending_runs/EXP-RES-ALL11-01
SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SUBMITTED_JOBS=()
SUBMISSION_SUCCEEDED=false

rollback_submissions() {
    EXIT_CODE=$?
    trap - EXIT
    if [[ "${SUBMISSION_SUCCEEDED}" != true && "${#SUBMITTED_JOBS[@]}" -gt 0 ]]; then
        for JOB_ID in "${SUBMITTED_JOBS[@]}"; do
            scancel "${JOB_ID}" >/dev/null 2>&1 || true
        done
        if [[ -n "${JOURNAL:-}" && -f "${JOURNAL}" ]]; then
            printf 'rollback\t%s\t-\t%s\n' \
                "${SUBMITTED_JOBS[*]}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
                >> "${JOURNAL}" || true
        fi
    fi
    exit "${EXIT_CODE}"
}
trap rollback_submissions EXIT

ALLOWED_CANONICAL="$(realpath -m -- "${ALLOWED_ROOT}")"
RUN_CANONICAL="$(realpath -m -- "${RUN_ROOT}")"
[[ "$(dirname -- "${RUN_CANONICAL}")" == "${ALLOWED_CANONICAL}" ]] ||
    { echo "RUN_ROOT must be a direct child of the frozen allowed root" >&2; exit 64; }
[[ "$(basename -- "${RUN_CANONICAL}")" != "." && "$(basename -- "${RUN_CANONICAL}")" != ".." ]] ||
    { echo "RUN_ROOT has an unsafe basename" >&2; exit 64; }
[[ ! -L "${ALLOWED_ROOT}" ]] ||
    { echo "the frozen allowed root must not be a symlink" >&2; exit 64; }
RUN_ROOT="${RUN_CANONICAL}"
[[ ! -e "${RUN_ROOT}" && ! -L "${RUN_ROOT}" ]] ||
    { echo "refusing to reuse an existing RUN_ROOT" >&2; exit 73; }
[[ -f "${SOURCE_ROOT}/TEMPLATE_SHA256SUMS" ]] ||
    { echo "TEMPLATE_SHA256SUMS is missing" >&2; exit 66; }

(cd "${SOURCE_ROOT}" && sha256sum -c TEMPLATE_SHA256SUMS)
mkdir -p "${ALLOWED_CANONICAL}"
mkdir "${RUN_ROOT}"
mkdir "${RUN_ROOT}/logs"
mkdir "${RUN_ROOT}/10_scores"
mkdir "${RUN_ROOT}/10_scores/tasks"
mkdir "${RUN_ROOT}/template_snapshot"

while read -r DIGEST RELATIVE_PATH; do
    [[ -n "${DIGEST}" && -n "${RELATIVE_PATH}" ]] || continue
    RELATIVE_PATH="${RELATIVE_PATH#\*}"
    [[ "${RELATIVE_PATH}" != /* && "${RELATIVE_PATH}" != *".."* ]] ||
        { echo "unsafe path in TEMPLATE_SHA256SUMS" >&2; exit 65; }
    [[ -f "${SOURCE_ROOT}/${RELATIVE_PATH}" && ! -L "${SOURCE_ROOT}/${RELATIVE_PATH}" ]] ||
        { echo "template source is missing, non-regular, or a symlink" >&2; exit 66; }
    mkdir -p "${RUN_ROOT}/template_snapshot/$(dirname "${RELATIVE_PATH}")"
    cp -p -- "${SOURCE_ROOT}/${RELATIVE_PATH}" \
        "${RUN_ROOT}/template_snapshot/${RELATIVE_PATH}"
done < "${SOURCE_ROOT}/TEMPLATE_SHA256SUMS"
cp -p -- "${SOURCE_ROOT}/TEMPLATE_SHA256SUMS" \
    "${RUN_ROOT}/template_snapshot/TEMPLATE_SHA256SUMS"

TEMPLATE_ROOT="${RUN_ROOT}/template_snapshot"
(cd "${TEMPLATE_ROOT}" && sha256sum -c TEMPLATE_SHA256SUMS)
CONFIG_SHA="$(
    awk '$2 == "all11_resolution_config.frozen.json" {print $1}' \
        "${TEMPLATE_ROOT}/TEMPLATE_SHA256SUMS"
)"
[[ "${#CONFIG_SHA}" -eq 64 ]] ||
    { echo "cannot resolve the frozen config SHA-256" >&2; exit 65; }

JOURNAL="${RUN_ROOT}/submission.tsv"
printf 'stage\tjob_id\tdependency\tsubmitted_utc\n' > "${JOURNAL}"

PREPARE_RAW="$(
    sbatch --parsable \
        --chdir="${RUN_ROOT}" \
        --output="${RUN_ROOT}/logs/prepare_%j.out" \
        --error="${RUN_ROOT}/logs/prepare_%j.err" \
        --export=ALL,RUN_ROOT="${RUN_ROOT}",TEMPLATE_ROOT="${TEMPLATE_ROOT}",CONFIG_SHA="${CONFIG_SHA}" \
        "${TEMPLATE_ROOT}/prepare_all11_cpu.sbatch"
)"
PREPARE_JOB="${PREPARE_RAW%%;*}"
[[ "${PREPARE_JOB}" =~ ^[0-9]+$ ]] ||
    { echo "sbatch returned an invalid prepare job ID" >&2; exit 69; }
SUBMITTED_JOBS+=("${PREPARE_JOB}")
printf 'prepare\t%s\t-\t%s\n' \
    "${PREPARE_JOB}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "${JOURNAL}"

SCORE_RAW="$(
    sbatch --parsable \
        --dependency="afterok:${PREPARE_JOB}" \
        --kill-on-invalid-dep=yes \
        --chdir="${RUN_ROOT}" \
        --output="${RUN_ROOT}/logs/score_%A_%a.out" \
        --error="${RUN_ROOT}/logs/score_%A_%a.err" \
        --export=ALL,RUN_ROOT="${RUN_ROOT}",TEMPLATE_ROOT="${TEMPLATE_ROOT}",CONFIG_SHA="${CONFIG_SHA}" \
        "${TEMPLATE_ROOT}/score_all11_cpu_array.sbatch"
)"
SCORE_JOB="${SCORE_RAW%%;*}"
[[ "${SCORE_JOB}" =~ ^[0-9]+$ ]] ||
    { echo "sbatch returned an invalid score-array job ID" >&2; exit 69; }
SUBMITTED_JOBS+=("${SCORE_JOB}")
printf 'score_array\t%s\tafterok:%s\t%s\n' \
    "${SCORE_JOB}" "${PREPARE_JOB}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >> "${JOURNAL}"

MERGE_RAW="$(
    sbatch --parsable \
        --dependency="afterany:${SCORE_JOB}" \
        --chdir="${RUN_ROOT}" \
        --output="${RUN_ROOT}/logs/merge_%j.out" \
        --error="${RUN_ROOT}/logs/merge_%j.err" \
        --export=ALL,RUN_ROOT="${RUN_ROOT}",TEMPLATE_ROOT="${TEMPLATE_ROOT}",CONFIG_SHA="${CONFIG_SHA}" \
        "${TEMPLATE_ROOT}/merge_finalize_all11_cpu.sbatch"
)"
MERGE_JOB="${MERGE_RAW%%;*}"
[[ "${MERGE_JOB}" =~ ^[0-9]+$ ]] ||
    { echo "sbatch returned an invalid merge job ID" >&2; exit 69; }
SUBMITTED_JOBS+=("${MERGE_JOB}")
printf 'merge_finalize\t%s\tafterany:%s\t%s\n' \
    "${MERGE_JOB}" "${SCORE_JOB}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >> "${JOURNAL}"

SUBMISSION_SUCCEEDED=true
trap - EXIT
printf 'submitted prepare=%s score_array=%s merge_finalize=%s run_root=%s\n' \
    "${PREPARE_JOB}" "${SCORE_JOB}" "${MERGE_JOB}" "${RUN_ROOT}"
