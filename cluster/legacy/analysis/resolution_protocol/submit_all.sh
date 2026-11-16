#!/bin/bash
# Submit the frozen CPU controls and the at-most-four-GPU Stage B chain.

set -euo pipefail
umask 077

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"
: "${EXECUTION_CONTRACT_SHA256:?EXECUTION_CONTRACT_SHA256 is required}"

ALLOWED=/path/to/workspace/projects/Ice_temp
CONTROL="${ALLOWED}/StereoGenBench_rebuttal_20260723"
PY="${CONTROL}/.venv-analysis/bin/python"
PLAN="${RUN_ROOT}/01_execution/execution_plan.json"
CONTRACT="${TEMPLATE_ROOT}/execution_contract.frozen.json"
MODEL_PREFLIGHT="${RUN_ROOT}/01_execution/model_runtime_preflight.json"
LEDGER="${RUN_ROOT}/submission_ledger.tsv"
LOGS="${RUN_ROOT}/logs"
RECOVERY_ADDENDUM_SHA256=511aad782179224f2cf19ea41e9e54e2555e0c51aaac27f4f9e546e7f113b423
RESOLUTION_CONFIG_SHA256=094f84a6c07463c0dd6d6eb54d739102c3d9c516d91fd90787ff47d083cc90e1

case "${RUN_ROOT}" in
    "${ALLOWED}"/*) ;;
    *) echo "run root is outside the allowed project root" >&2; exit 64 ;;
esac
[[ -f "${PLAN}" && -f "${MODEL_PREFLIGHT}" && -d "${TEMPLATE_ROOT}" ]] ||
    { echo "plan, model preflight, or template root is missing" >&2; exit 66; }
"${PY}" "${TEMPLATE_ROOT}/verify_execution_contract.py" \
    --contract "${CONTRACT}" \
    --expected-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --expected-run-root "${RUN_ROOT}"
mkdir -p "${LOGS}"
PLAN_SHA256="$(sha256sum "${PLAN}" | awk '{print $1}')"
MODEL_RUNTIME_PREFLIGHT_SHA256="$(
    sha256sum "${MODEL_PREFLIGHT}" | awk '{print $1}'
)"

if ! (
    set -o noclobber
    printf 'record_type\tstage\tjob_id\tdependency_or_state\n' > "${LEDGER}"
) 2>/dev/null; then
    echo "submission ledger already exists" >&2
    exit 73
fi
chmod 600 "${LEDGER}"

rollback_submissions() {
    local status="$?"
    trap - ERR INT TERM
    set +e
    if [[ "${status}" -eq 0 ]]; then
        status=130
    fi
    mapfile -t rollback_ids < <(
        awk -F '\t' '$1 == "JOB" && $3 ~ /^[0-9]+$/ {print $3}' "${LEDGER}"
    )
    for rollback_id in "${rollback_ids[@]}"; do
        scancel "${rollback_id}" >/dev/null 2>&1
        printf 'ROLLBACK\tall\t%s\tSCANCEL_REQUESTED\n' \
            "${rollback_id}" >> "${LEDGER}"
    done
    printf 'CHAIN\tall\t-\tROLLED_BACK_AFTER_SUBMISSION_ERROR\n' >> "${LEDGER}"
    exit "${status}"
}
trap rollback_submissions ERR INT TERM

submit_one() {
    local stage="$1"
    local dependency="$2"
    shift 2
    local raw
    local job_id
    if ! raw="$(sbatch --parsable "$@")"; then
        printf 'SUBMIT_FAILED\t%s\t-\t%s\n' "${stage}" "${dependency}" >> "${LEDGER}"
        return 69
    fi
    raw="${raw//$'\r'/}"
    raw="${raw//$'\n'/}"
    job_id="${raw%%;*}"
    if [[ ! "${job_id}" =~ ^[0-9]+$ ]]; then
        printf 'INVALID_JOB_ID\t%s\t-\t%s\n' "${stage}" "${dependency}" >> "${LEDGER}"
        return 65
    fi
    printf 'JOB\t%s\t%s\t%s\n' "${stage}" "${job_id}" "${dependency}" >> "${LEDGER}"
    printf '%s\n' "${job_id}"
}

printf 'CHAIN\tall\t-\tSUBMITTING\n' >> "${LEDGER}"
printf 'HASH\tPLAN\t-\t%s\n' "${PLAN_SHA256}" >> "${LEDGER}"
printf 'HASH\tEXECUTION_CONTRACT\t-\t%s\n' "${EXECUTION_CONTRACT_SHA256}" >> "${LEDGER}"
printf 'HASH\tMODEL_RUNTIME_PREFLIGHT\t-\t%s\n' \
    "${MODEL_RUNTIME_PREFLIGHT_SHA256}" >> "${LEDGER}"
printf 'LIMIT\tGPU_ARRAY_CONCURRENCY\t-\t2\n' >> "${LEDGER}"
printf 'LIMIT\tGPU_TOTAL_EXPERIMENT_CAP\t-\t4\n' >> "${LEDGER}"

CPU_EXPORT="ALL,RUN_ROOT=${RUN_ROOT},TEMPLATE_ROOT=${TEMPLATE_ROOT},EXECUTION_CONTRACT_SHA256=${EXECUTION_CONTRACT_SHA256}"
SCORER="$(submit_one SCORER_GRID none \
    --export="${CPU_EXPORT}" \
    --chdir="${RUN_ROOT}" \
    --output="${LOGS}/scorer_grid_%j.out" \
    --error="${LOGS}/scorer_grid_%j.err" \
    "${TEMPLATE_ROOT}/stage_a_scorer_grid_cpu.sbatch")"
POLICY="$(submit_one POLICY_MATRIX none \
    --export="${CPU_EXPORT}" \
    --chdir="${RUN_ROOT}" \
    --output="${LOGS}/policy_matrix_%j.out" \
    --error="${LOGS}/policy_matrix_%j.err" \
    "${TEMPLATE_ROOT}/stage_a_policy_matrix_cpu.sbatch")"

GPU_EXPORT="ALL,RUN_ROOT=${RUN_ROOT},TEMPLATE_ROOT=${TEMPLATE_ROOT},PLAN_SHA256=${PLAN_SHA256},RECOVERY_ADDENDUM_SHA256=${RECOVERY_ADDENDUM_SHA256},EXECUTION_CONTRACT_SHA256=${EXECUTION_CONTRACT_SHA256},MODEL_RUNTIME_PREFLIGHT_SHA256=${MODEL_RUNTIME_PREFLIGHT_SHA256}"
SMOKE="$(submit_one NATIVE512_SMOKE none \
    --export="${GPU_EXPORT}" \
    --chdir="${RUN_ROOT}" \
    --output="${LOGS}/native512_smoke_%A_%a.out" \
    --error="${LOGS}/native512_smoke_%A_%a.err" \
    "${TEMPLATE_ROOT}/stage_b_smoke_gpu.sbatch")"
FULL="$(submit_one NATIVE512_FULL "afterok:${SMOKE}" \
    --export="${GPU_EXPORT}" \
    --dependency="afterok:${SMOKE}" \
    --kill-on-invalid-dep=yes \
    --chdir="${RUN_ROOT}" \
    --output="${LOGS}/native512_full_%A_%a.out" \
    --error="${LOGS}/native512_full_%A_%a.err" \
    "${TEMPLATE_ROOT}/stage_b_full_gpu.sbatch")"
POST="$(submit_one NATIVE512_POST "afterany:${FULL}" \
    --export="${GPU_EXPORT},FULL_ARRAY_JOB_ID=${FULL},RESOLUTION_CONFIG_SHA256=${RESOLUTION_CONFIG_SHA256}" \
    --dependency="afterany:${FULL}" \
    --kill-on-invalid-dep=yes \
    --chdir="${RUN_ROOT}" \
    --output="${LOGS}/native512_post_%j.out" \
    --error="${LOGS}/native512_post_%j.err" \
    "${TEMPLATE_ROOT}/stage_b_postprocess_cpu.sbatch")"
SMOKE_GUARD="$(submit_one NATIVE512_SMOKE_GUARD "afterany:${SMOKE}" \
    --export="${CPU_EXPORT},SMOKE_ARRAY_JOB_ID=${SMOKE},FULL_ARRAY_JOB_ID=${FULL},POST_JOB_ID=${POST}" \
    --dependency="afterany:${SMOKE}" \
    --kill-on-invalid-dep=yes \
    --chdir="${RUN_ROOT}" \
    --output="${LOGS}/native512_smoke_guard_%j.out" \
    --error="${LOGS}/native512_smoke_guard_%j.err" \
    "${TEMPLATE_ROOT}/stage_b_smoke_guard_cpu.sbatch")"
FINAL_DEPENDENCY="afterany:${SCORER}:${POLICY}:${POST}:${SMOKE_GUARD}"
FINAL_GATE="$(submit_one FINAL_GATE "${FINAL_DEPENDENCY}" \
    --export="${CPU_EXPORT},PLAN_SHA256=${PLAN_SHA256},MODEL_RUNTIME_PREFLIGHT_SHA256=${MODEL_RUNTIME_PREFLIGHT_SHA256},SCORER_GRID_JOB_ID=${SCORER},POLICY_MATRIX_JOB_ID=${POLICY},SMOKE_ARRAY_JOB_ID=${SMOKE},FULL_ARRAY_JOB_ID=${FULL},POST_JOB_ID=${POST},SMOKE_GUARD_JOB_ID=${SMOKE_GUARD}" \
    --dependency="${FINAL_DEPENDENCY}" \
    --kill-on-invalid-dep=yes \
    --chdir="${RUN_ROOT}" \
    --output="${LOGS}/final_gate_%j.out" \
    --error="${LOGS}/final_gate_%j.err" \
    "${TEMPLATE_ROOT}/stage_final_gate_cpu.sbatch")"

trap - ERR INT TERM
printf 'CHAIN\tall\t-\tSUBMITTED\n' >> "${LEDGER}"
printf 'SCORER_GRID=%s\nPOLICY_MATRIX=%s\nSMOKE=%s\nFULL=%s\nPOST=%s\nSMOKE_GUARD=%s\nFINAL_GATE=%s\nPLAN_SHA256=%s\n' \
    "${SCORER}" "${POLICY}" "${SMOKE}" "${FULL}" "${POST}" \
    "${SMOKE_GUARD}" "${FINAL_GATE}" "${PLAN_SHA256}"
