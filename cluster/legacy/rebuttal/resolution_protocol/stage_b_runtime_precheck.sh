#!/bin/bash
# Verify the hash-bound execution contract and task software environment.

set -euo pipefail
umask 077

: "${PHASE:?PHASE must be smoke or full}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${PLAN_SHA256:?PLAN_SHA256 is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"
: "${EXECUTION_CONTRACT_SHA256:?EXECUTION_CONTRACT_SHA256 is required}"
: "${MODEL_RUNTIME_PREFLIGHT_SHA256:?MODEL_RUNTIME_PREFLIGHT_SHA256 is required}"
: "${SLURM_ARRAY_TASK_ID:?must run as a Slurm array}"
: "${SLURM_ARRAY_JOB_ID:?must run as a Slurm array}"

CONTROL=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723
ALLOWED=/path/to/workspace/projects/Ice_temp
ANALYSIS_PY="${CONTROL}/.venv-analysis/bin/python"
GEN_PY=/path/to/workspace/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
ZERO_PY=/path/to/workspace/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_zerostereo/bin/python
PLAN="${RUN_ROOT}/01_execution/execution_plan.json"
PREFLIGHT="${RUN_ROOT}/01_execution/model_runtime_preflight.json"
CONTRACT="${TEMPLATE_ROOT}/execution_contract.frozen.json"

case "${RUN_ROOT}" in
    "${ALLOWED}"/*) ;;
    *) echo "run root is outside the allowed project root" >&2; exit 64 ;;
esac

"${ANALYSIS_PY}" "${TEMPLATE_ROOT}/verify_execution_contract.py" \
    --contract "${CONTRACT}" \
    --expected-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --expected-run-root "${RUN_ROOT}"

mapfile -t SPEC < <(
    "${ANALYSIS_PY}" \
        "${CONTROL}/analysis/server_rebuttal/get_resolution_method_task_spec.py" \
        --plan "${PLAN}" \
        --expected-plan-sha256 "${PLAN_SHA256}" \
        --phase "${PHASE}" \
        --task-id "${SLURM_ARRAY_TASK_ID}" \
        --run-root "${RUN_ROOT}" \
        --allowed-write-root "${ALLOWED}"
)
[[ "${#SPEC[@]}" -eq 23 ]] ||
    { echo "invalid runtime-precheck task specification" >&2; exit 65; }
METHOD="${SPEC[0]}"
if [[ "${METHOD}" == "GenStereo" ]]; then
    METHOD_PY="${GEN_PY}"
elif [[ "${METHOD}" == "ZeroStereo" ]]; then
    METHOD_PY="${ZERO_PY}"
else
    echo "unexpected runtime-precheck method" >&2
    exit 66
fi
ATTEMPT="${SLURM_ARRAY_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
OUTPUT="${RUN_ROOT}/01_execution/runtime_checks/${PHASE}_task_${SLURM_ARRAY_TASK_ID}_attempt_${ATTEMPT}.json"
"${METHOD_PY}" "${TEMPLATE_ROOT}/verify_task_runtime_environment.py" \
    --preflight "${PREFLIGHT}" \
    --expected-preflight-sha256 "${MODEL_RUNTIME_PREFLIGHT_SHA256}" \
    --method "${METHOD}" \
    --output "${OUTPUT}"
