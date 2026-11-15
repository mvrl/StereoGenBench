#!/bin/bash
# Shared fail-closed body for the smoke and full Stage B GPU arrays.

set -euo pipefail
umask 077

: "${PHASE:?PHASE must be smoke or full}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${PLAN_SHA256:?PLAN_SHA256 is required}"
: "${SLURM_ARRAY_TASK_ID:?must run as a Slurm array}"
: "${SLURM_ARRAY_JOB_ID:?must run as a Slurm array}"

CONTROL=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/StereoGenBench_rebuttal_20260723
ALLOWED_WRITE_ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp
DATASET=/storage1/fs1/jacobsn/Active/user_f.qiao/datasets/stereo_benchmark
ANALYSIS_PY="${CONTROL}/.venv-analysis/bin/python"
GEN_PY=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
ZERO_PY=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_zerostereo/bin/python
PLAN="${RUN_ROOT}/01_execution/execution_plan.json"

mapfile -t SPEC < <(
    "${ANALYSIS_PY}" \
        "${CONTROL}/analysis/server_rebuttal/get_resolution_method_task_spec.py" \
        --plan "${PLAN}" \
        --expected-plan-sha256 "${PLAN_SHA256}" \
        --phase "${PHASE}" \
        --task-id "${SLURM_ARRAY_TASK_ID}" \
        --run-root "${RUN_ROOT}" \
        --allowed-write-root "${ALLOWED_WRITE_ROOT}"
)
if [[ "${#SPEC[@]}" -ne 23 ]]; then
    echo "Invalid resolution-method task specification" >&2
    exit 65
fi
METHOD="${SPEC[0]}"
VARIANT="${SPEC[1]}"
BASE_SEED="${SPEC[2]}"
SHARD_INDEX="${SPEC[3]}"
SAMPLE_COUNT="${SPEC[4]}"
SELECTION_FILE="${SPEC[5]}"
SCORING_MANIFEST="${SPEC[10]}"
PATH_MAP="${SPEC[12]}"
PATH_MAP_SHA256="${SPEC[13]}"
GEOMETRY="${SPEC[14]}"
GEOMETRY_SHA256="${SPEC[15]}"
GEN_RUNNER="${SPEC[17]}"
GEN_RUNNER_SHA256="${SPEC[18]}"
ZERO_RUNNER="${SPEC[19]}"
ZERO_RUNNER_SHA256="${SPEC[20]}"
ZERO_LAUNCHER_SHA256="${SPEC[22]}"

if [[ "${PHASE}" == "smoke" ]]; then
    PHASE_DIR=02_smoke
elif [[ "${PHASE}" == "full" ]]; then
    PHASE_DIR=03_full
else
    echo "Unexpected phase: ${PHASE}" >&2
    exit 64
fi
ATTEMPT="${SLURM_ARRAY_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
TASK_ROOT="${RUN_ROOT}/${PHASE_DIR}/task_${SLURM_ARRAY_TASK_ID}/attempt_${ATTEMPT}"
CACHE_ROOT="${RUN_ROOT}/cache/${PHASE}/task_${SLURM_ARRAY_TASK_ID}/attempt_${ATTEMPT}"
mkdir -p \
    "${TASK_ROOT}/predictions/${METHOD}" \
    "${TASK_ROOT}/provenance/${METHOD}" \
    "${TASK_ROOT}/status" \
    "${TASK_ROOT}/environment" \
    "${TASK_ROOT}/hydra" \
    "${TASK_ROOT}/zerostereo_io" \
    "${TASK_ROOT}/metrics" \
    "${CACHE_ROOT}/tmp" \
    "${CACHE_ROOT}/hf" \
    "${CACHE_ROOT}/torch" \
    "${CACHE_ROOT}/xdg" \
    "${CACHE_ROOT}/matplotlib" \
    "${CACHE_ROOT}/cuda" \
    "${CACHE_ROOT}/triton" \
    "${CACHE_ROOT}/torch_extensions" \
    "${CACHE_ROOT}/numba" \
    "${CACHE_ROOT}/torchinductor"

SHORT_TMP="${ALLOWED_WRITE_ROOT}/.t/resm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "${SHORT_TMP}"
export TMPDIR="${SHORT_TMP}"
export TMP="${SHORT_TMP}"
export TEMP="${SHORT_TMP}"
export HF_HOME="${CACHE_ROOT}/hf"
export HF_HUB_CACHE="${CACHE_ROOT}/hf/hub"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/hf/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export MPLCONFIGDIR="${CACHE_ROOT}/matplotlib"
export CUDA_CACHE_PATH="${CACHE_ROOT}/cuda"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCH_EXTENSIONS_DIR="${CACHE_ROOT}/torch_extensions"
export NUMBA_CACHE_DIR="${CACHE_ROOT}/numba"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

if [[ "${METHOD}" == "GenStereo" ]]; then
    METHOD_PY="${GEN_PY}"
    "${METHOD_PY}" \
        "${CONTROL}/analysis/server_rebuttal/capture_runtime_environment.py" \
        --method "${METHOD}" \
        --scope-path "${RUN_ROOT}" \
        --output "${TASK_ROOT}/environment/${METHOD}.json"
    "${METHOD_PY}" "${GEN_RUNNER}" \
        --prepared-root "${SPEC[9]}" \
        --selection-file "${SELECTION_FILE}" \
        --prediction-root "${TASK_ROOT}/predictions/${METHOD}" \
        --provenance-root "${TASK_ROOT}/provenance/${METHOD}" \
        --status-json "${TASK_ROOT}/status/${METHOD}.json" \
        --geometry-contract "${GEOMETRY}" \
        --expected-geometry-contract-sha256 "${GEOMETRY_SHA256}" \
        --genstereo-root /storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/MetricSVG/GenStereo/GenStereo \
        --expected-genstereo-commit c0bb2bdda4ccef6235969c5df82e32dbc146808a \
        --expected-wrapper-sha256 05c7df1e60403b53c2bbd89d21ee99b1936b67ca0b4ba46fec2323bd1911b78a \
        --expected-runner-sha256 "${GEN_RUNNER_SHA256}" \
        --checkpoint-dir /storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/MetricSVG/GenStereo/GenStereo/checkpoints \
        --checkpoint-name genstereo-v2.1 \
        --variant "${VARIANT}" \
        --experiment-id EXP-RES-METHOD-01 \
        --base-seed "${BASE_SEED}"
elif [[ "${METHOD}" == "ZeroStereo" ]]; then
    METHOD_PY="${ZERO_PY}"
    "${METHOD_PY}" \
        "${CONTROL}/analysis/server_rebuttal/capture_runtime_environment.py" \
        --method "${METHOD}" \
        --scope-path "${RUN_ROOT}" \
        --output "${TASK_ROOT}/environment/${METHOD}.json"
    "${METHOD_PY}" "${ZERO_RUNNER}" \
        --prepared-root "${SPEC[9]}" \
        --selection-file "${SELECTION_FILE}" \
        --io-root "${TASK_ROOT}/zerostereo_io" \
        --prediction-root "${TASK_ROOT}/predictions/${METHOD}" \
        --provenance-root "${TASK_ROOT}/provenance/${METHOD}" \
        --status-json "${TASK_ROOT}/status/${METHOD}.json" \
        --telemetry-json "${TASK_ROOT}/status/${METHOD}.telemetry.json" \
        --geometry-contract "${GEOMETRY}" \
        --expected-geometry-contract-sha256 "${GEOMETRY_SHA256}" \
        --zerostereo-repo /storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/repos/ZeroStereo \
        --expected-zerostereo-commit 2b697f7dee9c30504bca3eb9da3cee3ae6fa848e \
        --expected-util-sha256 9aaecd4513f65d3f8dc5e807f1733d24445ea76d306eb680599c1f345ea46528 \
        --weights /storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/weights/zerostereo/StereoGen \
        --hydra-run-dir "${TASK_ROOT}/hydra" \
        --variant "${VARIANT}" \
        --experiment-id EXP-RES-METHOD-01 \
        --base-seed "${BASE_SEED}" \
        --expected-runner-sha256 "${ZERO_RUNNER_SHA256}" \
        --expected-launcher-sha256 "${ZERO_LAUNCHER_SHA256}" \
        --num-inference-steps 50
else
    echo "Unexpected method: ${METHOD}" >&2
    exit 66
fi

"${ANALYSIS_PY}" \
    "${CONTROL}/analysis/server_rebuttal/mark_resolution_method_task_complete.py" \
    --plan "${PLAN}" \
    --expected-plan-sha256 "${PLAN_SHA256}" \
    --phase "${PHASE}" \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --run-root "${RUN_ROOT}" \
    --allowed-write-root "${ALLOWED_WRITE_ROOT}" \
    --method-status "${TASK_ROOT}/status/${METHOD}.json" \
    --prediction-root "${TASK_ROOT}/predictions/${METHOD}" \
    --provenance-root "${TASK_ROOT}/provenance/${METHOD}" \
    --output "${TASK_ROOT}/status/task_complete.json"

if [[ "${PHASE}" == "smoke" ]]; then
    "${ANALYSIS_PY}" \
        "${CONTROL}/analysis/server_rebuttal/score_frame_predictions.py" \
        --manifest "${SCORING_MANIFEST}" \
        --dataset-root "${DATASET}" \
        --dataset-path-map "${PATH_MAP}" \
        --expected-dataset-path-map-sha256 "${PATH_MAP_SHA256}" \
        --prediction-root "${TASK_ROOT}/predictions/${METHOD}" \
        --method "${METHOD}" \
        --variant "${VARIANT}" \
        --metrics psnr ssim \
        --score-width 832 \
        --score-height 480 \
        --output-csv "${TASK_ROOT}/metrics/smoke.csv" \
        --failure-csv "${TASK_ROOT}/metrics/smoke.failures.csv" \
        --summary-json "${TASK_ROOT}/metrics/smoke.summary.json"
fi

printf '%s\n' \
    "PASS phase=${PHASE} task=${SLURM_ARRAY_TASK_ID}" \
    "method=${METHOD} variant=${VARIANT} base_seed=${BASE_SEED}" \
    "shard=${SHARD_INDEX} samples=${SAMPLE_COUNT}"
