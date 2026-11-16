#!/bin/bash
#SBATCH --job-name=resproto_policy
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append

set -euo pipefail
umask 077

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"
: "${EXECUTION_CONTRACT_SHA256:?EXECUTION_CONTRACT_SHA256 is required}"

CONTROL=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723
ALLOWED=/path/to/workspace/projects/Ice_temp
DATASET=/path/to/workspace/datasets/stereo_benchmark
SOURCE_RUN="${CONTROL}/responses/closed_loop/experiments/pending_runs/ACT-ASSET-01/20260726_041724_ET"
MANIFEST="${CONTROL}/results/server_ready/paired_baseline_all_frame40_manifest.csv"
PATH_MAP="${SOURCE_RUN}/01_asset_lock/dataset_path_map.json"
COLLECTION="${SOURCE_RUN}/05_predictions/canonical/collection_summary.json"
PREDICTIONS="${SOURCE_RUN}/05_predictions/canonical/predictions"
PY="${CONTROL}/.venv-analysis/bin/python"
RESULT="${RUN_ROOT}/21_policy_matrix"
CONTRACT="${TEMPLATE_ROOT}/execution_contract.frozen.json"

case "${RUN_ROOT}" in
    "${ALLOWED}"/*) ;;
    *) echo "run root is outside the allowed project root" >&2; exit 64 ;;
esac
[[ -d "${RUN_ROOT}" && ! -L "${RUN_ROOT}" ]] ||
    { echo "run root is missing or invalid" >&2; exit 66; }
[[ ! -e "${RESULT}" ]] ||
    { echo "refusing to overwrite policy-matrix output" >&2; exit 73; }

"${PY}" "${TEMPLATE_ROOT}/verify_execution_contract.py" \
    --contract "${CONTRACT}" \
    --expected-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --expected-run-root "${RUN_ROOT}"

mkdir -p "${RESULT}/metrics" "${RESULT}/cache/tmp"
export TMPDIR="${RESULT}/cache/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

"${PY}" "${CONTROL}/analysis/server_rebuttal/score_resolution_policy_matrix.py" \
    --manifest "${MANIFEST}" \
    --expected-manifest-sha256 57a2b21f52a22525d6aabd7d6e48bd7605f90dd321b528d3a754164114cf1e9e \
    --dataset-root "${DATASET}" \
    --dataset-path-map "${PATH_MAP}" \
    --expected-dataset-path-map-sha256 db381a68345802cb83471ef830bc57436aa3e6279178f97491a256fb01557367 \
    --collection-summary "${COLLECTION}" \
    --expected-collection-summary-sha256 98f193a288ba44958990be7a5106ff7ab557893d31d56a6557fe7f5fb67d9bcd \
    --method-prediction-root "GenStereo=${PREDICTIONS}/GenStereo" \
    --method-prediction-root "ZeroStereo=${PREDICTIONS}/ZeroStereo" \
    --method-working-size "GenStereo=768x768" \
    --method-working-size "ZeroStereo=1280x1280" \
    --output-csv "${RESULT}/metrics/policy_matrix_raw.csv" \
    --failure-csv "${RESULT}/metrics/policy_matrix_failures.csv" \
    --summary-json "${RESULT}/metrics/policy_matrix_summary.json"

RAW_SHA="$(sha256sum "${RESULT}/metrics/policy_matrix_raw.csv" | awk '{print $1}')"
FAILURE_SHA="$(sha256sum "${RESULT}/metrics/policy_matrix_failures.csv" | awk '{print $1}')"
SUMMARY_SHA="$(sha256sum "${RESULT}/metrics/policy_matrix_summary.json" | awk '{print $1}')"
mkdir -p "${RESULT}/analysis"
"${PY}" "${CONTROL}/analysis/server_rebuttal/analyze_resolution_policy_matrix.py" \
    --input-csv "${RESULT}/metrics/policy_matrix_raw.csv" \
    --expected-input-sha256 "${RAW_SHA}" \
    --summary-json "${RESULT}/metrics/policy_matrix_summary.json" \
    --expected-summary-sha256 "${SUMMARY_SHA}" \
    --failure-csv "${RESULT}/metrics/policy_matrix_failures.csv" \
    --expected-failure-sha256 "${FAILURE_SHA}" \
    --bootstrap-iterations 5000 \
    --seed 20260728 \
    --output-json "${RESULT}/analysis/policy_matrix_analysis.json" \
    --output-csv "${RESULT}/analysis/policy_matrix_cross_method.csv" \
    --output-md "${RESULT}/analysis/policy_matrix_analysis.md"

"${PY}" "${TEMPLATE_ROOT}/finalize_policy_matrix.py" \
    --manifest "${MANIFEST}" \
    --raw-csv "${RESULT}/metrics/policy_matrix_raw.csv" \
    --failure-csv "${RESULT}/metrics/policy_matrix_failures.csv" \
    --scorer-summary "${RESULT}/metrics/policy_matrix_summary.json" \
    --analysis-json "${RESULT}/analysis/policy_matrix_analysis.json" \
    --analysis-csv "${RESULT}/analysis/policy_matrix_cross_method.csv" \
    --analysis-md "${RESULT}/analysis/policy_matrix_analysis.md" \
    --execution-contract "${CONTRACT}" \
    --expected-execution-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --output "${RESULT}/RESOLUTION_POLICY_COMPLETION.json"
