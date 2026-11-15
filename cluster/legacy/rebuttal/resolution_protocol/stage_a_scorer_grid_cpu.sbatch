#!/bin/bash
#SBATCH --job-name=resproto_scorer
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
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
MANIFEST_SHA=57a2b21f52a22525d6aabd7d6e48bd7605f90dd321b528d3a754164114cf1e9e
PATH_MAP="${SOURCE_RUN}/01_asset_lock/dataset_path_map.json"
PATH_MAP_SHA=db381a68345802cb83471ef830bc57436aa3e6279178f97491a256fb01557367
COLLECTION="${SOURCE_RUN}/05_predictions/canonical/collection_summary.json"
COLLECTION_SHA=98f193a288ba44958990be7a5106ff7ab557893d31d56a6557fe7f5fb67d9bcd
PREDICTIONS="${SOURCE_RUN}/05_predictions/canonical/predictions"
PY="${CONTROL}/.venv-analysis/bin/python"
RESULT="${RUN_ROOT}/20_scorer_grid"
CONFIG="${TEMPLATE_ROOT}/resolution_scorer_grid_plan.frozen.json"
PAIR_PSNR_CONFIG="${TEMPLATE_ROOT}/pair_decision_config.psnr.json"
PAIR_SSIM_CONFIG="${TEMPLATE_ROOT}/pair_decision_config.ssim.json"
CONTRACT="${TEMPLATE_ROOT}/execution_contract.frozen.json"

case "${RUN_ROOT}" in
    "${ALLOWED}"/*) ;;
    *) echo "run root is outside the allowed project root" >&2; exit 64 ;;
esac
[[ -d "${RUN_ROOT}" && ! -L "${RUN_ROOT}" ]] ||
    { echo "run root is missing or invalid" >&2; exit 66; }
[[ ! -e "${RESULT}" ]] ||
    { echo "refusing to overwrite Stage A output" >&2; exit 73; }

"${PY}" "${TEMPLATE_ROOT}/verify_execution_contract.py" \
    --contract "${CONTRACT}" \
    --expected-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --expected-run-root "${RUN_ROOT}"

mkdir -p \
    "${RESULT}/metrics" \
    "${RESULT}/analysis/projections" \
    "${RESULT}/analysis/ranking" \
    "${RESULT}/analysis/decisions" \
    "${RESULT}/analysis/pair_inputs" \
    "${RESULT}/analysis/pair_ranking" \
    "${RESULT}/analysis/pair_decisions" \
    "${RESULT}/cache/tmp" \
    "${RESULT}/cache/xdg" \
    "${RESULT}/cache/matplotlib"
export TMPDIR="${RESULT}/cache/tmp"
export XDG_CACHE_HOME="${RESULT}/cache/xdg"
export MPLCONFIGDIR="${RESULT}/cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

"${PY}" "${CONTROL}/analysis/server_rebuttal/score_resolution_scorer_grid.py" \
    --manifest "${MANIFEST}" \
    --expected-manifest-sha256 "${MANIFEST_SHA}" \
    --dataset-root "${DATASET}" \
    --dataset-path-map "${PATH_MAP}" \
    --expected-dataset-path-map-sha256 "${PATH_MAP_SHA}" \
    --collection-summary "${COLLECTION}" \
    --expected-collection-summary-sha256 "${COLLECTION_SHA}" \
    --method-prediction-root "GenStereo=${PREDICTIONS}/GenStereo" \
    --method-prediction-root "ZeroStereo=${PREDICTIONS}/ZeroStereo" \
    --metrics psnr ssim \
    --output-csv "${RESULT}/metrics/scorer_grid_raw.csv" \
    --failure-csv "${RESULT}/metrics/scorer_grid_failures.csv" \
    --summary-json "${RESULT}/metrics/scorer_grid_summary.json"

CONFIG_SHA="$(sha256sum "${CONFIG}" | awk '{print $1}')"
RAW_SHA="$(sha256sum "${RESULT}/metrics/scorer_grid_raw.csv" | awk '{print $1}')"
FAILURE_SHA="$(sha256sum "${RESULT}/metrics/scorer_grid_failures.csv" | awk '{print $1}')"
for METRIC in psnr ssim; do
    "${PY}" "${CONTROL}/analysis/server_rebuttal/prepare_resolution_projection.py" \
        --input-csv "${RESULT}/metrics/scorer_grid_raw.csv" \
        --expected-input-sha256 "${RAW_SHA}" \
        --expected-manifest "${MANIFEST}" \
        --expected-manifest-sha256 "${MANIFEST_SHA}" \
        --config-json "${CONFIG}" \
        --expected-config-sha256 "${CONFIG_SHA}" \
        --metric "${METRIC}" \
        --output-csv "${RESULT}/analysis/projections/${METRIC}.csv" \
        --summary-json "${RESULT}/analysis/projections/${METRIC}.summary.json"
    "${PY}" "${CONTROL}/analysis/server_rebuttal/analyze_resolution_ranking.py" \
        --input-csv "${RESULT}/analysis/projections/${METRIC}.csv" \
        --metric "${METRIC}" \
        --reference-variant scorer_832x480 \
        --expected-manifest "${MANIFEST}" \
        --bootstrap-iterations 5000 \
        --seed 20260728 \
        --output-json "${RESULT}/analysis/ranking/${METRIC}.json" \
        --output-md "${RESULT}/analysis/ranking/${METRIC}.md"
done

"${PY}" "${CONTROL}/analysis/server_rebuttal/validate_resolution_decision.py" \
    --analyzer-json "${RESULT}/analysis/ranking/psnr.json" \
    --analyzer-json "${RESULT}/analysis/ranking/ssim.json" \
    --input-csv "${RESULT}/metrics/scorer_grid_raw.csv" \
    --expected-input-sha256 "${RAW_SHA}" \
    --expected-manifest "${MANIFEST}" \
    --expected-manifest-sha256 "${MANIFEST_SHA}" \
    --failure-ledger "${RESULT}/metrics/scorer_grid_failures.csv" \
    --expected-failure-sha256 "${FAILURE_SHA}" \
    --config-json "${CONFIG}" \
    --expected-config-sha256 "${CONFIG_SHA}" \
    --output-json "${RESULT}/analysis/decisions/scorer_grid_decision.json"

"${PY}" "${CONTROL}/analysis/server_rebuttal/prepare_scorer_grid_pair_inputs.py" \
    --input-csv "${RESULT}/metrics/scorer_grid_raw.csv" \
    --expected-input-sha256 "${RAW_SHA}" \
    --expected-manifest "${MANIFEST}" \
    --expected-manifest-sha256 "${MANIFEST_SHA}" \
    --failure-ledger "${RESULT}/metrics/scorer_grid_failures.csv" \
    --expected-failure-sha256 "${FAILURE_SHA}" \
    --config-json "${CONFIG}" \
    --expected-config-sha256 "${CONFIG_SHA}" \
    --output-root "${RESULT}/analysis/pair_inputs"

for GRID in scorer_416x240 scorer_624x360 scorer_832x480; do
    for METRIC in psnr ssim; do
        PAIR_CONFIG="${PAIR_PSNR_CONFIG}"
        if [[ "${METRIC}" == "ssim" ]]; then
            PAIR_CONFIG="${PAIR_SSIM_CONFIG}"
        fi
        PAIR_CONFIG_SHA="$(sha256sum "${PAIR_CONFIG}" | awk '{print $1}')"
        "${PY}" "${CONTROL}/analysis/server_rebuttal/analyze_paired_baseline.py" \
            --input-csv "${RESULT}/analysis/pair_inputs/${GRID}/paired_metrics.csv" \
            --metric "${METRIC}" \
            --expected-manifest "${MANIFEST}" \
            --bootstrap-iterations 5000 \
            --seed 20260728 \
            --output-json "${RESULT}/analysis/pair_ranking/${GRID}.${METRIC}.json" \
            --output-md "${RESULT}/analysis/pair_ranking/${GRID}.${METRIC}.md"
        "${PY}" "${CONTROL}/analysis/server_rebuttal/validate_pair_decision.py" \
            --analyzer-json "${RESULT}/analysis/pair_ranking/${GRID}.${METRIC}.json" \
            --input-csv "${RESULT}/analysis/pair_inputs/${GRID}/paired_metrics.csv" \
            --expected-manifest "${MANIFEST}" \
            --decision-config "${PAIR_CONFIG}" \
            --expected-decision-config-sha256 "${PAIR_CONFIG_SHA}" \
            --metric "${METRIC}" \
            --method-a GenStereo \
            --method-b ZeroStereo \
            --minimum-coverage 1.0 \
            --minimum-endpoint-scene-coverage 1.0 \
            --minimum-slope-scene-coverage 1.0 \
            --minimum-common-scenes 281 \
            --slope-alternative two-sided \
            --failure-csv-a "${RESULT}/analysis/pair_inputs/${GRID}/GenStereo.failures.csv" \
            --failure-csv-b "${RESULT}/analysis/pair_inputs/${GRID}/ZeroStereo.failures.csv" \
            --output-json "${RESULT}/analysis/pair_decisions/${GRID}.${METRIC}.json"
    done
done

"${PY}" "${TEMPLATE_ROOT}/finalize_stage_a.py" \
    --manifest "${MANIFEST}" \
    --raw-csv "${RESULT}/metrics/scorer_grid_raw.csv" \
    --failure-csv "${RESULT}/metrics/scorer_grid_failures.csv" \
    --scorer-summary "${RESULT}/metrics/scorer_grid_summary.json" \
    --resolution-decision "${RESULT}/analysis/decisions/scorer_grid_decision.json" \
    --resolution-config "${CONFIG}" \
    --pair-decision "${RESULT}/analysis/pair_decisions/scorer_416x240.psnr.json" \
    --pair-decision "${RESULT}/analysis/pair_decisions/scorer_416x240.ssim.json" \
    --pair-decision "${RESULT}/analysis/pair_decisions/scorer_624x360.psnr.json" \
    --pair-decision "${RESULT}/analysis/pair_decisions/scorer_624x360.ssim.json" \
    --pair-decision "${RESULT}/analysis/pair_decisions/scorer_832x480.psnr.json" \
    --pair-decision "${RESULT}/analysis/pair_decisions/scorer_832x480.ssim.json" \
    --pair-config "${PAIR_PSNR_CONFIG}" \
    --pair-config "${PAIR_SSIM_CONFIG}" \
    --execution-contract "${CONTRACT}" \
    --expected-execution-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --output "${RESULT}/RESOLUTION_SCORER_COMPLETION.json"
