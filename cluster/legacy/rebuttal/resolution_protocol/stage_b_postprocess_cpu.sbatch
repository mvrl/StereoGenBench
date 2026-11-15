#!/bin/bash
#SBATCH --job-name=resproto_post
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"
: "${EXECUTION_CONTRACT_SHA256:?EXECUTION_CONTRACT_SHA256 is required}"

PY=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723/.venv-analysis/bin/python
SOURCE_POST=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723/responses/closed_loop/experiments/pending_runs/EXP-RES-METHOD-01/20260727_033207_ET/00_contract/postprocess_cpu.recovery01.sbatch
"${PY}" "${TEMPLATE_ROOT}/verify_execution_contract.py" \
    --contract "${TEMPLATE_ROOT}/execution_contract.frozen.json" \
    --expected-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --expected-run-root "${RUN_ROOT}"
for PATH_TO_GUARD in \
    "${RUN_ROOT}/04_canonical" \
    "${RUN_ROOT}/05_metrics" \
    "${RUN_ROOT}/06_analysis"; do
    [[ ! -e "${PATH_TO_GUARD}" ]] ||
        { echo "refusing to overwrite Stage B postprocess output" >&2; exit 73; }
done
exec /bin/bash "${SOURCE_POST}"
