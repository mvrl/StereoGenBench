#!/bin/bash
#SBATCH --job-name=resproto_smoke
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-11%2
#SBATCH --no-requeue
#SBATCH --open-mode=append

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${PLAN_SHA256:?PLAN_SHA256 is required}"
: "${RECOVERY_ADDENDUM_SHA256:?RECOVERY_ADDENDUM_SHA256 is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"
: "${EXECUTION_CONTRACT_SHA256:?EXECUTION_CONTRACT_SHA256 is required}"
: "${MODEL_RUNTIME_PREFLIGHT_SHA256:?MODEL_RUNTIME_PREFLIGHT_SHA256 is required}"
export PHASE=smoke
/bin/bash "${TEMPLATE_ROOT}/stage_b_runtime_precheck.sh"
exec /bin/bash "${RUN_ROOT}/00_contract/resolution_method_gpu_task.recovery01.sh"
