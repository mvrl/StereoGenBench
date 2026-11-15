#!/bin/bash
#SBATCH --job-name=unseen_model
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=96:00:00
#SBATCH --array=0-3
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/unseen/logs/slurm/%x_%A_%a.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/unseen/logs/slurm/%x_%A_%a.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
UNSEEN_ROOT=${ROOT}/benchmark_model_evaluation/image_models/unseen
UNIFORM_ROOT=${ROOT}/benchmark_model_evaluation/image_models/uniform
MANIFEST=${MANIFEST:-${UNSEEN_ROOT}/GenStereo/manifests/unseen_left_right_views.csv}
MODEL=${MODEL:?Set MODEL to one of: GenStereo StereoDiffusion ZeroStereo Mono2Stereo StereoSpace SVG StereoCrafter StereoCrafter-Zero ImmersePro StereoPilot StereoFromMono}
NUM_SHARDS=${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
SHARD_INDEX=${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
JOB_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

mkdir -p "${UNSEEN_ROOT}/logs/slurm"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "Missing unseen manifest: ${MANIFEST}" >&2
  echo "Run sbatch_prepare_unseen_gt_disparity_cpu.sh first, or run prepare_unseen_left_manifest.py --manifest-only." >&2
  exit 1
fi

if (( SHARD_INDEX < 0 || SHARD_INDEX >= NUM_SHARDS )); then
  echo "Invalid shard index ${SHARD_INDEX} for NUM_SHARDS=${NUM_SHARDS}" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/hf_home
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

run_and_log() {
  local log_path="$1"
  shift
  mkdir -p "$(dirname "${log_path}")"
  echo "MODEL=${MODEL}"
  echo "MANIFEST=${MANIFEST}"
  echo "SHARD=${SHARD_INDEX}/${NUM_SHARDS}"
  echo "LOG=${log_path}"
  "$@" > "${log_path}" 2>&1
}

case "${MODEL}" in
  GenStereo)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_genstereo/bin/python
    SCRIPT=${UNIFORM_ROOT}/GenStereo/run_genstereo_uniform_gt_disparity.py
    OUT=${UNSEEN_ROOT}/GenStereo/predictions/GenStereo
    LOG_DIR=${UNSEEN_ROOT}/GenStereo/logs/genstereo
    STATUS=${LOG_DIR}/status_l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --source-view left \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --status-jsonl "${STATUS}" \
      --skip-existing
    ;;

  StereoDiffusion)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereodiffusion/bin/python
    SCRIPT=${UNIFORM_ROOT}/StereoDiffusion/scripts/run_stereodiffusion_oracle_uniform.py
    OUT=${UNSEEN_ROOT}/StereoDiffusion/predictions/StereoDiffusionOracleDisparity
    WORK=${UNSEEN_ROOT}/StereoDiffusion/work/StereoDiffusionOracleDisparity
    LOG_DIR=${UNSEEN_ROOT}/StereoDiffusion/logs/stereodiffusion
    STATUS=${LOG_DIR}/status_oracle_disparity_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/oracle_disparity_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --work-root "${WORK}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --skip-existing \
      --status-jsonl "${STATUS}"
    ;;

  ZeroStereo)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_zerostereo/bin/python
    SCRIPT=${UNIFORM_ROOT}/ZeroStereo/scripts/run_zerostereo_oracle_uniform.py
    OUT=${UNSEEN_ROOT}/ZeroStereo/predictions/ZeroStereoOracleGT
    WORK=${UNSEEN_ROOT}/ZeroStereo/work/ZeroStereoOracleGT
    LOG_DIR=${UNSEEN_ROOT}/ZeroStereo/logs/zerostereo
    STATUS=${LOG_DIR}/status_oracle_gt_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/oracle_gt_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --work-root "${WORK}" \
      --repo "${ROOT}/projects/Ice_temp/OpenSourceStereoModels/repos/ZeroStereo" \
      --python "${PY}" \
      --stereogen-weights "${ROOT}/projects/Ice_temp/OpenSourceStereoModels/weights/zerostereo/StereoGen" \
      --source-view left \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --chunk-samples "${CHUNK_SAMPLES:-4}" \
      --max-frames "${MAX_FRAMES:-81}" \
      --status-jsonl "${STATUS}" \
      --skip-existing
    ;;

  Mono2Stereo)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_mono2stereo/bin/python
    SCRIPT=${UNIFORM_ROOT}/Mono2Stereo/scripts/run_mono2stereo_uniform.py
    OUT=${UNSEEN_ROOT}/Mono2Stereo/predictions/Mono2StereoMonocularOfficial
    WORK=${UNSEEN_ROOT}/Mono2Stereo/work/Mono2StereoMonocularOfficial
    LOG_DIR=${UNSEEN_ROOT}/Mono2Stereo/logs/mono2stereo
    STATUS=${LOG_DIR}/status_monocular_official_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/monocular_official_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --work-root "${WORK}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --base-model "${BASE_MODEL:-${ROOT}/projects/Ice_temp/OpenSourceStereoModels/weights/stereodiffusion/stable-diffusion-2-1/v2-1_768-ema-pruned.ckpt}" \
      --skip-existing \
      --status-jsonl "${STATUS}"
    ;;

  StereoSpace)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereospace/bin/python
    SCRIPT=${UNIFORM_ROOT}/StereoSpace/scripts/run_stereospace_uniform.py
    OUT=${UNSEEN_ROOT}/StereoSpace/predictions/StereoSpace
    LOG_DIR=${UNSEEN_ROOT}/StereoSpace/logs/stereospace
    STATUS=${LOG_DIR}/status_l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --config "${UNIFORM_ROOT}/StereoSpace/configs/stereospace_local.yaml" \
      --output-root "${OUT}" \
      --source-view left \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --status-jsonl "${STATUS}" \
      --skip-existing
    ;;

  SVG)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_svg/bin/python
    SCRIPT=${UNIFORM_ROOT}/SVG/scripts/run_svg_oracle_uniform.py
    OUT=${UNSEEN_ROOT}/SVG/predictions/SVGOracleInverseDepth
    WORK=${UNSEEN_ROOT}/SVG/work/SVGOracleInverseDepth
    LOG_DIR=${UNSEEN_ROOT}/SVG/logs/svg
    STATUS=${LOG_DIR}/status_oracle_inverse_depth_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/oracle_inverse_depth_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --work-root "${WORK}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --skip-existing \
      --status-jsonl "${STATUS}"
    ;;

  StereoCrafter)
    PY=${PYTHON:-${ROOT}/anaconda/envs/stereocrafter_h100_clean/bin/python}
    SCRIPT=${UNIFORM_ROOT}/StereoCrafter/scripts/run_stereocrafter_gt_disparity.py
    OUT=${UNSEEN_ROOT}/StereoCrafter/predictions/StereoCrafterGT
    LOG_DIR=${UNSEEN_ROOT}/StereoCrafter/logs/stereocrafter
    STATUS=${LOG_DIR}/status_l2r_gt_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/l2r_gt_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --status-jsonl "${STATUS}" \
      --source-view left \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --max-frames "${MAX_FRAMES:-81}" \
      --target-width "${TARGET_SIZE:-512}" \
      --target-height "${TARGET_SIZE:-512}" \
      --frames-chunk "${FRAMES_CHUNK:-8}" \
      --overlap "${OVERLAP:-2}" \
      --tile-num "${TILE_NUM:-1}" \
      --device "${DEVICE:-cpu}" \
      --skip-existing
    ;;

  StereoCrafter-Zero)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereocrafter_zero/bin/python
    SCRIPT=${UNIFORM_ROOT}/StereoCrafter-Zero/scripts/run_stereocrafter_zero_uniform.py
    OUT=${UNSEEN_ROOT}/StereoCrafter-Zero/predictions/StereoCrafterZeroSingleFrame1024DepthCrafter
    WORK=${UNSEEN_ROOT}/StereoCrafter-Zero/work/StereoCrafterZeroSingleFrame1024DepthCrafter
    LOG_DIR=${UNSEEN_ROOT}/StereoCrafter-Zero/logs/stereocrafter_zero
    STATUS=${LOG_DIR}/status_single_frame_depthcrafter_${JOB_ID}_${TASK_ID}.jsonl
    export SCZ_DISABLE_XFORMERS=${SCZ_DISABLE_XFORMERS:-0}
    run_and_log "${LOG_DIR}/single_frame_depthcrafter_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --work-root "${WORK}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --skip-existing \
      --status-jsonl "${STATUS}"
    ;;

  ImmersePro)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_immersepro/bin/python
    SCRIPT=${UNIFORM_ROOT}/ImmersePro/scripts/run_immersepro_uniform.py
    OUT=${UNSEEN_ROOT}/ImmersePro/predictions/ImmerseProOfficial
    LOG_DIR=${UNSEEN_ROOT}/ImmersePro/logs/immersepro
    STATUS=${LOG_DIR}/status_l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --output-root "${OUT}" \
      --repo "${ROOT}/projects/Ice_temp/OpenSourceStereoModels/repos/ImmersePro" \
      --config "${ROOT}/projects/Ice_temp/OpenSourceStereoModels/repos/ImmersePro/configs/inference.json" \
      --weights "${ROOT}/projects/Ice_temp/OpenSourceStereoModels/weights/immersepro/hf/immersepro_model_inference" \
      --source-view left \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --max-frames "${MAX_FRAMES:-81}" \
      --frames-per-window "${FRAMES_PER_WINDOW:-16}" \
      --status-jsonl "${STATUS}" \
      --skip-existing
    ;;

  StereoPilot)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereopilot_clean_20260420/bin/python
    SCRIPT=${UNIFORM_ROOT}/StereoPilot/scripts/run_stereopilot_uniform.py
    OUT=${UNSEEN_ROOT}/StereoPilot/predictions/StereoPilot
    LOG_DIR=${UNSEEN_ROOT}/StereoPilot/logs/stereopilot
    STATUS=${LOG_DIR}/status_l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/l2r_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --config "${UNIFORM_ROOT}/StereoPilot/configs/stereopilot_local.toml" \
      --output-root "${OUT}" \
      --status-jsonl "${STATUS}" \
      --source-view left \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --prompt "${PROMPT:-a stereo video}" \
      --domain-label "${DOMAIN_LABEL:-0}" \
      --seed "${SEED:-42}" \
      --device cuda:0 \
      --skip-existing
    ;;

  StereoFromMono)
    PY=${ROOT}/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_zerostereo/bin/python
    SCRIPT=${UNIFORM_ROOT}/StereoFromMono/scripts/run_stereo_from_mono_uniform.py
    VARIANT=${VARIANT:-StereoFromMonoGTWarpedRightBenchmarkTorch24_320x192}
    OUT=${UNSEEN_ROOT}/StereoFromMono/predictions/${VARIANT}
    WORK=${UNSEEN_ROOT}/StereoFromMono/work/${VARIANT}
    LOG_DIR=${UNSEEN_ROOT}/StereoFromMono/logs/stereo_from_mono
    STATUS=${LOG_DIR}/status_${VARIANT}_${JOB_ID}_${TASK_ID}.jsonl
    run_and_log "${LOG_DIR}/${VARIANT}_shard_${SHARD_INDEX}_${JOB_ID}_${TASK_ID}.log" \
      "${PY}" "${SCRIPT}" \
      --manifest "${MANIFEST}" \
      --stereo-input "${STEREO_INPUT:-gt_warped_right}" \
      --warp-mode "${WARP_MODE:-remap}" \
      --model-input-width "${MODEL_INPUT_WIDTH:-320}" \
      --model-input-height "${MODEL_INPUT_HEIGHT:-192}" \
      --variant "${VARIANT}" \
      --output-root "${OUT}" \
      --work-root "${WORK}" \
      --status-jsonl "${STATUS}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${SHARD_INDEX}" \
      --skip-existing \
      --fail-fast
    ;;

  *)
    echo "Unknown MODEL=${MODEL}" >&2
    exit 2
    ;;
esac
