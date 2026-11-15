#!/bin/bash
#SBATCH --job-name=sspace_smoke
#SBATCH --account=compute2-jacobsn
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoSpace/logs/slurm/%x_%j.out
#SBATCH --error=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoSpace/logs/slurm/%x_%j.err

set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/image_models/uniform/StereoSpace
PYTHON=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_stereospace/bin/python
RUNNER=$ROOT/scripts/run_stereospace_single_image.py
CONFIG=$ROOT/configs/stereospace_local_smoke.yaml
INPUT=$ROOT/smoke/inputs/Light_Foliage__scene_002__left_frame020.png
OUTPUT=$ROOT/smoke/outputs/Light_Foliage__scene_002__left_frame020
RUN_INFO=$OUTPUT/run_info.json
LOG=$ROOT/logs/stereospace/smoke_${SLURM_JOB_ID}.log

mkdir -p "$ROOT/logs/stereospace" "$OUTPUT"

"$PYTHON" "$RUNNER" \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --config "$CONFIG" \
  --baseline 0.149336050060 \
  --src-intrinsics "1292.929292929293 0 640 0 1292.929292929293 640 0 0 1" \
  --tgt-intrinsics "1292.929292929293 0 640 0 1292.929292929293 640 0 0 1" \
  --run-info "$RUN_INFO" \
  > "$LOG" 2>&1
