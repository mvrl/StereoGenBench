#!/bin/bash
#SBATCH --job-name=M2SV_full
#SBATCH --output=/storage1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/m2svid_full_%j.txt
#SBATCH -A engr-lab-jacobsn
#SBATCH -p general-gpu
# general-gpu only (H100, non-preempt) -> stable, no more preemption disruptions (user: 重新排 general-gpu)
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=a100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=72:00:00
#SBATCH --requeue
# Continue training from the pilot checkpoint on the FULL all-pairs data, on general-gpu (2 GPU).
# pilot ckpt is deepspeed stage-2 sharded over 2 GPUs -> resume requires world_size 2 (matches).

set -e
ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
[ -d "$ROOT" ] || ROOT=/storage1/jacobsn/Active/user_f.qiao
source "$ROOT/anaconda/bin/activate"
conda activate sgm
cd "$ROOT/projects/genstereobench/M2SVid_code"
mkdir -p "$ROOT/projects/genstereobench/logs"
export PYTHONPATH="./:./third_party/Hi3D-Official/:./third_party/pytorch-msssim/:${PYTHONPATH}"
export PATH="$(pwd)/bin:${PATH}"   # static ffmpeg for dataloader

# Requeue-safe resume: prefer THIS run's own latest checkpoint (so a preemption/requeue
# continues full-train progress instead of restarting from the pilot); else fall back to pilot.
if [ -z "${RESUME_CKPT:-}" ]; then
    OWN_CKPT=$(ls -td outputs/training/m2svid_full/checkpoints/*.ckpt 2>/dev/null | head -1)
    if [ -n "$OWN_CKPT" ]; then
        RESUME_CKPT="$OWN_CKPT"
    else
        RESUME_CKPT=$(ls -td outputs/training/m2svid_pilot/checkpoints/epoch=*.ckpt 2>/dev/null | head -1)
    fi
fi
echo "[m2svid full] node=$(hostname) part=$SLURM_JOB_PARTITION gpus=$CUDA_VISIBLE_DEVICES"
echo "[m2svid full] resume from: $RESUME_CKPT"
[ -e "$RESUME_CKPT" ] || { echo "ERROR: pilot ckpt not found"; exit 1; }

python third_party/Hi3D-Official/train_test_updated.py \
    --base configs/training/stereogenbench_full.yaml \
    --no-test True \
    --train True \
    --resume "$RESUME_CKPT" \
    --logdir outputs/training/m2svid_full
