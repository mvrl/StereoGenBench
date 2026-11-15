#!/bin/bash
#SBATCH --job-name=M2SV_h100
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/m2svid_h100_%j.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=72:00:00
#SBATCH --requeue
# Faster copy of the full training on general-gpu (H100, non-preempt) with 16 cores +
# num_workers=6 so the decode-heavy dataloader fully feeds 2 GPUs (no starvation like the
# 4-core preempt job on shared c2-gpu-023). Writes to its OWN logdir so it never collides
# with the still-running 023 job (2381732). Resumes from the 023 run's latest checkpoint.

set -e
source /storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/bin/activate
conda activate sgm
cd /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/M2SVid_code
mkdir -p /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs
export PYTHONPATH="./:./third_party/Hi3D-Official/:./third_party/pytorch-msssim/:${PYTHONPATH}"
export PATH="$(pwd)/bin:${PATH}"   # static ffmpeg for dataloader

# Resume: prefer this H100 run's own ckpt (requeue-safe); else the 023 full-run's latest
# (deepspeed 'latest' inside the dir is always a COMPLETE checkpoint, so no partial-read race
# even while 023 is still writing); else the pilot ckpt.
if [ -z "${RESUME_CKPT:-}" ]; then
    OWN=$(ls -td outputs/training/m2svid_full_h100/checkpoints/*.ckpt 2>/dev/null | head -1)
    SHARED=$(ls -td outputs/training/m2svid_full/checkpoints/epoch=*.ckpt 2>/dev/null | head -1)
    PILOT=$(ls -td outputs/training/m2svid_pilot/checkpoints/epoch=*.ckpt 2>/dev/null | head -1)
    RESUME_CKPT="${OWN:-${SHARED:-$PILOT}}"
fi
echo "[m2svid h100] node=$(hostname) part=$SLURM_JOB_PARTITION gpus=$CUDA_VISIBLE_DEVICES"
echo "[m2svid h100] resume from: $RESUME_CKPT"
[ -e "$RESUME_CKPT" ] || { echo "ERROR: resume ckpt not found"; exit 1; }

python third_party/Hi3D-Official/train_test_updated.py \
    --base configs/training/stereogenbench_h100.yaml \
    --no-test True \
    --train True \
    --resume "$RESUME_CKPT" \
    --logdir outputs/training/m2svid_full_h100
