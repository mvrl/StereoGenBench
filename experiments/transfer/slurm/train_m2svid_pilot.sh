#!/bin/bash
#SBATCH --job-name=M2SV_pilot
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/m2svid_%j_%x.txt
#SBATCH -A compute2-jacobsn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --requeue
# NOTE: partition is set at submit time (-p general-gpu OR -p general-preempt-gpu),
#       via scripts/submit_dual_m2svid.sh (dual-queue, first-to-run wins).
# M2SVid trained from SVD-xt on StereoGenBench pilot (~80 scenes), config gpus="0,1".

set -e
source /storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/bin/activate
conda activate sgm
cd /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/M2SVid_code
mkdir -p /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs
export PYTHONPATH="./:./third_party/Hi3D-Official/:./third_party/pytorch-msssim/:${PYTHONPATH}"
export PATH="$(pwd)/bin:${PATH}"   # self-contained static ffmpeg/ffprobe (dataloader ffmpeg-python needs it)

echo "[m2svid pilot] node=$(hostname) part=$SLURM_JOB_PARTITION job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES"
python third_party/Hi3D-Official/train_test_updated.py \
    --base configs/training/stereogenbench_pilot.yaml \
    --no-test True \
    --train True \
    --logdir outputs/training/m2svid_pilot
