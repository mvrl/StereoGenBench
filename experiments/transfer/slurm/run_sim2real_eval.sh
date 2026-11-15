#!/bin/bash
#SBATCH --job-name=S2R_m2svid
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/s2r_m2svid_%j.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-gpu
# c2-gpu-018/019 expose a GPU to SLURM but the current sgm PyTorch build cannot
# initialize CUDA there; keep Phase-2 eval on compatible A100/H100 nodes.
#SBATCH --exclude=c2-gpu-018,c2-gpu-019
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
# Prior completed sim2real evaluation peaked at 19.6 GB host RAM.  32 GB keeps
# comfortable headroom while making the short job eligible on more GPU nodes.
#SBATCH --mem=32G
# This script runs one 20-video split per one-A100 job.  Submit the SVD and
# Argoverse variants separately so the scheduler can place them on different
# A100 nodes in parallel.
#SBATCH --time=2:00:00
#SBATCH --requeue

# Controlled sim2real evaluation.  The initial run compares released vs ours;
# later epoch milestones reuse that fixed released baseline and run ours only.
# Some cluster conda activation hooks reference unset optional Qt variables.
set -eo pipefail
source /storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/bin/activate
conda activate sgm
cd /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/M2SVid_code
mkdir -p /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs
export PYTHONPATH="./:./third_party/Hi3D-Official/:./third_party/pytorch-msssim/:${PYTHONPATH:-}"
export PATH="$(pwd)/bin:${PATH}"

CKPT=${CKPT:-outputs/training/m2svid_full/checkpoints/epoch=000002-v1.ckpt}
LABEL=${LABEL:-step10400}
RUN_RELEASED=${RUN_RELEASED:-1}
DATASET=${DATASET:?Set DATASET to svd or argoverse}
test -e "$CKPT"
case "$DATASET" in svd|argoverse) ;; *) echo "invalid DATASET=$DATASET" >&2; exit 2;; esac
echo "[s2r-eval] node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} dataset=$DATASET label=$LABEL ckpt=$CKPT released=$RUN_RELEASED"

if [ "$RUN_RELEASED" = "1" ]; then
  python third_party/Hi3D-Official/train_test_updated.py \
    --base configs/testing/pretrained_m2svid.yaml \
    --dataset_base "configs/testing/sim2real_${DATASET}.yaml" \
    --no-test False --train False \
    --logdir "outputs/eval/sim2real/released_${DATASET}"
fi

python third_party/Hi3D-Official/train_test_updated.py \
  --base configs/training/stereogenbench_full.yaml \
  --dataset_base "configs/testing/sim2real_${DATASET}.yaml" \
  --no-test False --train False --resume "$CKPT" \
  --logdir "outputs/eval/sim2real/stereogenbench_${DATASET}_${LABEL}"
echo S2R_EVAL_DONE
