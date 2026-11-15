#!/bin/bash
#SBATCH --job-name=S2R_disp
#SBATCH --output=/path/to/workspace/projects/genstereobench/logs/s2r_disp_%j.txt
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -p general-gpu,general-preempt-gpu
#SBATCH --exclude=c2-gpu-019
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
# Step 1 of M2SVid sim2real eval: FoundationStereo pseudo-disparity on 20 random
# real stereo pairs each from FINAL/SVD (AVP) and FINAL/Argoverse. Excludes c2-gpu-019
# (B300 sm_103; foundation_stereo torch 2.4.1+cu121 has no Blackwell kernels).

set -e
source /path/to/workspace/anaconda/bin/activate
conda activate foundation_stereo
cd /path/to/workspace/projects/genstereobench/sim2real_eval
mkdir -p /path/to/workspace/projects/genstereobench/logs

FINAL=/path/to/workspace/datasets/stereo_video/FINAL
echo "[s2r-disp] node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES"

python sim2real_disparity.py --meta "$FINAL/SVD/metadata.csv" \
    --out "$(pwd)/SVD" --n 20 --nframes 16 --size 512 --seed 0

python sim2real_disparity.py --meta "$FINAL/Argoverse/metadata.csv" \
    --out "$(pwd)/Argoverse" --n 20 --nframes 16 --size 512 --seed 0

echo "S2R_DISP_DONE  SVD=$(ls SVD/disparity/*.npy 2>/dev/null | wc -l)  Argoverse=$(ls Argoverse/disparity/*.npy 2>/dev/null | wc -l)"
