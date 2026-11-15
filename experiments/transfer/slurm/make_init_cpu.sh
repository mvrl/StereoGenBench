#!/bin/bash
#SBATCH --job-name=m2sv_init
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/makeinit_%j.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1:00:00
# make_m2svid_init needs ~tens of GB RAM (loads 9G svd + builds fp32 model + copies dict).
# The interactive vscode session's cgroup mem cap OOM-killed it (exit 137); run here with 96G.

set -e
source /storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/bin/activate
conda activate sgm
cd /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/M2SVid_code
mkdir -p /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs
export PYTHONPATH="./:./third_party/Hi3D-Official/:./third_party/pytorch-msssim/:${PYTHONPATH}"

echo "[make_init] node=$(hostname) mem=$(free -g|awk '/Mem/{print $2}')G"
python make_m2svid_init.py
echo "=== 13ch init produced: ==="
ls -lh ckpts/stable-video-diffusion-img2vid-xt/*13ch*.safetensors
