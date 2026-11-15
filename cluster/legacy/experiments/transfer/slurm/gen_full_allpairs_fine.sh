#!/bin/bash
#SBATCH --job-name=SGB_genfine
#SBATCH --output=/path/to/workspace/projects/genstereobench/logs/genfine_%A_%a.txt
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -p general-cpu,general-preempt-cpu
#SBATCH --array=0-999%400
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
# FINER re-shard (nshards=1000) to finish the tail across hundreds of idle CPUs.
# nshards=1000 partitions all scenes; done scenes verify-skip in ms (integrity-checked),
# the few undone tail-scenes get one task each -> wall-clock ~= one scene, not 19.
# Safe: writes are atomic (os.replace) + skip now verifies mp4 integrity, so it also
# rebuilds any clip an earlier kill/preemption truncated.

source /path/to/workspace/anaconda/bin/activate
conda activate diff-synth
cd /path/to/workspace/projects/genstereobench/M2SVid_code
mkdir -p /path/to/workspace/projects/genstereobench/logs

echo "[genfine] task=$SLURM_ARRAY_TASK_ID/1000 node=$(hostname) part=$SLURM_JOB_PARTITION"
python data_preprocess/stereogenbench_prepare.py build \
    --src_root /path/to/workspace/datasets/stereo_video/train \
    --out_root /path/to/workspace/projects/genstereobench/m2svid_data/full_allpairs \
    --pair_mode all \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --nshards 1000 \
    --fps 15
