#!/bin/bash
#SBATCH --job-name=SGB_gen
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/gen_%A_%a.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-cpu
#SBATCH --array=0-399%200
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
# Full StereoGenBench all-pairs (15 pair/scene, ~116k clips) via CPU array.
# Each task processes scenes[SLURM_ARRAY_TASK_ID :: 150] (interleaved -> spans families),
# writes clips to a shared out_root + its own subsets/_shard_NNNN.json.
# After the whole array finishes, run: prepare.py finalize --out_root <out> to merge splits.
# Resume-safe: build_scene skips clips whose reprojected+mask mp4 already exist.

source /storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/bin/activate
conda activate diff-synth
cd /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/M2SVid_code
mkdir -p /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs

echo "[gen] task=$SLURM_ARRAY_TASK_ID/400 node=$(hostname)"
python data_preprocess/stereogenbench_prepare.py build \
    --src_root /storage1/fs1/jacobsn/Active/user_f.qiao/datasets/stereo_video/train \
    --out_root /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/m2svid_data/full_allpairs \
    --pair_mode all \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --nshards 400 \
    --fps 15
