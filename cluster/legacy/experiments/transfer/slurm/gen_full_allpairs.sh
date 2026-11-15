#!/bin/bash
#SBATCH --job-name=SGB_gen
#SBATCH --output=/path/to/workspace/projects/genstereobench/logs/gen_%A_%a.txt
#SBATCH -A YOUR_SLURM_ACCOUNT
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

source /path/to/workspace/anaconda/bin/activate
conda activate diff-synth
cd /path/to/workspace/projects/genstereobench/M2SVid_code
mkdir -p /path/to/workspace/projects/genstereobench/logs

echo "[gen] task=$SLURM_ARRAY_TASK_ID/400 node=$(hostname)"
python data_preprocess/stereogenbench_prepare.py build \
    --src_root /path/to/workspace/datasets/stereo_video/train \
    --out_root /path/to/workspace/projects/genstereobench/m2svid_data/full_allpairs \
    --pair_mode all \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --nshards 400 \
    --fps 15
