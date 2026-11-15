#!/bin/bash
#SBATCH --job-name=SGB_finalize_train
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/finalize_train_%j.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Runs on the cluster AFTER the two gen arrays finish (SLURM --dependency), so the
# finalize+train-submit survives any Claude session boundary. Merges shard jsons ->
# train/val split, then submits the dual-partition continue-training job.

set -e
source /storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/bin/activate
conda activate diff-synth
cd /storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/M2SVid_code

OUT=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/m2svid_data/full_allpairs
LOGDIR=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs

NSHARD=$(ls "$OUT"/subsets/_shard_*.json 2>/dev/null | wc -l)
echo "[finalize] shards present: $NSHARD / 400"

python data_preprocess/stereogenbench_prepare.py finalize --out_root "$OUT" --val_frac 0.02

NTRAIN=$(python -c "import json;print(len(json.load(open('$OUT/subsets/train.json'))))" 2>/dev/null || echo 0)
NVAL=$(python -c "import json;print(len(json.load(open('$OUT/subsets/val.json'))))" 2>/dev/null || echo 0)
echo "[finalize] train=$NTRAIN val=$NVAL"

if [ "$NTRAIN" -lt 1000 ]; then
    echo "[finalize] ERROR: train split too small ($NTRAIN) -- NOT submitting training"
    exit 1
fi

JID=$(sbatch --parsable scripts/train_m2svid_full.sh)
echo "[finalize] submitted full continue-training job: $JID (partitions general-gpu,general-preempt-gpu)"
echo "$JID" > "$LOGDIR/fulltrain_job.txt"
