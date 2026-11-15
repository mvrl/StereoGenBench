#!/bin/bash
#SBATCH --job-name=S2R_prepare
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/s2r_prepare_%j.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-cpu,general-preempt-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --requeue

# Some cluster conda activation hooks reference unset optional Qt variables.
set -eo pipefail
source /storage1/fs1/jacobsn/Active/user_f.qiao/anaconda/bin/activate
conda activate diff-synth
cd /storage1/fs1/jacobsn/Active/user_f.qiao
mkdir -p projects/genstereobench/logs

for DATASET in SVD Argoverse; do
  python projects/genstereobench/sim2real_eval/prepare_m2svid_eval.py \
    --phase1 "projects/genstereobench/sim2real_eval/${DATASET}" \
    --out "projects/genstereobench/sim2real_eval/m2svid_eval/${DATASET}"
done

for DATASET in SVD Argoverse; do
  test -f "projects/genstereobench/sim2real_eval/m2svid_eval/${DATASET}/manifest.json"
done
echo S2R_PREPARE_DONE
