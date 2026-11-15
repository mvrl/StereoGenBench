#!/bin/bash
#SBATCH --job-name=M2SV_exact1p00
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/m2svid_exact1p00_%j.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=5:00:00
#SBATCH --requeue

# This is deliberately an isolated continuation, never a replacement for the
# running full trainer.  It resumes the immutable 29,999 checkpoint and saves
# the exact global_step31,837 state needed for the 1.00-epoch evaluation.
set -euo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
CODE="$ROOT/projects/genstereobench/M2SVid_code"
RESUME_CKPT=${RESUME_CKPT:?RESUME_CKPT must name the immutable global_step29999 directory}
OUT=outputs/training/m2svid_full_exact_1p00

test -f "$RESUME_CKPT/latest"
test "$(head -1 "$RESUME_CKPT/latest")" = global_step29999
cd "$CODE"
test ! -e "$OUT/checkpoints/last.ckpt/latest" || {
  echo "[exact-1p00] existing final checkpoint: refusing to overwrite" >&2
  exit 0
}

source "$ROOT/anaconda/bin/activate"
conda activate sgm
mkdir -p "$ROOT/projects/genstereobench/logs"
export PYTHONPATH="./:./third_party/Hi3D-Official/:./third_party/pytorch-msssim/:${PYTHONPATH:-}"
export PATH="$(pwd)/bin:${PATH}"

echo "[exact-1p00] node=$(hostname) resume=$RESUME_CKPT target=global_step31837"
python third_party/Hi3D-Official/train_test_updated.py \
  --base configs/training/stereogenbench_full.yaml configs/training/stereogenbench_exact_1p00.yaml \
  --no-test True \
  --train True \
  --resume "$RESUME_CKPT" \
  --logdir "$OUT"

FINAL="$OUT/checkpoints/last.ckpt/latest"
test -f "$FINAL"
test "$(head -1 "$FINAL")" = global_step31837
echo "EXACT_1P00_CHECKPOINT_READY $OUT/checkpoints/last.ckpt"
