#!/bin/bash
#SBATCH --job-name=M2SV_general
#SBATCH --output=/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/logs/m2svid_general_%j.txt
#SBATCH -A compute2-jacobsn
#SBATCH -p general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --requeue

# Once this allocation is active, stop only the old preempt trainer and wait
# for it to disappear before touching the shared checkpoint directory.
set -eo pipefail

ROOT=/storage1/fs1/jacobsn/Active/user_f.qiao
STATE_DIR="$ROOT/projects/ECCV/claude/stereogenbench_general_handoff"
READY_FILE="$STATE_DIR/${SLURM_JOB_ID}.ready"
OLD_JOB=${OLD_JOB:-2390295}
mkdir -p "$STATE_DIR" "$ROOT/projects/genstereobench/logs"
printf 'node=%s started=%s\n' "$(hostname)" "$(date '+%F %T %Z')" > "$READY_FILE"
query_old_job() {
  # Once Slurm no longer retains a terminal job ID, squeue returns a nonzero
  # "Invalid job id" status.  That is equivalent to the old job being gone.
  squeue -h -j "$OLD_JOB" -o '%T' 2>/dev/null || true
}
old_state=$(query_old_job)
if [ -n "$old_state" ]; then
  echo "[handoff] general allocation ready; cancelling old job $OLD_JOB"
  scancel "$OLD_JOB" || true
fi
for _ in $(seq 1 120); do
  old_state=$(query_old_job)
  if [ -z "$old_state" ]; then break; fi
  sleep 5
done
old_state=$(query_old_job)
if [ -n "$old_state" ]; then
  echo "[handoff] old job $OLD_JOB did not exit within 10 minutes; refusing concurrent training"
  exit 1
fi

cd "$ROOT/projects/genstereobench/M2SVid_code"
# Select only a finished DeepSpeed directory (latest pointer exists) after the
# old job is gone.  This avoids reading a partially-written checkpoint.
RESUME_CKPT=""
while IFS= read -r candidate; do
  if [ -f "$candidate/latest" ]; then RESUME_CKPT="$candidate"; break; fi
done < <(ls -td outputs/training/m2svid_full/checkpoints/*.ckpt 2>/dev/null)
[ -n "$RESUME_CKPT" ] || { echo '[handoff] no complete checkpoint found'; exit 1; }
echo "[handoff] resuming safely from $RESUME_CKPT"
export RESUME_CKPT
exec bash scripts/train_m2svid_full.sh
