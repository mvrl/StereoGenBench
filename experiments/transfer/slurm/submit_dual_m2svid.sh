#!/bin/bash
# Dual-queue submit: send the SAME training job to general-gpu AND general-preempt-gpu.
# Whichever STARTS RUNNING first wins; the other is cancelled automatically.
# Usage: bash scripts/submit_dual_m2svid.sh [path-to-sbatch-script]
set -u

JOB=${1:-/storage1/fs1/jacobsn/Active/user_f.qiao/projects/genstereobench/M2SVid_code/scripts/train_m2svid_pilot.sh}

J_GG=$(sbatch -p general-gpu --parsable "$JOB")
J_PE=$(sbatch -p general-preempt-gpu --parsable "$JOB")
echo "submitted: general-gpu=$J_GG  preempt=$J_PE  (script=$JOB)"
echo "polling for first-to-run ..."

winner=""
while true; do
    s_gg=$(squeue -j "$J_GG" -h -o "%T" 2>/dev/null)
    s_pe=$(squeue -j "$J_PE" -h -o "%T" 2>/dev/null)
    if [ "$s_gg" = "RUNNING" ]; then
        scancel "$J_PE" 2>/dev/null
        winner="general-gpu $J_GG (cancelled preempt $J_PE)"; break
    fi
    if [ "$s_pe" = "RUNNING" ]; then
        scancel "$J_GG" 2>/dev/null
        winner="preempt $J_PE (cancelled general-gpu $J_GG)"; break
    fi
    # both vanished (failed to submit / cancelled externally)
    if [ -z "$s_gg" ] && [ -z "$s_pe" ]; then
        winner="NEITHER — both jobs left the queue without RUNNING; check sacct"; break
    fi
    sleep 15
done
echo "WINNER: $winner"
squeue -u "$USER" -o "%.10i %.14j %.18P %.8T %.10M %R" | grep -iE "M2SV|JOBID" || true
