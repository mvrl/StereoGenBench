#!/bin/bash
#SBATCH --job-name=resproto_smoke_guard
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --open-mode=append

set -euo pipefail
umask 077

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${SMOKE_ARRAY_JOB_ID:?SMOKE_ARRAY_JOB_ID is required}"
: "${FULL_ARRAY_JOB_ID:?FULL_ARRAY_JOB_ID is required}"
: "${POST_JOB_ID:?POST_JOB_ID is required}"

python3 - \
    "${RUN_ROOT}" \
    "${SMOKE_ARRAY_JOB_ID}" \
    "${FULL_ARRAY_JOB_ID}" \
    "${POST_JOB_ID}" <<'PY'
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

run_root = pathlib.Path(sys.argv[1]).resolve()
smoke_id, full_id, post_id = sys.argv[2:]
for value in (smoke_id, full_id, post_id):
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("unsafe Slurm job id")
output = run_root / "02_smoke" / "SMOKE_ARRAY_GATE.json"
output.parent.mkdir(parents=True, exist_ok=True)
if output.exists():
    raise FileExistsError(output)

records = {}
expected = {f"{smoke_id}_{index}" for index in range(12)}
terminal_states = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "SPECIAL_EXIT",
    "STOPPED",
    "TIMEOUT",
}
accounting_attempts = 0
for attempt in range(12):
    accounting_attempts = attempt + 1
    accounting = subprocess.run(
        [
            "sacct",
            "-X",
            "--array",
            "-n",
            "-P",
            "-j",
            smoke_id,
            "--format=JobID,State,ExitCode",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    records = {}
    for line in accounting.stdout.splitlines():
        fields = line.split("|")
        if len(fields) < 3:
            continue
        job_id, state, exit_code = fields[:3]
        if re.fullmatch(re.escape(smoke_id) + r"_[0-9]+", job_id):
            records[job_id] = {
                "state": state.split()[0].rstrip("+"),
                "exit_code": exit_code,
            }
    if expected <= set(records) and all(
        records[job_id]["state"] in terminal_states
        for job_id in expected
    ):
        break
    if attempt < 11:
        time.sleep(10)
passed = (
    set(records) == expected
    and all(
        record["state"] == "COMPLETED" and record["exit_code"] == "0:0"
        for record in records.values()
    )
)
cancel_results = {}
if not passed:
    for label, job_id in (("full", full_id), ("post", post_id)):
        result = subprocess.run(
            ["scancel", job_id], check=False, capture_output=True, text=True
        )
        cancel_results[label] = {"job_id": job_id, "returncode": result.returncode}

value = {
    "schema_version": "stereogenbench-resolution-smoke-gate-v1",
    "status": "PASS" if passed else "BLOCKED_SMOKE_FAILURE",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "smoke_array_job_id": smoke_id,
    "expected_task_count": 12,
    "observed_task_count": len(records),
    "accounting_attempts": accounting_attempts,
    "task_records": {key: records[key] for key in sorted(records)},
    "cancel_results": cancel_results,
}
descriptor, temporary = tempfile.mkstemp(
    prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, text=True
)
try:
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, output)
except BaseException:
    try:
        os.unlink(temporary)
    except FileNotFoundError:
        pass
    raise
print(json.dumps({"status": value["status"], "observed": len(records)}))
PY
