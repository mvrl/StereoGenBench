#!/bin/bash
#SBATCH --job-name=resproto_final_gate
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --open-mode=append

set -euo pipefail
umask 077

: "${RUN_ROOT:?RUN_ROOT is required}"
: "${SCORER_GRID_JOB_ID:?SCORER_GRID_JOB_ID is required}"
: "${POLICY_MATRIX_JOB_ID:?POLICY_MATRIX_JOB_ID is required}"
: "${SMOKE_ARRAY_JOB_ID:?SMOKE_ARRAY_JOB_ID is required}"
: "${FULL_ARRAY_JOB_ID:?FULL_ARRAY_JOB_ID is required}"
: "${POST_JOB_ID:?POST_JOB_ID is required}"
: "${SMOKE_GUARD_JOB_ID:?SMOKE_GUARD_JOB_ID is required}"
: "${EXECUTION_CONTRACT_SHA256:?EXECUTION_CONTRACT_SHA256 is required}"
: "${PLAN_SHA256:?PLAN_SHA256 is required}"
: "${MODEL_RUNTIME_PREFLIGHT_SHA256:?MODEL_RUNTIME_PREFLIGHT_SHA256 is required}"
: "${TEMPLATE_ROOT:?TEMPLATE_ROOT is required}"

PY=/path/to/workspace/projects/Ice_temp/StereoGenBench_rebuttal_20260723/.venv-analysis/bin/python
"${PY}" "${TEMPLATE_ROOT}/verify_execution_contract.py" \
    --contract "${TEMPLATE_ROOT}/execution_contract.frozen.json" \
    --expected-contract-sha256 "${EXECUTION_CONTRACT_SHA256}" \
    --expected-run-root "${RUN_ROOT}"

python3 - \
    "${RUN_ROOT}" \
    "${SCORER_GRID_JOB_ID}" \
    "${POLICY_MATRIX_JOB_ID}" \
    "${SMOKE_ARRAY_JOB_ID}" \
    "${FULL_ARRAY_JOB_ID}" \
    "${POST_JOB_ID}" \
    "${SMOKE_GUARD_JOB_ID}" \
    "${EXECUTION_CONTRACT_SHA256}" \
    "${PLAN_SHA256}" \
    "${MODEL_RUNTIME_PREFLIGHT_SHA256}" \
    "${TEMPLATE_ROOT}" <<'PY'
import hashlib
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
(
    scorer_id,
    policy_id,
    smoke_id,
    full_id,
    post_id,
    smoke_guard_id,
    contract_sha,
    plan_sha,
    preflight_sha,
    template_root_text,
) = sys.argv[2:]
template_root = pathlib.Path(template_root_text).resolve()
job_ids = {
    "scorer_grid": scorer_id,
    "policy_matrix": policy_id,
    "smoke": smoke_id,
    "full": full_id,
    "post": post_id,
    "smoke_guard": smoke_guard_id,
}
for value in job_ids.values():
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("unsafe Slurm job id")
for label, value in (
    ("execution-contract", contract_sha),
    ("plan", plan_sha),
    ("model-runtime preflight", preflight_sha),
):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"invalid {label} hash")

output = run_root / "RUN_COMPLETION.json"
if output.exists():
    raise FileExistsError(output)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


expected_simple = {scorer_id, policy_id, post_id, smoke_guard_id}
expected_smoke = {f"{smoke_id}_{index}" for index in range(12)}
expected_full = {f"{full_id}_{index}" for index in range(48)}
expected_records = expected_simple | expected_smoke | expected_full
records = {}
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
            ",".join(job_ids.values()),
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
        records[job_id] = {
            "state": state.split()[0].rstrip("+"),
            "exit_code": exit_code,
        }
    if expected_records <= set(records) and all(
        records[job_id]["state"] in terminal_states
        for job_id in expected_records
    ):
        break
    if attempt < 11:
        time.sleep(10)
jobs_passed = expected_records <= set(records) and all(
    records[job_id]["state"] == "COMPLETED"
    and records[job_id]["exit_code"] == "0:0"
    for job_id in expected_records
)

contract_path = template_root / "execution_contract.frozen.json"
plan_path = run_root / "01_execution" / "execution_plan.json"
preflight_path = run_root / "01_execution" / "model_runtime_preflight.json"
if (
    not contract_path.is_file()
    or sha256_file(contract_path) != contract_sha
    or not plan_path.is_file()
    or sha256_file(plan_path) != plan_sha
    or not preflight_path.is_file()
    or sha256_file(preflight_path) != preflight_sha
):
    raise ValueError("final-gate frozen input hash mismatch")
plan = json.loads(plan_path.read_text(encoding="utf-8"))
preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
if (
    plan.get("schema_version")
    != "stereogenbench-resolution-method-execution-v1"
    or plan.get("status") != "READY"
    or plan.get("design", {}).get("max_gpu_concurrency") != 2
    or preflight.get("schema_version")
    != "stereogenbench-model-runtime-preflight-v1"
    or preflight.get("status") != "PASS"
    or preflight.get("checkpoint_file_count") != 21
    or preflight.get("verified_file_count") != 25
):
    raise ValueError("final-gate plan or model preflight identity mismatch")

verified_files = preflight.get("verified_files")
if not isinstance(verified_files, list) or len(verified_files) != 25:
    raise ValueError("model preflight verified-file ledger mismatch")
verified_file_keys = set()
for item in verified_files:
    if not isinstance(item, dict) or set(item) != {
        "method",
        "kind",
        "path",
        "sha256",
    }:
        raise ValueError("malformed model preflight file record")
    path = pathlib.Path(str(item["path"])).resolve()
    expected_hash = str(item["sha256"])
    key = (str(item["method"]), str(item["kind"]), str(path))
    if (
        key in verified_file_keys
        or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)
        or not path.is_file()
        or path.is_symlink()
        or sha256_file(path) != expected_hash
    ):
        raise ValueError("postflight model-asset verification failed")
    verified_file_keys.add(key)
if (
    sum(item["kind"] == "checkpoint" for item in verified_files) != 21
    or len(verified_file_keys) != 25
):
    raise ValueError("postflight model-asset accounting mismatch")

asset_lock_record = preflight.get("asset_lock")
if (
    not isinstance(asset_lock_record, dict)
    or set(asset_lock_record) != {"path", "sha256"}
):
    raise ValueError("model preflight asset-lock record mismatch")
asset_lock_path = pathlib.Path(str(asset_lock_record["path"])).resolve()
if (
    not asset_lock_path.is_file()
    or asset_lock_path.is_symlink()
    or sha256_file(asset_lock_path) != asset_lock_record["sha256"]
):
    raise ValueError("postflight model asset-lock verification failed")
asset_lock = json.loads(asset_lock_path.read_text(encoding="utf-8"))
if (
    asset_lock.get("schema_version")
    != "stereogenbench-model-asset-lock-v1"
    or asset_lock.get("status") != "FROZEN"
):
    raise ValueError("postflight model asset-lock identity mismatch")


def git_head(repository):
    result = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip().lower()


def git_status(repository, source_root):
    relative = source_root.resolve().relative_to(repository.resolve())
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            str(relative) if str(relative) != "." else ".",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return sorted(line for line in result.stdout.splitlines() if line)


gen_repository = pathlib.Path(
    str(asset_lock["genstereo"]["git_repository_root"])
).resolve()
gen_source = pathlib.Path(
    str(asset_lock["genstereo"]["source_root"])
).resolve()
zero_repository = pathlib.Path(
    str(asset_lock["zerostereo"]["source_root"])
).resolve()
postflight_commits = {
    "GenStereo": git_head(gen_repository),
    "ZeroStereo": git_head(zero_repository),
}
postflight_statuses = {
    "GenStereo": git_status(gen_repository, gen_source),
    "ZeroStereo": git_status(zero_repository, zero_repository),
}
expected_statuses = {
    "GenStereo": [
        " M GenStereo/GenStereo/extern/DAM2",
        " M GenStereo/GenStereo/video_to_right_genstereo.py",
    ],
    "ZeroStereo": [],
}
if (
    postflight_commits != preflight.get("git_commits")
    or postflight_commits
    != {
        "GenStereo": asset_lock["genstereo"]["git_commit"],
        "ZeroStereo": asset_lock["zerostereo"]["git_commit"],
    }
    or postflight_statuses != preflight.get("git_status_porcelain")
    or postflight_statuses != expected_statuses
):
    raise ValueError("postflight model source-tree verification failed")


def load_artifact(label, path):
    record = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return record, None
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        record["status"] = content.get("status")
        record["sha256"] = sha256_file(path)
        return record, content
    except Exception as error:
        record["status"] = "UNREADABLE"
        record["error_type"] = type(error).__name__
        return record, None


artifacts = {}
artifacts_passed = True
scorer_record, scorer = load_artifact(
    "scorer_grid",
    run_root / "20_scorer_grid" / "RESOLUTION_SCORER_COMPLETION.json",
)
artifacts["scorer_grid"] = scorer_record
if (
    not isinstance(scorer, dict)
    or scorer.get("schema_version")
    != "stereogenbench-resolution-scorer-completion-v1"
    or scorer.get("status") != "COMPLETE"
    or scorer.get("experiment_id") != "EXP-RES-SCORER-01"
    or scorer.get("raw_rows") != 4998
    or scorer.get("failure_rows") != 0
    or scorer.get("execution_contract", {}).get("sha256") != contract_sha
):
    artifacts_passed = False

policy_record, policy = load_artifact(
    "policy_matrix",
    run_root / "21_policy_matrix" / "RESOLUTION_POLICY_COMPLETION.json",
)
artifacts["policy_matrix"] = policy_record
if (
    not isinstance(policy, dict)
    or policy.get("schema_version")
    != "stereogenbench-resolution-policy-completion-v1"
    or policy.get("status") != "COMPLETE_DIAGNOSTIC"
    or policy.get("experiment_id") != "EXP-RES-POLICY-01"
    or policy.get("successful_rows") != 119952
    or policy.get("failure_rows") != 0
    or policy.get("execution_contract", {}).get("sha256") != contract_sha
):
    artifacts_passed = False

method_record, method = load_artifact(
    "method_resolution",
    run_root / "06_analysis" / "RESOLUTION_METHOD_COMPLETION.json",
)
artifacts["method_resolution"] = method_record
expected_method_accounting = {
    "manifest_rows": 833,
    "cells": 4,
    "seeded_cells": 12,
    "seeded_rows": 9996,
    "raw_rows": 3332,
    "failures": 0,
}
if (
    not isinstance(method, dict)
    or method.get("schema_version")
    != "stereogenbench-resolution-method-run-completion-v1"
    or method.get("status") != "PASS"
    or method.get("technical_completion") != "PASS"
    or method.get("accounting") != expected_method_accounting
    or method.get("inputs", {}).get("plan_sha256") != plan_sha
):
    artifacts_passed = False

smoke_record, smoke_gate = load_artifact(
    "smoke_gate", run_root / "02_smoke" / "SMOKE_ARRAY_GATE.json"
)
artifacts["smoke_gate"] = smoke_record
if (
    not isinstance(smoke_gate, dict)
    or smoke_gate.get("schema_version")
    != "stereogenbench-resolution-smoke-gate-v1"
    or smoke_gate.get("status") != "PASS"
    or smoke_gate.get("smoke_array_job_id") != smoke_id
    or smoke_gate.get("expected_task_count") != 12
    or smoke_gate.get("observed_task_count") != 12
):
    artifacts_passed = False

environments = preflight.get("environments", {})
full_tasks = plan.get("phases", {}).get("full", {}).get("tasks", [])
task_methods = {
    task.get("task_id"): task.get("method")
    for task in full_tasks
    if isinstance(task, dict)
}
runtime_records = {}
runtime_checks_passed = (
    len(full_tasks) == 48 and set(task_methods) == set(range(48))
)
for task_id in range(48):
    path = (
        run_root
        / "01_execution"
        / "runtime_checks"
        / f"full_task_{task_id}_attempt_{full_id}_0.json"
    )
    record, check = load_artifact(f"runtime_check_{task_id}", path)
    runtime_records[str(task_id)] = record
    expected_method = task_methods.get(task_id)
    if (
        not isinstance(check, dict)
        or check.get("schema_version")
        != "stereogenbench-task-runtime-check-v1"
        or check.get("status") != "PASS"
        or check.get("method") != expected_method
        or check.get("preflight_sha256") != preflight_sha
        or check.get("stable_environment")
        != environments.get(expected_method)
        or check.get("cuda_available") is not True
    ):
        runtime_checks_passed = False
artifacts["full_runtime_checks"] = {
    "expected": 48,
    "observed": sum(record.get("exists") is True for record in runtime_records.values()),
    "passed": runtime_checks_passed,
    "records": runtime_records,
}
artifacts_passed = artifacts_passed and runtime_checks_passed

passed = jobs_passed and artifacts_passed
value = {
    "schema_version": "stereogenbench-resolution-protocol-run-completion-v1",
    "status": "PASS" if passed else "FAILED_OR_INCOMPLETE",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "execution_contract_sha256": contract_sha,
    "job_ids": job_ids,
    "accounting_attempts": accounting_attempts,
    "expected_accounting_records": len(expected_records),
    "observed_accounting_records": len(expected_records & set(records)),
    "jobs_passed": jobs_passed,
    "job_records": {
        key: records.get(key, {"state": "MISSING", "exit_code": "MISSING"})
        for key in sorted(expected_records)
    },
    "artifacts_passed": artifacts_passed,
    "artifacts": artifacts,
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
print(json.dumps({"status": value["status"]}, sort_keys=True))
if not passed:
    raise SystemExit(1)
PY
