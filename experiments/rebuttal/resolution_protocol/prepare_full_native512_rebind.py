#!/usr/bin/env python3
"""Rebind the frozen 833-row native/512 plan to a new no-overwrite run root."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = "stereogenbench-resolution-method-execution-v1"
EXPERIMENT_ID = "EXP-RES-METHOD-01"
EXPECTED_SOURCE_PLAN_SHA256 = (
    "d7cc394d3cb3dfb77f1a3a27a18864e057cc069920e12d8f0ce28f170078551b"
)
EXPECTED_GPU_TASK_SHA256 = (
    "426e0001be4606b370b42ab52834b742e63fee611fb22a449fa9cd4ac0e68605"
)
EXPECTED_RECOVERY_ADDENDUM_SHA256 = (
    "511aad782179224f2cf19ea41e9e54e2555e0c51aaac27f4f9e546e7f113b423"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected.lower():
        raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def require_within(path: Path, root: Path, label: str) -> Path:
    result = path.resolve()
    base = root.resolve()
    try:
        result.relative_to(base)
    except ValueError as error:
        raise ValueError(f"{label} escapes allowed root") from error
    return result


def copy_exclusive(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (
            destination.is_file()
            and not destination.is_symlink()
            and sha256_file(source) == sha256_file(destination)
        ):
            return
        raise FileExistsError(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def write_json_exclusive(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-read-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    args = parser.parse_args()

    allowed_read = args.allowed_read_root.resolve()
    allowed_write = args.allowed_write_root.resolve()
    source = require_within(args.source_run, allowed_read, "source run")
    run = require_within(args.run_root, allowed_write, "new run root")
    if not run.is_dir() or run.is_symlink():
        raise ValueError("new run root must be an existing non-symlink directory")
    if (
        (run / "01_execution" / "execution_plan.json").exists()
        or (run / "02_smoke").exists()
        or (run / "03_full").exists()
        or (run / "04_post").exists()
        or (run / "05_final").exists()
    ):
        raise FileExistsError("new run already contains a plan or Stage B outputs")

    source_plan_path = source / "01_execution" / "execution_plan.json"
    require_hash(source_plan_path, EXPECTED_SOURCE_PLAN_SHA256, "source plan")
    source_plan = json.loads(source_plan_path.read_text(encoding="utf-8"))
    if (
        source_plan.get("schema_version") != SCHEMA_VERSION
        or source_plan.get("status") != "READY"
        or source_plan.get("experiment_id") != EXPERIMENT_ID
        or source_plan.get("design", {}).get("full_rows") != 833
        or source_plan.get("phases", {}).get("smoke", {}).get("task_count") != 12
        or source_plan.get("phases", {}).get("full", {}).get("task_count") != 48
    ):
        raise ValueError("source full plan identity mismatch")
    manifest_path = Path(str(source_plan.get("inputs", {}).get("manifest", "")))
    require_within(manifest_path, allowed_read, "source manifest")
    require_hash(
        manifest_path,
        str(source_plan.get("inputs", {}).get("manifest_sha256", "")),
        "source manifest",
    )
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    if (
        len(manifest_rows) != 833
        or len(
            {
                row.get("scene_label", "").strip()
                for row in manifest_rows
                if row.get("scene_label", "").strip()
            }
        )
        != 281
    ):
        raise ValueError("source manifest is not the frozen 833-row/281-scene panel")

    source_contract = source / "00_contract"
    gpu_task_source = source_contract / "resolution_method_gpu_task.recovery01.sh"
    addendum_source = source_contract / "resolution_method_recovery01.frozen.json"
    require_hash(gpu_task_source, EXPECTED_GPU_TASK_SHA256, "GPU task")
    require_hash(
        addendum_source,
        EXPECTED_RECOVERY_ADDENDUM_SHA256,
        "recovery addendum",
    )
    gpu_task_destination = (
        run / "00_contract" / "resolution_method_gpu_task.recovery01.sh"
    )
    addendum_destination = (
        run / "00_contract" / "resolution_method_recovery01.frozen.json"
    )
    copy_exclusive(gpu_task_source, gpu_task_destination)
    copy_exclusive(addendum_source, addendum_destination)

    plan = copy.deepcopy(source_plan)
    plan["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    plan["design"]["max_gpu_concurrency"] = 2
    plan["rebind"] = {
        "schema_version": "stereogenbench-resolution-full-rebind-v1",
        "source_run": str(source),
        "source_plan_sha256": EXPECTED_SOURCE_PLAN_SHA256,
        "reason": (
            "source prepare completed but every smoke/full task was cancelled "
            "at zero seconds; no source GPU output is reused"
        ),
        "new_output_policy": "exclusive new run root; source is read-only",
        "gpu_array_policy": (
            "one GPU per task, general-gpu, two-GPU array throttle, "
            "four-GPU total experiment cap"
        ),
        "automatic_requeue": False,
    }

    for phase_name, array_value in (("smoke", "0-11%2"), ("full", "0-47%2")):
        source_phase = source / "01_execution" / phase_name
        target_phase = run / "01_execution" / phase_name
        phase = plan["phases"][phase_name]
        phase["slurm_array"] = array_value
        for task in phase["tasks"]:
            selection_source = Path(str(task["selection_file"])).resolve()
            seed_map_source = Path(str(task["seed_map"])).resolve()
            require_within(selection_source, source, "source selection")
            require_within(seed_map_source, source, "source seed map")
            selection_relative = selection_source.relative_to(source_phase)
            seed_map_relative = seed_map_source.relative_to(source_phase)
            selection_target = target_phase / selection_relative
            seed_map_target = target_phase / seed_map_relative
            require_hash(
                selection_source,
                str(task["selection_sha256"]),
                "selection",
            )
            require_hash(
                seed_map_source,
                str(task["seed_map_sha256"]),
                "seed map",
            )
            copy_exclusive(selection_source, selection_target)
            copy_exclusive(seed_map_source, seed_map_target)
            task["selection_file"] = str(selection_target)
            task["seed_map"] = str(seed_map_target)

        if phase_name == "smoke":
            smoke_manifest_source = Path(str(phase["scoring_manifest"])).resolve()
            require_within(smoke_manifest_source, source, "smoke manifest")
            require_hash(
                smoke_manifest_source,
                str(phase["scoring_manifest_sha256"]),
                "smoke manifest",
            )
            smoke_manifest_target = target_phase / "smoke_manifest.csv"
            copy_exclusive(smoke_manifest_source, smoke_manifest_target)
            phase["scoring_manifest"] = str(smoke_manifest_target)

    new_plan_path = run / "01_execution" / "execution_plan.json"
    write_json_exclusive(new_plan_path, plan)
    new_plan_hash = sha256_file(new_plan_path)
    sha_path = run / "01_execution" / "execution_plan.sha256"
    with sha_path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(new_plan_hash + "\n")
    print(
        json.dumps(
            {
                "status": "READY",
                "plan": str(new_plan_path),
                "plan_sha256": new_plan_hash,
                "smoke_tasks": 12,
                "full_tasks": 48,
                "expected_predictions": 9996,
                "max_gpu_concurrency": 2,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
