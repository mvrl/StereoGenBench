#!/usr/bin/env python3
"""Validate eight main shards and atomically publish canonical hardlinks.

The collector never reads the dataset and never copies predictions.  It only
accepts hash-bound, complete attempts from one Slurm array job and hardlinks
their prediction/provenance files into a canonical directory under the run
root.  Multiple complete restarts are accepted only when their prediction
hashes are identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from get_main_task_spec import (
    EXPECTED_TASKS,
    file_sha256,
    load_and_validate_task,
    require_within,
)


ATTEMPT_RE = re.compile(r"attempt_([1-9][0-9]*)_([0-9]+)\Z")


def ids_sha256(sample_ids: list[str]) -> str:
    return hashlib.sha256(
        ("\n".join(sample_ids) + "\n").encode("utf-8")
    ).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def validate_attempt(
    attempt_root: Path,
    task: dict[str, object],
    task_id: int,
    run_root: Path,
) -> dict[str, Any]:
    attempt_root = require_within(attempt_root, run_root, "main attempt root")
    method = str(task["method"])
    sample_ids = list(task["sample_ids"])
    marker_path = attempt_root / "status" / "task_complete.json"
    status_path = attempt_root / "status" / f"{method}.json"
    marker = load_json(marker_path)
    expected = {
        "schema_version": "stereogenbench-main-task-complete-v2",
        "status": "complete",
        "task_id": task_id,
        "method": method,
        "shard_index": int(task["shard_index"]),
        "sample_count": len(sample_ids),
        "choice": str(task["choice"]),
        "decision_sha256": str(task["decision_sha256"]),
        "selection_file_sha256": str(task["selection_file_sha256"]),
        "sample_ids_sha256": ids_sha256(sample_ids),
        "preparation_summary_sha256": str(
            task["preparation_summary_sha256"]
        ),
        "method_status_sha256": file_sha256(status_path),
    }
    for key, value in expected.items():
        if marker.get(key) != value:
            raise ValueError(
                f"{marker_path}: mismatch for {key}: "
                f"{marker.get(key)!r} != {value!r}"
            )

    status = load_json(status_path)
    results = status.get("results")
    if (
        status.get("status") != "complete"
        or status.get("method") != method
        or status.get("selected_count") != len(sample_ids)
        or status.get("success_count") != len(sample_ids)
        or status.get("failure_count") != 0
        or status.get("failures") != []
        or not isinstance(results, list)
    ):
        raise ValueError(f"Incomplete method status: {status_path}")
    result_by_id = {
        str(result.get("sample_id", "")): result
        for result in results
        if isinstance(result, dict)
    }
    if set(result_by_id) != set(sample_ids) or len(results) != len(sample_ids):
        raise ValueError(f"Result coverage mismatch: {status_path}")

    prediction_root = attempt_root / "predictions" / method
    provenance_root = attempt_root / "provenance" / method
    records: dict[str, dict[str, Any]] = {}
    for sample_id in sample_ids:
        result = result_by_id[sample_id]
        prediction = require_within(
            prediction_root / f"{sample_id}.png",
            prediction_root,
            f"prediction {sample_id}",
        )
        provenance = require_within(
            provenance_root / f"{sample_id}.json",
            provenance_root,
            f"provenance {sample_id}",
        )
        if result.get("method") != method or result.get("status") != "success":
            raise ValueError(f"Invalid successful result for {sample_id}")
        result_prediction = result.get("prediction")
        if not isinstance(result_prediction, dict):
            raise ValueError(f"Missing prediction record for {sample_id}")
        recorded_path = require_within(
            Path(str(result_prediction.get("path", ""))),
            prediction_root,
            f"recorded prediction {sample_id}",
        )
        if recorded_path != prediction:
            raise ValueError(f"Unexpected prediction path for {sample_id}")
        prediction_hash = file_sha256(prediction)
        if result_prediction.get("sha256") != prediction_hash:
            raise ValueError(f"Prediction hash mismatch for {sample_id}")
        provenance_payload = load_json(provenance)
        if provenance_payload != result:
            raise ValueError(f"Provenance/status mismatch for {sample_id}")
        records[sample_id] = {
            "prediction": prediction,
            "prediction_sha256": prediction_hash,
            "provenance": provenance,
            "provenance_sha256": file_sha256(provenance),
        }
    actual_predictions = {path.stem for path in prediction_root.glob("*.png")}
    actual_provenance = {path.stem for path in provenance_root.glob("*.json")}
    if actual_predictions != set(sample_ids) or actual_provenance != set(
        sample_ids
    ):
        raise ValueError(f"Unexpected file set in {attempt_root}")
    return {
        "attempt_root": attempt_root,
        "marker_sha256": file_sha256(marker_path),
        "records": records,
    }


def select_attempt(
    task_root: Path,
    main_array_job_id: str,
    task: dict[str, object],
    task_id: int,
    run_root: Path,
) -> dict[str, Any]:
    candidates: list[tuple[int, Path]] = []
    for path in task_root.glob(f"attempt_{main_array_job_id}_*"):
        match = ATTEMPT_RE.fullmatch(path.name)
        if (
            path.is_dir()
            and match is not None
            and match.group(1) == main_array_job_id
        ):
            candidates.append((int(match.group(2)), path))
    if not candidates:
        raise FileNotFoundError(
            f"No attempts for task {task_id}, array {main_array_job_id}"
        )

    valid: list[tuple[int, dict[str, Any]]] = []
    errors: list[str] = []
    for restart, path in sorted(candidates):
        try:
            valid.append(
                (restart, validate_attempt(path, task, task_id, run_root))
            )
        except Exception as exc:  # noqa: BLE001 - fail ledger for candidates
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
    if not valid:
        raise RuntimeError(
            f"No valid complete attempt for task {task_id}: {errors}"
        )
    reference_hashes = {
        sample_id: record["prediction_sha256"]
        for sample_id, record in valid[0][1]["records"].items()
    }
    for _, candidate in valid[1:]:
        candidate_hashes = {
            sample_id: record["prediction_sha256"]
            for sample_id, record in candidate["records"].items()
        }
        if candidate_hashes != reference_hashes:
            raise ValueError(
                f"Conflicting complete restarts for task {task_id}"
            )
    restart, selected = valid[-1]
    return {
        **selected,
        "restart_count": restart,
        "valid_complete_restart_counts": [item[0] for item in valid],
        "rejected_candidates": errors,
    }


def verify_existing(
    output_root: Path,
    decision_hash: str,
    main_array_job_id: str,
) -> dict[str, Any]:
    summary_path = output_root / "collection_summary.json"
    summary = load_json(summary_path)
    if (
        summary.get("status") != "complete"
        or summary.get("decision_sha256") != decision_hash
        or summary.get("main_array_job_id") != main_array_job_id
        or summary.get("claim_validation_status")
        != "pending_author_scientific_configuration"
    ):
        raise ValueError("Existing canonical collection identity mismatch")
    methods = summary.get("methods")
    if not isinstance(methods, dict):
        raise ValueError("Invalid existing collection summary")
    for method, method_record in methods.items():
        if not isinstance(method_record, dict):
            raise ValueError("Invalid method collection record")
        files = method_record.get("files")
        if not isinstance(files, dict):
            raise ValueError("Invalid collection file ledger")
        for sample_id, record in files.items():
            if not isinstance(record, dict):
                raise ValueError("Invalid collection sample record")
            prediction = require_within(
                output_root / "predictions" / method / f"{sample_id}.png",
                output_root,
                "canonical prediction",
            )
            provenance = require_within(
                output_root / "provenance" / method / f"{sample_id}.json",
                output_root,
                "canonical provenance",
            )
            if (
                file_sha256(prediction) != record.get("prediction_sha256")
                or file_sha256(provenance) != record.get("provenance_sha256")
            ):
                raise ValueError(
                    f"Existing canonical artifact mismatch for {sample_id}"
                )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--main-array-job-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not re.fullmatch(r"[1-9][0-9]*", args.main_array_job_id):
        raise ValueError("main array job ID must be a positive integer")
    allowed_root = args.allowed_write_root.resolve()
    run_root = require_within(args.run_root, allowed_root, "run root")
    output_root = require_within(
        args.output_root, run_root, "canonical output root"
    )
    decision_path = require_within(
        args.decision, run_root, "main decision"
    )
    decision_hash = file_sha256(decision_path)
    if output_root.exists():
        summary = verify_existing(
            output_root, decision_hash, args.main_array_job_id
        )
        print(json.dumps(summary, sort_keys=True))
        return 0

    tasks: dict[int, dict[str, object]] = {}
    selected: dict[int, dict[str, Any]] = {}
    method_records: dict[str, dict[str, dict[str, Any]]] = {
        "GenStereo": {},
        "ZeroStereo": {},
    }
    for task_id in sorted(EXPECTED_TASKS):
        task = load_and_validate_task(
            decision_path=decision_path,
            task_id=task_id,
            run_root=run_root,
            allowed_write_root=allowed_root,
        )
        tasks[task_id] = task
        selected[task_id] = select_attempt(
            run_root / "05_predictions" / "main_attempts" / f"task_{task_id}",
            args.main_array_job_id,
            task,
            task_id,
            run_root,
        )
        method = str(task["method"])
        for sample_id, record in selected[task_id]["records"].items():
            if sample_id in method_records[method]:
                raise ValueError(f"Duplicate {method} sample: {sample_id}")
            method_records[method][sample_id] = record

    manifest_ids = list(tasks[0]["sample_ids"])
    # Each task holds one shard, so use the frozen manifest for canonical order.
    import csv

    with Path(str(tasks[0]["manifest"])).open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        manifest_ids = [
            str(row["sample_id"]).strip() for row in csv.DictReader(stream)
        ]
    for method, records in method_records.items():
        if set(records) != set(manifest_ids):
            raise ValueError(f"{method} canonical coverage mismatch")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=output_root.parent)
    )
    try:
        methods_summary: dict[str, Any] = {}
        for method, records in method_records.items():
            prediction_dir = staging / "predictions" / method
            provenance_dir = staging / "provenance" / method
            prediction_dir.mkdir(parents=True)
            provenance_dir.mkdir(parents=True)
            file_ledger: dict[str, Any] = {}
            for sample_id in manifest_ids:
                record = records[sample_id]
                destination_prediction = prediction_dir / f"{sample_id}.png"
                destination_provenance = provenance_dir / f"{sample_id}.json"
                os.link(record["prediction"], destination_prediction)
                os.link(record["provenance"], destination_provenance)
                if (
                    file_sha256(destination_prediction)
                    != record["prediction_sha256"]
                    or file_sha256(destination_provenance)
                    != record["provenance_sha256"]
                ):
                    raise ValueError(f"Hardlink verification failed: {sample_id}")
                file_ledger[sample_id] = {
                    "prediction_sha256": record["prediction_sha256"],
                    "provenance_sha256": record["provenance_sha256"],
                }
            methods_summary[method] = {
                "sample_count": len(records),
                "files": file_ledger,
            }
        summary = {
            "schema_version": "stereogenbench-main-collection-v1",
            "status": "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "main_array_job_id": args.main_array_job_id,
            "decision": str(decision_path),
            "decision_sha256": decision_hash,
            "manifest": str(tasks[0]["manifest"]),
            "manifest_sha256": str(tasks[0]["manifest_sha256"]),
            "choice": str(tasks[0]["choice"]),
            "dataset_path_map": str(tasks[0]["dataset_path_map"]),
            "dataset_path_map_sha256": str(
                tasks[0]["dataset_path_map_sha256"]
            ),
            "selected_attempts": {
                str(task_id): {
                    "method": str(tasks[task_id]["method"]),
                    "attempt_root": str(selected[task_id]["attempt_root"]),
                    "restart_count": selected[task_id]["restart_count"],
                    "valid_complete_restart_counts": selected[task_id][
                        "valid_complete_restart_counts"
                    ],
                    "task_complete_sha256": selected[task_id]["marker_sha256"],
                }
                for task_id in sorted(selected)
            },
            "methods": methods_summary,
            "analysis_scope": "descriptive_only",
            "claim_validation_status":
                "pending_author_scientific_configuration",
        }
        (staging / "collection_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.rename(staging, output_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
