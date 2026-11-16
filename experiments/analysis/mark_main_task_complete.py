#!/usr/bin/env python3
"""Validate and atomically mark one successful main-array shard."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from get_main_task_spec import (
    file_sha256,
    load_and_validate_task,
    require_within,
)


def canonical_ids_sha256(sample_ids: list[str]) -> str:
    return hashlib.sha256(
        ("\n".join(sample_ids) + "\n").encode("utf-8")
    ).hexdigest()


def write_json_atomic_exclusive(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--method-status", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    task = load_and_validate_task(
        decision_path=args.decision,
        task_id=args.task_id,
        run_root=args.run_root,
        allowed_write_root=args.allowed_write_root,
    )
    run_root = args.run_root.resolve()
    method = str(task["method"])
    sample_ids = list(task["sample_ids"])
    task_root = require_within(
        args.output.parent.parent, run_root, "main task attempt root"
    )
    method_status_path = require_within(
        args.method_status, task_root, "method status"
    )
    output = require_within(args.output, task_root, "task completion marker")
    expected_marker = {
        "status": "complete",
        "task_id": args.task_id,
        "method": method,
        "shard_index": int(task["shard_index"]),
        "sample_count": int(task["sample_count"]),
        "choice": str(task["choice"]),
        "decision_sha256": str(task["decision_sha256"]),
        "selection_file_sha256": str(task["selection_file_sha256"]),
        "sample_ids_sha256": canonical_ids_sha256(sample_ids),
        "preparation_summary_sha256": str(
            task["preparation_summary_sha256"]
        ),
    }
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        for key, value in expected_marker.items():
            if existing.get(key) != value:
                raise ValueError(
                    f"Existing task marker mismatch for {key}: "
                    f"{existing.get(key)!r} != {value!r}"
                )
        if existing.get("method_status_sha256") != file_sha256(
            method_status_path
        ):
            raise ValueError("Existing task marker method status mismatch")
        print(file_sha256(output))
        return 0

    status = json.loads(method_status_path.read_text(encoding="utf-8"))
    checks = {
        "method": status.get("method") == method,
        "status": status.get("status") == "complete",
        "selected_count": status.get("selected_count") == len(sample_ids),
        "success_count": status.get("success_count") == len(sample_ids),
        "failure_count": status.get("failure_count") == 0,
        "failures_empty": status.get("failures") == [],
    }
    results = status.get("results")
    if not isinstance(results, list):
        raise ValueError("Method status results must be a list")
    result_ids = [str(result.get("sample_id", "")) for result in results]
    checks["result_ids"] = (
        len(result_ids) == len(set(result_ids))
        and set(result_ids) == set(sample_ids)
    )
    if not all(checks.values()):
        raise RuntimeError(f"Main method status failed: {checks}")

    prediction_root = task_root / "predictions" / method
    provenance_root = task_root / "provenance" / method
    prediction_ids = {path.stem for path in prediction_root.glob("*.png")}
    provenance_ids = {path.stem for path in provenance_root.glob("*.json")}
    if prediction_ids != set(sample_ids):
        raise ValueError("Prediction file set does not match shard selection")
    if provenance_ids != set(sample_ids):
        raise ValueError("Provenance file set does not match shard selection")

    result_by_id = {str(result["sample_id"]): result for result in results}
    for sample_id in sample_ids:
        result = result_by_id[sample_id]
        if result.get("method") != method or result.get("status") != "success":
            raise ValueError(f"Invalid method result for {sample_id}")
        if result.get("prepared_manifest_sha256") != task["manifest_sha256"]:
            raise ValueError(f"Manifest mismatch for {sample_id}")
        if (
            result.get("geometry_contract_sha256")
            != task["geometry_contract_sha256"]
        ):
            raise ValueError(f"Geometry contract mismatch for {sample_id}")
        prepared_provenance = (
            Path(str(task["prepared_root"]))
            / "samples"
            / sample_id
            / "provenance.json"
        )
        if (
            result.get("source_preparation_provenance_sha256")
            != file_sha256(prepared_provenance)
        ):
            raise ValueError(f"Preparation provenance mismatch for {sample_id}")
        prediction = require_within(
            Path(str(result["prediction"]["path"])),
            prediction_root,
            f"prediction for {sample_id}",
        )
        if prediction != (prediction_root / f"{sample_id}.png").resolve():
            raise ValueError(f"Unexpected prediction filename for {sample_id}")
        if result["prediction"].get("sha256") != file_sha256(prediction):
            raise ValueError(f"Prediction hash mismatch for {sample_id}")
        provenance = provenance_root / f"{sample_id}.json"
        provenance_payload = json.loads(provenance.read_text(encoding="utf-8"))
        if provenance_payload != result:
            raise ValueError(f"Provenance/status mismatch for {sample_id}")

    payload = {
        "schema_version": "stereogenbench-main-task-complete-v2",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        **expected_marker,
        "method_status_sha256": file_sha256(method_status_path),
    }
    write_json_atomic_exclusive(output, payload)
    print(file_sha256(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
