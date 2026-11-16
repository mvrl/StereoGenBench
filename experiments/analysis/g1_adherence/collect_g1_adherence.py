#!/usr/bin/env python3
"""Collect exactly one complete immutable attempt for each of four G1 shards."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

from g1_utils import (
    CONDITIONS,
    file_sha256,
    load_json_object,
    require_sha256,
    resolve_under,
    write_csv_exclusive,
    write_json_exclusive,
)
from mark_g1_task_complete import inspect_attempt


SCHEMA_VERSION = "stereogenbench-g1-collection-v1"
INDEX_FIELDS = [
    "condition",
    "sample_id",
    "task_id",
    "attempt_name",
    "prediction_relpath",
    "prediction_sha256",
    "provenance_relpath",
    "provenance_sha256",
]
FAILURE_FIELDS = ["condition", "sample_id", "stage", "error_type", "error"]


def _read_selection(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Malformed shard selection: {path}")
    return values


def _read_failures(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(FAILURE_FIELDS)
        if required - set(reader.fieldnames or []):
            raise ValueError(f"Malformed failure ledger: {path}")
        return [
            {field: row[field].strip() for field in FAILURE_FIELDS}
            for row in reader
        ]


def collect(
    *,
    execution_spec_path: Path,
    expected_execution_spec_sha256: str,
    attempts_root: Path,
    output_root: Path,
    allowed_write_root: Path,
) -> dict[str, object]:
    spec_hash = require_sha256(
        execution_spec_path,
        expected_execution_spec_sha256,
        "execution spec",
    )
    spec = load_json_object(execution_spec_path, "execution spec")
    if (
        spec.get("schema_version") != "stereogenbench-g1-execution-spec-v1"
        or spec.get("status") != "PASS"
        or spec.get("shard_count") != 4
    ):
        raise ValueError("Execution spec is not a four-shard PASS")
    shards = spec.get("shards")
    if not isinstance(shards, list) or len(shards) != 4:
        raise ValueError("Execution spec has malformed shards")

    attempts_root = attempts_root.resolve()
    if not attempts_root.is_dir():
        raise FileNotFoundError(attempts_root)
    output_root = resolve_under(allowed_write_root, output_root, "collection root")
    if output_root.exists():
        raise FileExistsError(f"Refusing to reuse collection root: {output_root}")
    output_root.mkdir(parents=True)
    collected_predictions = output_root / "predictions"
    collected_provenance = output_root / "provenance"

    all_expected: set[tuple[str, str]] = set()
    index_rows: list[dict[str, object]] = []
    unified_failures: list[dict[str, str]] = []
    observed_pairs: set[tuple[str, str]] = set()
    task_records: list[dict[str, object]] = []
    for task_id, shard in enumerate(shards):
        if not isinstance(shard, dict) or shard.get("shard_id") != task_id:
            raise ValueError("Shard order/identity changed")
        selection_path = Path(str(shard.get("selection_path")))
        expected_selection_hash = shard.get("selection_sha256")
        if not isinstance(expected_selection_hash, str):
            raise ValueError("Shard is missing selection SHA-256")
        require_sha256(
            selection_path, expected_selection_hash, f"task {task_id} selection"
        )
        selected = _read_selection(selection_path)
        if len(selected) != shard.get("sample_count"):
            raise ValueError("Shard sample count changed")
        expected_pairs = {
            (condition, sample_id)
            for sample_id in selected
            for condition in CONDITIONS
        }
        if all_expected & expected_pairs:
            raise ValueError("Shard selections overlap")
        all_expected |= expected_pairs

        task_root = attempts_root / f"task_{task_id}"
        if not task_root.is_dir():
            raise FileNotFoundError(task_root)
        candidates: list[tuple[Path, Path, dict[str, object]]] = []
        for attempt in sorted(task_root.glob("attempt_*")):
            marker_path = attempt / "status" / "task_complete.json"
            if not marker_path.is_file():
                continue
            marker = load_json_object(marker_path, "task-complete marker")
            run_status_hash = marker.get("run_status_sha256")
            if not isinstance(run_status_hash, str):
                continue
            reconstructed = inspect_attempt(
                attempt_root=attempt,
                selection_file=selection_path,
                run_status_path=attempt / "status" / "run_status.json",
                expected_run_status_sha256=run_status_hash,
                require_zero_failures=False,
            )
            if reconstructed != marker:
                raise ValueError(
                    f"Task-complete marker payload changed: {marker_path}"
                )
            candidates.append((attempt, marker_path, marker))
        if len(candidates) != 1:
            raise ValueError(
                f"Task {task_id} must have exactly one complete attempt; "
                f"observed {len(candidates)}"
            )
        attempt, marker_path, marker = candidates[0]
        if marker.get("selection_sha256") != expected_selection_hash:
            raise ValueError("Task marker is bound to a different selection")
        if marker.get("condition_plan_sha256") != spec.get(
            "condition_plan_sha256"
        ):
            raise ValueError("Task marker is bound to a different condition plan")

        failure_rows = _read_failures(attempt / "failures.csv")
        failure_pairs = {
            (row["condition"], row["sample_id"]) for row in failure_rows
        }
        for pair in sorted(expected_pairs - failure_pairs):
            if pair in observed_pairs:
                raise ValueError(f"Duplicate collected success: {pair}")
            condition, sample_id = pair
            source_prediction = (
                attempt / "predictions" / condition / f"{sample_id}.png"
            )
            source_provenance = (
                attempt / "provenance" / condition / f"{sample_id}.json"
            )
            prediction_hash = file_sha256(source_prediction)
            provenance_hash = file_sha256(source_provenance)
            target_prediction = (
                collected_predictions / condition / f"{sample_id}.png"
            )
            target_provenance = (
                collected_provenance / condition / f"{sample_id}.json"
            )
            target_prediction.parent.mkdir(parents=True, exist_ok=True)
            target_provenance.parent.mkdir(parents=True, exist_ok=True)
            if target_prediction.exists() or target_provenance.exists():
                raise FileExistsError("Refusing to overwrite collected artifact")
            try:
                os.link(source_prediction, target_prediction)
            except OSError:
                shutil.copyfile(source_prediction, target_prediction)
            shutil.copyfile(source_provenance, target_provenance)
            if (
                file_sha256(target_prediction) != prediction_hash
                or file_sha256(target_provenance) != provenance_hash
            ):
                raise ValueError("Collected artifact changed bytes")
            observed_pairs.add(pair)
            index_rows.append(
                {
                    "condition": condition,
                    "sample_id": sample_id,
                    "task_id": task_id,
                    "attempt_name": attempt.name,
                    "prediction_relpath": target_prediction.relative_to(
                        output_root
                    ).as_posix(),
                    "prediction_sha256": prediction_hash,
                    "provenance_relpath": target_provenance.relative_to(
                        output_root
                    ).as_posix(),
                    "provenance_sha256": provenance_hash,
                }
            )
        for row in failure_rows:
            pair = (row["condition"], row["sample_id"])
            if pair in observed_pairs:
                raise ValueError(f"Duplicate collected failure: {pair}")
            observed_pairs.add(pair)
            unified_failures.append(row)
        task_records.append(
            {
                "task_id": task_id,
                "attempt_name": attempt.name,
                "task_complete_sha256": file_sha256(marker_path),
                "inventory_sha256": marker["inventory_sha256"],
                "success_count": marker["successful_condition_sample_count"],
                "failure_count": marker["failed_condition_sample_count"],
            }
        )

    if observed_pairs != all_expected:
        raise ValueError("Collected attempts do not exactly cover execution spec")
    if len(all_expected) != spec.get("condition_sample_count"):
        raise ValueError("Execution-spec condition/sample count changed")
    index_rows.sort(key=lambda row: (str(row["condition"]), str(row["sample_id"])))
    unified_failures.sort(
        key=lambda row: (row["condition"], row["sample_id"])
    )
    index_hash = write_csv_exclusive(
        output_root / "collection_index.csv",
        INDEX_FIELDS,
        index_rows,
        allowed_write_root,
    )
    failure_hash = write_csv_exclusive(
        output_root / "failures.csv",
        FAILURE_FIELDS,
        unified_failures,
        allowed_write_root,
    )
    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "ACCOUNTED",
        "execution_spec_sha256": spec_hash,
        "choice": spec["choice"],
        "expected_condition_sample_count": len(all_expected),
        "successful_condition_sample_count": len(index_rows),
        "failed_condition_sample_count": len(unified_failures),
        "accounted_condition_sample_count": len(observed_pairs),
        "collection_index_sha256": index_hash,
        "failure_csv_sha256": failure_hash,
        "tasks": task_records,
    }
    summary_hash = write_json_exclusive(
        output_root / "collection_summary.json",
        summary,
        allowed_write_root,
    )
    summary["collection_summary_sha256"] = summary_hash
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-spec", type=Path, required=True)
    parser.add_argument("--expected-execution-spec-sha256", required=True)
    parser.add_argument("--attempts-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = collect(
        execution_spec_path=args.execution_spec,
        expected_execution_spec_sha256=args.expected_execution_spec_sha256,
        attempts_root=args.attempts_root,
        output_root=args.output_root,
        allowed_write_root=args.allowed_write_root,
    )
    print(result["collection_summary_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

