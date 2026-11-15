#!/usr/bin/env python3
"""Validate and print one hash-bound main-array task specification."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


EXPECTED_TASKS = {
    **{index: ("GenStereo", index) for index in range(4)},
    **{index: ("ZeroStereo", index - 4) for index in range(4, 8)},
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> str:
    actual = file_sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"{label} SHA256 mismatch: {actual} != {expected}")
    return actual


def require_within(path: Path, root: Path, label: str) -> Path:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"{label} escapes allowed root: {resolved_path} not under "
            f"{resolved_root}"
        ) from exc
    return resolved_path


def csv_sample_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    sample_ids = [str(row["sample_id"]).strip() for row in rows]
    if not sample_ids or any(not sample_id for sample_id in sample_ids):
        raise ValueError(f"Empty sample ID in {path}")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return sample_ids


def selection_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Selection is empty or contains duplicates: {path}")
    return values


def load_and_validate_task(
    *,
    decision_path: Path,
    task_id: int,
    run_root: Path,
    allowed_write_root: Path,
) -> dict[str, object]:
    allowed_write_root = allowed_write_root.resolve()
    run_root = require_within(run_root, allowed_write_root, "run root")
    decision_path = require_within(decision_path, run_root, "main decision")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if decision.get("status") != "PASS":
        raise ValueError("Main decision is not PASS")
    if decision.get("choice") not in {"full", "fallback"}:
        raise ValueError("Main decision has an invalid choice")
    if task_id not in EXPECTED_TASKS:
        raise KeyError(f"Unexpected main task ID: {task_id}")

    manifest = require_within(
        Path(str(decision["manifest"])),
        allowed_write_root,
        "selected manifest",
    )
    manifest_hash = require_hash(
        manifest, str(decision["manifest_sha256"]), "selected manifest"
    )
    manifest_ids = csv_sample_ids(manifest)
    if int(decision["manifest_rows"]) != len(manifest_ids):
        raise ValueError("Main decision manifest row count mismatch")

    path_map = require_within(
        Path(str(decision["dataset_path_map"])),
        run_root,
        "dataset path map",
    )
    path_map_hash = require_hash(
        path_map,
        str(decision["dataset_path_map_sha256"]),
        "dataset path map",
    )
    path_map_payload = json.loads(path_map.read_text(encoding="utf-8"))
    if path_map_payload.get("manifest_sha256") != manifest_hash:
        raise ValueError("Dataset path map is not bound to selected manifest")

    geometry = require_within(
        Path(str(decision["geometry_contract"])),
        run_root,
        "geometry contract",
    )
    geometry_hash = require_hash(
        geometry,
        str(decision["geometry_contract_sha256"]),
        "geometry contract",
    )
    asset_verification = require_within(
        Path(str(decision["model_asset_verification"])),
        run_root,
        "model asset verification",
    )
    asset_verification_hash = require_hash(
        asset_verification,
        str(decision["model_asset_verification_sha256"]),
        "model asset verification",
    )
    asset_verification_payload = json.loads(
        asset_verification.read_text(encoding="utf-8")
    )
    if asset_verification_payload.get("status") != "PASS":
        raise ValueError("Model asset verification is not PASS")
    if (
        asset_verification_payload.get("asset_lock_sha256")
        != decision.get("model_asset_lock_sha256")
    ):
        raise ValueError("Model asset verification lock hash mismatch")

    prepared_root = require_within(
        Path(str(decision["prepared_root"])),
        run_root,
        "prepared root",
    )
    preparation_summary_path = prepared_root / "preparation.summary.json"
    preparation_summary_hash = require_hash(
        preparation_summary_path,
        str(decision["preparation_summary_sha256"]),
        "preparation summary",
    )
    preparation_summary = json.loads(
        preparation_summary_path.read_text(encoding="utf-8")
    )
    expected_summary = {
        "status": "complete",
        "manifest_sha256": manifest_hash,
        "dataset_path_map_sha256": path_map_hash,
        "geometry_contract_sha256": geometry_hash,
        "selected_count": len(manifest_ids),
        "prepared_count": len(manifest_ids),
        "failure_count": 0,
    }
    for key, expected in expected_summary.items():
        if preparation_summary.get(key) != expected:
            raise ValueError(
                f"Preparation summary mismatch for {key}: "
                f"{preparation_summary.get(key)!r} != {expected!r}"
            )
    preparation_index = prepared_root / "preparation_index.csv"
    require_hash(
        preparation_index,
        str(preparation_summary["preparation_index_sha256"]),
        "preparation index",
    )
    prepared_ids = csv_sample_ids(preparation_index)
    if set(prepared_ids) != set(manifest_ids):
        raise ValueError("Prepared sample IDs do not equal manifest sample IDs")
    failures_path = prepared_root / "failures.csv"
    require_hash(
        failures_path,
        str(preparation_summary["failures_sha256"]),
        "preparation failure ledger",
    )
    with failures_path.open("r", encoding="utf-8", newline="") as stream:
        if list(csv.DictReader(stream)):
            raise ValueError("Preparation failure ledger is not empty")

    shards = decision.get("shards")
    if not isinstance(shards, dict) or set(shards) != {
        str(index) for index in EXPECTED_TASKS
    }:
        raise ValueError("Main decision shard map must contain tasks 0 through 7")
    per_method: dict[str, list[str]] = {"GenStereo": [], "ZeroStereo": []}
    validated_shards: dict[int, dict[str, object]] = {}
    for candidate_id, expected_identity in EXPECTED_TASKS.items():
        raw = shards[str(candidate_id)]
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid shard record for task {candidate_id}")
        expected_method, expected_index = expected_identity
        if raw.get("method") != expected_method:
            raise ValueError(f"Task {candidate_id} method mismatch")
        if int(raw.get("shard_index", -1)) != expected_index:
            raise ValueError(f"Task {candidate_id} shard index mismatch")
        selection = require_within(
            Path(str(raw["selection_file"])),
            run_root,
            f"selection for task {candidate_id}",
        )
        selection_hash = require_hash(
            selection,
            str(raw["selection_file_sha256"]),
            f"selection for task {candidate_id}",
        )
        ids = selection_ids(selection)
        if int(raw["sample_count"]) != len(ids):
            raise ValueError(f"Task {candidate_id} selection count mismatch")
        if not set(ids).issubset(set(prepared_ids)):
            raise ValueError(f"Task {candidate_id} contains unprepared samples")
        per_method[expected_method].extend(ids)
        validated_shards[candidate_id] = {
            **raw,
            "selection_file": selection,
            "selection_file_sha256": selection_hash,
            "sample_ids": ids,
        }
    for method, ids in per_method.items():
        if len(ids) != len(set(ids)) or set(ids) != set(manifest_ids):
            raise ValueError(
                f"{method} shards are overlapping or do not cover the manifest"
            )

    selected = validated_shards[task_id]
    return {
        "method": selected["method"],
        "shard_index": int(selected["shard_index"]),
        "sample_count": int(selected["sample_count"]),
        "sample_ids": selected["sample_ids"],
        "selection_file": selected["selection_file"],
        "selection_file_sha256": selected["selection_file_sha256"],
        "prepared_root": prepared_root,
        "choice": decision["choice"],
        "manifest": manifest,
        "manifest_sha256": manifest_hash,
        "dataset_path_map": path_map,
        "dataset_path_map_sha256": path_map_hash,
        "geometry_contract": geometry,
        "geometry_contract_sha256": geometry_hash,
        "model_asset_verification": asset_verification,
        "model_asset_verification_sha256": asset_verification_hash,
        "model_asset_lock_sha256": decision["model_asset_lock_sha256"],
        "decision_sha256": file_sha256(decision_path),
        "preparation_summary_sha256": preparation_summary_hash,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    task = load_and_validate_task(
        decision_path=args.decision,
        task_id=args.task_id,
        run_root=args.run_root,
        allowed_write_root=args.allowed_write_root,
    )
    values = [
        str(task["method"]),
        str(task["shard_index"]),
        str(task["sample_count"]),
        str(task["selection_file"]),
        str(task["prepared_root"]),
        str(task["choice"]),
        str(task["manifest"]),
        str(task["manifest_sha256"]),
        str(task["dataset_path_map"]),
        str(task["dataset_path_map_sha256"]),
        str(task["decision_sha256"]),
        str(task["preparation_summary_sha256"]),
        str(task["selection_file_sha256"]),
    ]
    if any("\n" in value or "\r" in value for value in values):
        raise ValueError("Unsafe newline in main task specification")
    print("\n".join(values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
