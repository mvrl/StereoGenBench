#!/usr/bin/env python3
"""Freeze and prepare an isolated frame-20 extension of the verified PAIR run.

The extension deliberately reuses the verified GenStereo/ZeroStereo G0
pipeline without writing into, or deriving task outputs from, the frame-40
run.  The parent run is used only as hash-bound evidence that the exact model
assets and official-native pipeline completed successfully.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CONTRACT_SCHEMA_VERSION = "stereogenbench-frame20-extension-contract-v1"
FREEZE_SCHEMA_VERSION = "stereogenbench-frame-subset-freeze-v1"
DECISION_SCHEMA_VERSION = "stereogenbench-main-resource-decision-v1"
METHODS = ("GenStereo", "ZeroStereo")
SHARDS_PER_METHOD = 4
REQUIRED_MANIFEST_COLUMNS = {
    "manifest_version",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
}
PAIR_VARIANT_COLUMNS = {"sample_id", "frame_index"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(value: str, label: str) -> str:
    normalized = str(value).strip().lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{label} must be a 64-character SHA-256")
    return normalized


def require_hash(path: Path, expected: str, label: str) -> str:
    expected = _validate_sha256(expected, f"{label} hash")
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {actual} != {expected}")
    return actual


def require_within(path: Path, root: Path, label: str) -> Path:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"{label} escapes allowed root: {resolved_path} not under "
            f"{resolved_root}"
        ) from error
    return resolved_path


def _load_json(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _write_json_exclusive(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _load_csv(path: Path, label: str) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"{label} has no header")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"{label} contains duplicate header names")
        missing = REQUIRED_MANIFEST_COLUMNS - set(fieldnames)
        if missing:
            raise ValueError(f"{label} is missing columns: {sorted(missing)}")
        rows: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Malformed {label} row {row_number}")
            normalized = {
                field: str(row.get(field, "")) for field in fieldnames
            }
            if any(
                not normalized[field].strip()
                for field in REQUIRED_MANIFEST_COLUMNS
            ):
                raise ValueError(f"Empty required field in {label} row {row_number}")
            rows.append(normalized)
    if not rows:
        raise ValueError(f"{label} contains no rows")
    return fieldnames, rows


def _parse_frame(row: dict[str, str], label: str) -> int:
    try:
        return int(row["frame_index"])
    except ValueError as error:
        raise ValueError(
            f"Invalid frame_index in {label}: {row['frame_index']!r}"
        ) from error


def validate_two_frame_source(
    rows: list[dict[str, str]],
    *,
    selected_frame: int,
    expected_source_rows: int,
    expected_output_rows: int,
    expected_scenes: int,
) -> list[dict[str, str]]:
    if len(rows) != expected_source_rows:
        raise ValueError(
            f"Source row count mismatch: {len(rows)} != {expected_source_rows}"
        )
    sample_ids = [row["sample_id"].strip() for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Source manifest contains duplicate sample IDs")

    by_pair: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_pair[row["pair_id"].strip()].append(row)
    if len(by_pair) != expected_output_rows:
        raise ValueError(
            f"Source pair count mismatch: {len(by_pair)} != "
            f"{expected_output_rows}"
        )

    selected: list[dict[str, str]] = []
    for pair_id, pair_rows in by_pair.items():
        frames = {_parse_frame(row, f"pair {pair_id}") for row in pair_rows}
        if len(pair_rows) != 2 or frames != {20, 40}:
            raise ValueError(
                f"Pair {pair_id} must contain exactly frames 20 and 40"
            )
        ordered = sorted(pair_rows, key=lambda row: _parse_frame(row, pair_id))
        first, second = ordered
        for field in first:
            if field in PAIR_VARIANT_COLUMNS:
                continue
            if first[field] != second[field]:
                raise ValueError(
                    f"Frame metadata mismatch for pair {pair_id}, field {field}"
                )
        for row in pair_rows:
            frame = _parse_frame(row, pair_id)
            expected_suffix = f"__f{frame:03d}"
            if not row["sample_id"].strip().endswith(expected_suffix):
                raise ValueError(
                    f"Sample ID/frame mismatch for {row['sample_id']!r}"
                )
            if frame == selected_frame:
                selected.append(row)

    selected_ids = [row["sample_id"].strip() for row in selected]
    if len(selected) != expected_output_rows:
        raise ValueError(
            f"Selected row count mismatch: {len(selected)} != "
            f"{expected_output_rows}"
        )
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Selected manifest contains duplicate sample IDs")
    scenes = {row["scene_label"].strip() for row in selected}
    if len(scenes) != expected_scenes:
        raise ValueError(
            f"Selected scene count mismatch: {len(scenes)} != {expected_scenes}"
        )
    return selected


def freeze_frame_manifest(
    source_manifest: Path,
    output_manifest: Path,
    summary_json: Path,
    *,
    expected_source_sha256: str,
    selected_frame: int = 20,
    expected_source_rows: int = 1666,
    expected_output_rows: int = 833,
    expected_scenes: int = 281,
) -> dict[str, Any]:
    source_manifest = source_manifest.resolve()
    output_manifest = output_manifest.resolve()
    summary_json = summary_json.resolve()
    if len({source_manifest, output_manifest, summary_json}) != 3:
        raise ValueError("Source, output, and summary paths must be distinct")
    if output_manifest.exists() or summary_json.exists():
        raise FileExistsError("Refusing to overwrite a frozen manifest artifact")

    source_hash = require_hash(
        source_manifest, expected_source_sha256, "two-frame source manifest"
    )
    fieldnames, rows = _load_csv(source_manifest, "two-frame source manifest")
    selected = validate_two_frame_source(
        rows,
        selected_frame=selected_frame,
        expected_source_rows=expected_source_rows,
        expected_output_rows=expected_output_rows,
        expected_scenes=expected_scenes,
    )

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            lineterminator="\n",
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(selected)
    output_hash = file_sha256(output_manifest)
    summary = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "status": "FROZEN",
        "builder_sha256": file_sha256(Path(__file__).resolve()),
        "source_manifest_name": source_manifest.name,
        "source_manifest_sha256": source_hash,
        "source_row_count": len(rows),
        "selected_frame_index": selected_frame,
        "manifest_name": output_manifest.name,
        "manifest_sha256": output_hash,
        "manifest_rows": len(selected),
        "manifest_pairs": len({row["pair_id"] for row in selected}),
        "manifest_scenes": len({row["scene_label"] for row in selected}),
        "selection_rule": "exact frame_index match; preserve source row order",
    }
    _write_json_exclusive(summary_json, summary)
    return summary


def _resolved_equal(left: Path, right: Path) -> bool:
    return left.resolve() == right.resolve()


def _contract_path(root: Path, relative: str, label: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"{label} must be a non-empty relative path")
    return require_within(root / relative, root, label)


def _validate_manifest_and_summary(
    contract: dict[str, Any],
    control_root: Path,
) -> tuple[Path, str, list[dict[str, str]]]:
    source = _contract_path(
        control_root,
        str(contract["input"]["source_manifest_relpath"]),
        "source manifest",
    )
    source_hash = require_hash(
        source,
        str(contract["input"]["source_manifest_sha256"]),
        "source manifest",
    )
    manifest = _contract_path(
        control_root,
        str(contract["input"]["manifest_relpath"]),
        "frame-20 manifest",
    )
    manifest_hash = require_hash(
        manifest,
        str(contract["input"]["manifest_sha256"]),
        "frame-20 manifest",
    )
    summary_path = _contract_path(
        control_root,
        str(contract["input"]["manifest_summary_relpath"]),
        "frame-20 manifest summary",
    )
    require_hash(
        summary_path,
        str(contract["input"]["manifest_summary_sha256"]),
        "frame-20 manifest summary",
    )
    summary = _load_json(summary_path, "frame-20 manifest summary")
    expected_summary = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "status": "FROZEN",
        "source_manifest_sha256": source_hash,
        "manifest_sha256": manifest_hash,
        "selected_frame_index": int(contract["input"]["frame_index"]),
        "manifest_rows": int(contract["input"]["rows"]),
        "manifest_scenes": int(contract["input"]["scenes"]),
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            raise ValueError(
                f"Manifest summary mismatch for {key}: "
                f"{summary.get(key)!r} != {expected!r}"
            )

    _, source_rows = _load_csv(source, "two-frame source manifest")
    selected = validate_two_frame_source(
        source_rows,
        selected_frame=int(contract["input"]["frame_index"]),
        expected_source_rows=int(contract["input"]["source_rows"]),
        expected_output_rows=int(contract["input"]["rows"]),
        expected_scenes=int(contract["input"]["scenes"]),
    )
    _, frozen_rows = _load_csv(manifest, "frame-20 manifest")
    if frozen_rows != selected:
        raise ValueError(
            "Frozen frame-20 manifest is not the exact ordered source subset"
        )
    return manifest, manifest_hash, frozen_rows


def _validate_parent_evidence(
    contract: dict[str, Any],
    parent_run_root: Path,
) -> dict[str, str]:
    evidence = contract["parent_evidence"]
    validated: dict[str, str] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for label in (
        "main_decision",
        "collection_summary",
        "postprocess_complete",
        "model_asset_lock",
        "geometry_contract",
    ):
        record = evidence[label]
        path = _contract_path(
            parent_run_root, str(record["relpath"]), f"parent {label}"
        )
        validated[label] = require_hash(
            path, str(record["sha256"]), f"parent {label}"
        )
        payloads[label] = _load_json(path, f"parent {label}")

    main = payloads["main_decision"]
    if (
        main.get("status") != "PASS"
        or main.get("choice") != "full"
        or main.get("manifest_sha256")
        != evidence["frame40_manifest_sha256"]
        or int(main.get("manifest_rows", -1)) != 833
    ):
        raise ValueError("Parent main decision is not the completed frame-40 full run")

    collection = payloads["collection_summary"]
    if (
        collection.get("status") != "complete"
        or collection.get("main_array_job_id")
        != str(evidence["main_array_job_id"])
        or collection.get("decision_sha256") != validated["main_decision"]
        or collection.get("manifest_sha256")
        != evidence["frame40_manifest_sha256"]
    ):
        raise ValueError("Parent collection summary identity mismatch")
    methods = collection.get("methods")
    if not isinstance(methods, dict) or set(methods) != set(METHODS):
        raise ValueError("Parent collection does not contain the exact two methods")
    for method in METHODS:
        record = methods[method]
        if (
            not isinstance(record, dict)
            or int(record.get("sample_count", -1)) != 833
            or not isinstance(record.get("files"), dict)
            or len(record["files"]) != 833
        ):
            raise ValueError(f"Parent collection is incomplete for {method}")

    postprocess = payloads["postprocess_complete"]
    if (
        postprocess.get("status") != "complete"
        or postprocess.get("main_array_job_id")
        != str(evidence["main_array_job_id"])
        or postprocess.get("decision_sha256") != validated["main_decision"]
        or postprocess.get("manifest_sha256")
        != evidence["frame40_manifest_sha256"]
    ):
        raise ValueError("Parent postprocess completion identity mismatch")
    if payloads["model_asset_lock"].get("status") != "FROZEN":
        raise ValueError("Parent model asset lock is not frozen")
    if payloads["geometry_contract"].get("status") != "PASS":
        raise ValueError("Parent G0 geometry contract is not PASS")
    return validated


def validate_static_contract(
    contract_path: Path,
    *,
    expected_contract_sha256: str,
    allowed_write_root: Path,
    control_root: Path,
    run_root: Path,
    parent_run_root: Path,
    dataset_root: Path,
) -> dict[str, Any]:
    allowed_write_root = allowed_write_root.resolve()
    control_root = require_within(
        control_root, allowed_write_root, "control root"
    )
    run_root = require_within(run_root, allowed_write_root, "frame-20 run root")
    parent_run_root = require_within(
        parent_run_root, allowed_write_root, "parent run root"
    )
    if _resolved_equal(run_root, parent_run_root):
        raise ValueError("Frame-20 run root must differ from the parent run")
    try:
        run_root.relative_to(parent_run_root)
        nested = True
    except ValueError:
        nested = False
    try:
        parent_run_root.relative_to(run_root)
        contains_parent = True
    except ValueError:
        contains_parent = False
    if nested or contains_parent:
        raise ValueError("Frame-20 and parent run roots must be disjoint")

    contract_path = require_within(
        contract_path, run_root, "frame-20 contract"
    )
    contract_hash = require_hash(
        contract_path, expected_contract_sha256, "frame-20 contract"
    )
    contract = _load_json(contract_path, "frame-20 contract")
    if (
        contract.get("schema_version") != CONTRACT_SCHEMA_VERSION
        or contract.get("status") != "FROZEN"
        or contract.get("experiment_id") != "EXP-PAIR-FRAME20-01"
        or contract.get("study_scope") != "frame20_only_extension"
    ):
        raise ValueError("Invalid frame-20 extension contract identity")

    remote = contract["remote"]
    expected_paths = {
        "allowed_write_root": allowed_write_root,
        "control_root": control_root,
        "run_root": run_root,
        "parent_run_root": parent_run_root,
        "dataset_root": dataset_root.resolve(),
    }
    for key, expected in expected_paths.items():
        observed = Path(str(remote[key])).resolve()
        if observed != expected:
            raise ValueError(
                f"Contract remote path mismatch for {key}: "
                f"{observed} != {expected}"
            )
    if not dataset_root.resolve().is_dir():
        raise FileNotFoundError(dataset_root)
    if contract["dataset_policy"] != {
        "access": "read_only",
        "huggingface_sync": False,
        "use_current_server_bytes": True,
    }:
        raise ValueError("Dataset policy is not the exact read-only/no-sync policy")

    scheduler = contract["scheduler"]
    expected_scheduler = {
        "array": "0-7%2",
        "gpus_per_task": 1,
        "frame20_gpu_concurrency_cap": 2,
        "b300_reserved_gpu_capacity": 2,
        "combined_chain_gpu_cap": 4,
        "partitions": ["general-preempt-gpu", "general-gpu"],
        "excluded_nodes": ["c2-gpu-018", "c2-gpu-019"],
    }
    for key, expected in expected_scheduler.items():
        if scheduler.get(key) != expected:
            raise ValueError(
                f"Scheduler contract mismatch for {key}: "
                f"{scheduler.get(key)!r} != {expected!r}"
            )
    if contract["sharding"] != {
        "methods": list(METHODS),
        "shards_per_method": SHARDS_PER_METHOD,
        "strategy": "manifest order round-robin over four shards per method",
    }:
        raise ValueError("Invalid frame-20 shard contract")
    if contract["reuse"] != {
        "variant": "official_native",
        "seed": 42,
        "genstereo_infer_size": 768,
        "zerostereo_inference_steps": 50,
        "model_asset_lock_relpath": "01_asset_lock/model_asset_lock.json",
        "geometry_contract_relpath": (
            "04_preflight/geometry/g0_geometry_contract.json"
        ),
    }:
        raise ValueError("Invalid frame-20 pipeline reuse contract")
    if contract["outputs"] != {
        "decision_relpath": "04_preflight/main_decision.json",
        "prepare_attempts_relpath": "04_preflight/frame20_control",
        "prediction_attempts_relpath": "05_predictions/main_attempts",
        "canonical_predictions_relpath": "05_predictions/canonical",
        "metrics_relpath": "06_metrics/frame20",
        "analysis_relpath": "07_analysis/frame20_descriptive",
        "logs_relpath": "logs",
    }:
        raise ValueError("Invalid frame-20 output path contract")
    if contract["claim_boundary"] != (
        "Frame-20 is an isolated extension. It does not alter, overwrite, "
        "or reuse the author-approved frame-40 decision result."
    ):
        raise ValueError("Unexpected claim boundary")

    manifest, manifest_hash, manifest_rows = _validate_manifest_and_summary(
        contract, control_root
    )
    source_hashes: dict[str, str] = {}
    for relative, expected_hash in contract["analysis_sources"].items():
        path = _contract_path(control_root, relative, "analysis source")
        source_hashes[relative] = require_hash(
            path, expected_hash, f"analysis source {relative}"
        )
    parent_hashes = _validate_parent_evidence(contract, parent_run_root)
    return {
        "contract": contract,
        "contract_sha256": contract_hash,
        "manifest": manifest,
        "manifest_sha256": manifest_hash,
        "manifest_rows": manifest_rows,
        "analysis_source_hashes": source_hashes,
        "parent_hashes": parent_hashes,
        "run_root": run_root,
        "parent_run_root": parent_run_root,
        "control_root": control_root,
        "dataset_root": dataset_root.resolve(),
    }


def _csv_ids(path: Path, label: str) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "sample_id" not in set(reader.fieldnames or []):
            raise ValueError(f"{label} is missing sample_id")
        values = [str(row["sample_id"]).strip() for row in reader]
    if not values or any(not value for value in values):
        raise ValueError(f"{label} contains empty sample IDs")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} contains duplicate sample IDs")
    return values


def finalize_run(
    contract_path: Path,
    *,
    expected_contract_sha256: str,
    allowed_write_root: Path,
    control_root: Path,
    run_root: Path,
    parent_run_root: Path,
    dataset_root: Path,
    dataset_path_map: Path,
    prepared_root: Path,
    model_asset_verification: Path,
    shard_root: Path,
    output_decision: Path,
    prepare_job_id: str,
) -> dict[str, Any]:
    static = validate_static_contract(
        contract_path,
        expected_contract_sha256=expected_contract_sha256,
        allowed_write_root=allowed_write_root,
        control_root=control_root,
        run_root=run_root,
        parent_run_root=parent_run_root,
        dataset_root=dataset_root,
    )
    run_root = static["run_root"]
    manifest = static["manifest"]
    manifest_hash = static["manifest_sha256"]
    manifest_ids = [row["sample_id"].strip() for row in static["manifest_rows"]]
    contract = static["contract"]

    dataset_path_map = require_within(
        dataset_path_map, run_root, "frame-20 dataset path map"
    )
    prepared_root = require_within(
        prepared_root, run_root, "frame-20 prepared root"
    )
    model_asset_verification = require_within(
        model_asset_verification, run_root, "frame-20 model asset verification"
    )
    shard_root = require_within(shard_root, run_root, "frame-20 shard root")
    output_decision = require_within(
        output_decision, run_root, "frame-20 main decision"
    )
    if output_decision.exists():
        raise FileExistsError(f"Refusing to overwrite {output_decision}")
    if shard_root.exists() and any(shard_root.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty {shard_root}")

    path_map_hash = file_sha256(dataset_path_map)
    path_map = _load_json(dataset_path_map, "frame-20 dataset path map")
    if (
        path_map.get("status") != "PASS"
        or path_map.get("manifest_sha256") != manifest_hash
        or Path(str(path_map.get("raw_dataset_root", ""))).resolve()
        != dataset_root.resolve()
        or int(path_map.get("scene_count", -1))
        != int(contract["input"]["scenes"])
    ):
        raise ValueError("Frame-20 dataset path map identity mismatch")

    asset_verification_hash = file_sha256(model_asset_verification)
    asset_verification = _load_json(
        model_asset_verification, "frame-20 model asset verification"
    )
    expected_asset_lock_hash = static["parent_hashes"]["model_asset_lock"]
    if (
        asset_verification.get("status") != "PASS"
        or asset_verification.get("asset_lock_sha256")
        != expected_asset_lock_hash
    ):
        raise ValueError("Frame-20 model asset verification is not PASS")
    copied_asset_lock = _contract_path(
        run_root,
        str(contract["reuse"]["model_asset_lock_relpath"]),
        "copied frame-20 model asset lock",
    )
    require_hash(
        copied_asset_lock,
        expected_asset_lock_hash,
        "copied frame-20 model asset lock",
    )
    copied_geometry = _contract_path(
        run_root,
        str(contract["reuse"]["geometry_contract_relpath"]),
        "copied frame-20 geometry contract",
    )
    require_hash(
        copied_geometry,
        static["parent_hashes"]["geometry_contract"],
        "copied frame-20 geometry contract",
    )

    summary_path = prepared_root / "preparation.summary.json"
    summary_hash = file_sha256(summary_path)
    summary = _load_json(summary_path, "frame-20 preparation summary")
    expected_preparation = {
        "status": "complete",
        "manifest_sha256": manifest_hash,
        "dataset_path_map_sha256": path_map_hash,
        "geometry_contract_sha256": static["parent_hashes"][
            "geometry_contract"
        ],
        "selected_count": len(manifest_ids),
        "prepared_count": len(manifest_ids),
        "failure_count": 0,
    }
    for key, expected in expected_preparation.items():
        if summary.get(key) != expected:
            raise ValueError(
                f"Preparation summary mismatch for {key}: "
                f"{summary.get(key)!r} != {expected!r}"
            )
    index_path = prepared_root / "preparation_index.csv"
    require_hash(
        index_path,
        str(summary["preparation_index_sha256"]),
        "frame-20 preparation index",
    )
    if set(_csv_ids(index_path, "frame-20 preparation index")) != set(
        manifest_ids
    ):
        raise ValueError("Prepared sample IDs do not match the frame-20 manifest")
    failure_path = prepared_root / "failures.csv"
    require_hash(
        failure_path,
        str(summary["failures_sha256"]),
        "frame-20 preparation failures",
    )
    with failure_path.open("r", encoding="utf-8", newline="") as stream:
        if list(csv.DictReader(stream)):
            raise ValueError("Frame-20 preparation failure ledger is not empty")

    shard_root.mkdir(parents=True, exist_ok=False)
    shards: dict[str, dict[str, Any]] = {}
    for method_index, method in enumerate(METHODS):
        for shard_index in range(SHARDS_PER_METHOD):
            task_id = method_index * SHARDS_PER_METHOD + shard_index
            selected_ids = manifest_ids[shard_index::SHARDS_PER_METHOD]
            selection = shard_root / f"{method}.shard_{shard_index:02d}.txt"
            with selection.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write("\n".join(selected_ids) + "\n")
            shards[str(task_id)] = {
                "method": method,
                "shard_index": shard_index,
                "sample_count": len(selected_ids),
                "selection_file": str(selection.resolve()),
                "selection_file_sha256": file_sha256(selection),
            }

    decision = {
        "schema_version": DECISION_SCHEMA_VERSION,
        "status": "PASS",
        "choice": "full",
        "experiment_id": contract["experiment_id"],
        "study_scope": contract["study_scope"],
        "claim_validation_status": "descriptive_frame20_extension_only",
        "extension_contract": str(contract_path.resolve()),
        "extension_contract_sha256": static["contract_sha256"],
        "parent_run_root": str(static["parent_run_root"]),
        "parent_main_decision_sha256": static["parent_hashes"]["main_decision"],
        "parent_collection_summary_sha256": static["parent_hashes"][
            "collection_summary"
        ],
        "parent_postprocess_complete_sha256": static["parent_hashes"][
            "postprocess_complete"
        ],
        "manifest": str(manifest),
        "manifest_sha256": manifest_hash,
        "manifest_rows": len(manifest_ids),
        "frame_index": int(contract["input"]["frame_index"]),
        "dataset_path_map": str(dataset_path_map),
        "dataset_path_map_sha256": path_map_hash,
        "geometry_contract": str(copied_geometry),
        "geometry_contract_sha256": static["parent_hashes"][
            "geometry_contract"
        ],
        "model_asset_verification": str(model_asset_verification),
        "model_asset_verification_sha256": asset_verification_hash,
        "model_asset_lock_sha256": expected_asset_lock_hash,
        "prepared_root": str(prepared_root),
        "preparation_summary_sha256": summary_hash,
        "prepare_job_id": str(prepare_job_id),
        "shards_per_method": SHARDS_PER_METHOD,
        "gpu_array_concurrency_cap": 2,
        "b300_reserved_gpu_capacity": 2,
        "combined_chain_gpu_cap": 4,
        "shards": shards,
        "decided_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_exclusive(output_decision, decision)
    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze-manifest")
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--expected-source-sha256", required=True)
    freeze.add_argument("--selected-frame", type=int, default=20)
    freeze.add_argument("--expected-source-rows", type=int, default=1666)
    freeze.add_argument("--expected-output-rows", type=int, default=833)
    freeze.add_argument("--expected-scenes", type=int, default=281)
    freeze.add_argument("--output-manifest", type=Path, required=True)
    freeze.add_argument("--summary-json", type=Path, required=True)

    for name in ("validate-static", "finalize-run"):
        command = subparsers.add_parser(name)
        command.add_argument("--contract", type=Path, required=True)
        command.add_argument("--expected-contract-sha256", required=True)
        command.add_argument("--allowed-write-root", type=Path, required=True)
        command.add_argument("--control-root", type=Path, required=True)
        command.add_argument("--run-root", type=Path, required=True)
        command.add_argument("--parent-run-root", type=Path, required=True)
        command.add_argument("--dataset-root", type=Path, required=True)
        if name == "finalize-run":
            command.add_argument("--dataset-path-map", type=Path, required=True)
            command.add_argument("--prepared-root", type=Path, required=True)
            command.add_argument(
                "--model-asset-verification", type=Path, required=True
            )
            command.add_argument("--shard-root", type=Path, required=True)
            command.add_argument("--output-decision", type=Path, required=True)
            command.add_argument("--prepare-job-id", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "freeze-manifest":
        result = freeze_frame_manifest(
            args.source_manifest,
            args.output_manifest,
            args.summary_json,
            expected_source_sha256=args.expected_source_sha256,
            selected_frame=args.selected_frame,
            expected_source_rows=args.expected_source_rows,
            expected_output_rows=args.expected_output_rows,
            expected_scenes=args.expected_scenes,
        )
    elif args.command == "validate-static":
        validated = validate_static_contract(
            args.contract,
            expected_contract_sha256=args.expected_contract_sha256,
            allowed_write_root=args.allowed_write_root,
            control_root=args.control_root,
            run_root=args.run_root,
            parent_run_root=args.parent_run_root,
            dataset_root=args.dataset_root,
        )
        result = {
            "status": "PASS",
            "contract_sha256": validated["contract_sha256"],
            "manifest_sha256": validated["manifest_sha256"],
            "manifest_rows": len(validated["manifest_rows"]),
            "parent_hashes": validated["parent_hashes"],
        }
    elif args.command == "finalize-run":
        result = finalize_run(
            args.contract,
            expected_contract_sha256=args.expected_contract_sha256,
            allowed_write_root=args.allowed_write_root,
            control_root=args.control_root,
            run_root=args.run_root,
            parent_run_root=args.parent_run_root,
            dataset_root=args.dataset_root,
            dataset_path_map=args.dataset_path_map,
            prepared_root=args.prepared_root,
            model_asset_verification=args.model_asset_verification,
            shard_root=args.shard_root,
            output_decision=args.output_decision,
            prepare_job_id=args.prepare_job_id,
        )
    else:  # pragma: no cover - argparse enforces the command
        raise AssertionError(args.command)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
