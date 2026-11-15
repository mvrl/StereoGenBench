#!/usr/bin/env python3
"""Freeze Table-5 prediction assets and build the all-method task plan.

This stage is deliberately expensive: it SHA-256 hashes every available
``generated_right.mp4`` in the frozen variants, plus every selected source and
target MP4 and every selected disparity NPZ consumed by the frozen evaluator.
It writes nothing until every cardinality, mapping, and hash check has passed.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from all11_common import (
    TASK_FIELDS,
    ContractError,
    assert_new_directory,
    canonical_json_sha256,
    load_config,
    require_sha256,
    runtime_signature,
    sha256_file,
    write_csv_exclusive,
    write_json_exclusive,
)


ASSET_FIELDS = (
    "branch",
    "asset_kind",
    "method",
    "variant",
    "sample_view_id",
    "selected",
    "path",
    "size_bytes",
    "sha256",
)


def select_complete_case(
    manifest_ids: set[str],
    method_sets: list[set[str]],
    selection_policy: str,
    expected_selected_rows: int,
    branch_name: str,
) -> list[str]:
    if not method_sets:
        raise ContractError(f"no methods supplied for branch {branch_name}")
    intersection = set.intersection(*method_sets)
    if selection_policy == "all_methods_exact_manifest":
        selected = set(manifest_ids)
    elif selection_policy == "all_method_complete_case_intersection":
        selected = intersection
    else:
        raise ContractError(
            f"unsupported branch selection policy: {selection_policy}"
        )
    if selected != intersection:
        raise ContractError(
            f"selected panel is not the exact all-method intersection for "
            f"{branch_name}"
        )
    if len(selected) != expected_selected_rows:
        raise ContractError(
            f"complete-case cardinality mismatch for {branch_name}: "
            f"expected={expected_selected_rows}, observed={len(selected)}"
        )
    return sorted(selected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_manifest(
    path: Path, expected_sha256: str, expected_rows: int
) -> tuple[list[str], list[dict[str, str]]]:
    require_sha256(path, expected_sha256, "branch manifest")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ContractError(f"manifest has no header: {path}")
        fields = list(reader.fieldnames)
        rows = [dict(row) for row in reader]
    required = {
        "sample_view_id",
        "sample_id",
        "map_name",
        "scene_name",
        "source_view",
        "target_view",
        "source_rgb",
        "target_rgb",
        "frames",
        "gt_disparity_npz",
    }
    missing_fields = sorted(required - set(fields))
    if missing_fields:
        raise ContractError(f"manifest {path} is missing fields: {missing_fields}")
    if len(rows) != expected_rows:
        raise ContractError(
            f"manifest row count mismatch: expected={expected_rows}, "
            f"observed={len(rows)}, path={path}"
        )
    ids = [row["sample_view_id"].strip() for row in rows]
    if any(not sample_id for sample_id in ids):
        raise ContractError(f"manifest contains an empty sample_view_id: {path}")
    if len(set(ids)) != len(ids):
        raise ContractError(f"manifest sample_view_id is not unique: {path}")
    if any(row["source_view"].strip() != "left" for row in rows):
        raise ContractError(f"manifest contains a non-left source view: {path}")
    if any(row["target_view"].strip() != "right" for row in rows):
        raise ContractError(f"manifest contains a non-right target view: {path}")
    for row in rows:
        try:
            frames = int(row["frames"])
        except ValueError as exc:
            raise ContractError(
                f"invalid frame count for {row['sample_view_id']}: {row['frames']!r}"
            ) from exc
        if frames <= 0:
            raise ContractError(
                f"non-positive frame count for {row['sample_view_id']}: {frames}"
            )
        for field in ("source_rgb", "target_rgb"):
            candidate = Path(row[field])
            if (
                not candidate.is_absolute()
                or candidate.suffix.lower() != ".mp4"
                or not candidate.is_file()
            ):
                raise ContractError(
                    f"manifest {field} is missing, non-MP4, or non-absolute for "
                    f"{row['sample_view_id']}: {candidate}"
                )
        disparity = Path(row["gt_disparity_npz"])
        if (
            not disparity.is_absolute()
            or disparity.suffix.lower() != ".npz"
            or not disparity.is_file()
        ):
            raise ContractError(
                f"manifest disparity is missing, non-NPZ, or non-absolute for "
                f"{row['sample_view_id']}: {disparity}"
            )
    return fields, rows


def prediction_map(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise ContractError(f"prediction root is missing: {root}")
    result: dict[str, Path] = {}
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        prediction = entry / "generated_right.mp4"
        if prediction.is_file():
            if entry.name in result:
                raise ContractError(
                    f"duplicate sample directory in prediction root: {entry.name}"
                )
            result[entry.name] = prediction
    return result


def _hash_asset(path: Path, cache: dict[Path, tuple[int, str]]) -> tuple[int, str]:
    canonical = path.resolve()
    if canonical in cache:
        return cache[canonical]
    if not path.is_file():
        raise ContractError(f"asset is missing or not a regular file: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ContractError(f"asset is empty: {path}")
    digest = sha256_file(path)
    cache[canonical] = (size, digest)
    return size, digest


def build_task_plan(
    config: Mapping[str, Any],
    output_dir: Path,
    selected_counts: Mapping[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    task_id = 0
    shards = int(config["shards_per_cell"])
    method_by_name = {method["method"]: method for method in config["methods"]}
    for branch in config["branches"]:
        branch_name = str(branch["branch"])
        selected_manifest = (
            output_dir / "selected_manifests" / f"{branch_name}.csv"
        ).resolve()
        for grid in config["grids"]:
            for method_name in method_by_name:
                method = method_by_name[method_name]
                for shard_index in range(shards):
                    rows.append(
                        {
                            "task_id": task_id,
                            "branch": branch_name,
                            "method": method_name,
                            "variant": method["variant"],
                            "media_type": method["media_type"],
                            "tier": method["tier"],
                            "grid_id": grid["grid_id"],
                            "width": grid["width"],
                            "height": grid["height"],
                            "shard_index": shard_index,
                            "num_shards": shards,
                            "selected_manifest": str(selected_manifest),
                            "selected_count": selected_counts[branch_name],
                            "prediction_root": method["prediction_roots"][branch_name],
                        }
                    )
                    task_id += 1
    if len(rows) != int(config["expected_task_count"]):
        raise ContractError(
            f"derived task count mismatch: expected={config['expected_task_count']}, "
            f"observed={len(rows)}"
        )
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    config = load_config(args.config, args.expected_config_sha256)
    allowed_root = Path(config["server"]["allowed_run_root"])
    assert_new_directory(args.output_dir, allowed_root)
    frozen_runtime = runtime_signature()

    evaluator = Path(config["server"]["evaluator"]["path"])
    evaluator_sha = require_sha256(
        evaluator, config["server"]["evaluator"]["sha256"], "frozen evaluator"
    )

    branch_manifest_fields: dict[str, list[str]] = {}
    branch_rows: dict[str, list[dict[str, str]]] = {}
    branch_row_by_id: dict[str, dict[str, dict[str, str]]] = {}
    branch_manifest_sha: dict[str, str] = {}
    for branch in config["branches"]:
        branch_name = branch["branch"]
        manifest = Path(branch["manifest"])
        fields, rows = read_manifest(
            manifest,
            branch["manifest_sha256"],
            int(branch["expected_manifest_rows"]),
        )
        branch_manifest_fields[branch_name] = fields
        branch_rows[branch_name] = rows
        branch_row_by_id[branch_name] = {
            row["sample_view_id"].strip(): row for row in rows
        }
        branch_manifest_sha[branch_name] = branch["manifest_sha256"]

    prediction_maps: dict[tuple[str, str], dict[str, Path]] = {}
    observed_counts: dict[str, dict[str, int]] = {}
    for branch in config["branches"]:
        branch_name = branch["branch"]
        manifest_ids = set(branch_row_by_id[branch_name])
        observed_counts[branch_name] = {}
        for method in config["methods"]:
            method_name = method["method"]
            root = Path(method["prediction_roots"][branch_name])
            mapping = prediction_map(root)
            prediction_maps[(branch_name, method_name)] = mapping
            observed_ids = set(mapping)
            expected_count = int(method["expected_prediction_counts"][branch_name])
            if len(observed_ids) != expected_count:
                raise ContractError(
                    f"prediction count mismatch for {branch_name}/{method_name}: "
                    f"expected={expected_count}, observed={len(observed_ids)}"
                )
            extras = sorted(observed_ids - manifest_ids)
            if extras:
                raise ContractError(
                    f"prediction IDs outside the manifest for "
                    f"{branch_name}/{method_name}: {extras[:10]}"
                )
            if branch["selection_policy"] == "all_methods_exact_manifest":
                missing = sorted(manifest_ids - observed_ids)
                if missing:
                    raise ContractError(
                        f"uniform coverage is incomplete for {method_name}: "
                        f"missing={missing[:10]}"
                    )
            observed_counts[branch_name][method_name] = len(observed_ids)

    selected_ids: dict[str, list[str]] = {}
    for branch in config["branches"]:
        branch_name = branch["branch"]
        manifest_ids = set(branch_row_by_id[branch_name])
        method_sets = [
            set(prediction_maps[(branch_name, method["method"])])
            for method in config["methods"]
        ]
        selected_ids[branch_name] = select_complete_case(
            manifest_ids,
            method_sets,
            str(branch["selection_policy"]),
            int(branch["expected_selected_rows"]),
            str(branch_name),
        )

    asset_rows: list[dict[str, Any]] = []
    hash_cache: dict[Path, tuple[int, str]] = {}
    for branch in config["branches"]:
        branch_name = branch["branch"]
        selected_set = set(selected_ids[branch_name])
        for method in config["methods"]:
            method_name = method["method"]
            variant = method["variant"]
            mapping = prediction_maps[(branch_name, method_name)]
            for sample_view_id, prediction in sorted(mapping.items()):
                size, digest = _hash_asset(prediction, hash_cache)
                asset_rows.append(
                    {
                        "branch": branch_name,
                        "asset_kind": "prediction",
                        "method": method_name,
                        "variant": variant,
                        "sample_view_id": sample_view_id,
                        "selected": str(sample_view_id in selected_set).lower(),
                        "path": str(prediction.resolve()),
                        "size_bytes": size,
                        "sha256": digest,
                    }
                )
        for sample_view_id in selected_ids[branch_name]:
            row = branch_row_by_id[branch_name][sample_view_id]
            for asset_kind, field in (
                ("source", "source_rgb"),
                ("target", "target_rgb"),
                ("disparity", "gt_disparity_npz"),
            ):
                path = Path(row[field])
                size, digest = _hash_asset(path, hash_cache)
                asset_rows.append(
                    {
                        "branch": branch_name,
                        "asset_kind": asset_kind,
                        "method": "",
                        "variant": "",
                        "sample_view_id": sample_view_id,
                        "selected": "true",
                        "path": str(path.resolve()),
                        "size_bytes": size,
                        "sha256": digest,
                    }
                )
    asset_rows.sort(
        key=lambda row: (
            row["branch"],
            row["asset_kind"],
            row["method"],
            row["sample_view_id"],
        )
    )
    expected_prediction_assets = sum(
        int(method["expected_prediction_counts"][branch["branch"]])
        for branch in config["branches"]
        for method in config["methods"]
    )
    expected_selected_media_assets = 3 * sum(
        int(branch["expected_selected_rows"]) for branch in config["branches"]
    )
    expected_asset_rows = (
        expected_prediction_assets + expected_selected_media_assets
    )
    if len(asset_rows) != expected_asset_rows:
        raise ContractError(
            f"asset-inventory cardinality mismatch: expected={expected_asset_rows}, "
            f"observed={len(asset_rows)}"
        )

    selected_counts = {
        branch_name: len(ids) for branch_name, ids in selected_ids.items()
    }
    task_plan = build_task_plan(config, args.output_dir, selected_counts)
    expected_merged_rows = sum(
        selected_counts[branch["branch"]]
        * len(config["methods"])
        * len(config["grids"])
        for branch in config["branches"]
    )
    if expected_merged_rows != int(config["expected_merged_rows"]):
        raise ContractError(
            f"merged-row contract mismatch: expected={config['expected_merged_rows']}, "
            f"observed={expected_merged_rows}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    selected_manifest_hashes: dict[str, str] = {}
    for branch in config["branches"]:
        branch_name = branch["branch"]
        selected_path = (
            args.output_dir / "selected_manifests" / f"{branch_name}.csv"
        )
        selected_set = set(selected_ids[branch_name])
        rows = [
            row
            for row in branch_rows[branch_name]
            if row["sample_view_id"].strip() in selected_set
        ]
        rows.sort(key=lambda row: row["sample_view_id"])
        write_csv_exclusive(
            selected_path, branch_manifest_fields[branch_name], rows
        )
        selected_manifest_hashes[branch_name] = sha256_file(selected_path)

    inventory_path = args.output_dir / "asset_inventory.csv"
    write_csv_exclusive(inventory_path, ASSET_FIELDS, asset_rows)
    task_plan_path = args.output_dir / "task_plan.csv"
    write_csv_exclusive(task_plan_path, TASK_FIELDS, task_plan)

    selection_payload = {
        "schema_version": "stereogenbench-resolution-all11-selection-v1",
        "config_sha256": args.expected_config_sha256,
        "branches": {
            branch_name: {
                "selected_count": len(ids),
                "selected_ids": ids,
                "selected_ids_sha256": canonical_json_sha256(ids),
                "selected_manifest_sha256": selected_manifest_hashes[branch_name],
            }
            for branch_name, ids in selected_ids.items()
        },
    }
    selection_path = args.output_dir / "selection.json"
    write_json_exclusive(selection_path, selection_payload)

    summary = {
        "schema_version": "stereogenbench-resolution-all11-inventory-v1",
        "status": "complete",
        "experiment_id": config["experiment_id"],
        "config_path": str(args.config.resolve()),
        "config_sha256": args.expected_config_sha256,
        "evaluator_path": str(evaluator.resolve()),
        "evaluator_sha256": evaluator_sha,
        "source_manifest_sha256": branch_manifest_sha,
        "selected_manifest_sha256": selected_manifest_hashes,
        "observed_prediction_counts": observed_counts,
        "selected_counts": selected_counts,
        "asset_inventory_rows": len(asset_rows),
        "expected_asset_inventory_rows": expected_asset_rows,
        "asset_inventory_sha256": sha256_file(inventory_path),
        "selection_sha256": sha256_file(selection_path),
        "task_plan_rows": len(task_plan),
        "task_plan_sha256": sha256_file(task_plan_path),
        "expected_merged_rows": expected_merged_rows,
        "runtime_signature": frozen_runtime,
        "elapsed_seconds": time.time() - started,
    }
    write_json_exclusive(args.output_dir / "INVENTORY_COMPLETION.json", summary)
    return summary


def main() -> int:
    args = parse_args()
    print(json.dumps(run(args), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
