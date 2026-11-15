#!/usr/bin/env python3
"""Shared validation and I/O for the all-method resolution experiment."""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = "stereogenbench-resolution-all11-direct-v1"
EXPECTED_METHODS = (
    "GenStereo",
    "StereoDiffusion",
    "ZeroStereo",
    "StereoFromMono",
    "StereoSpace",
    "Mono2Stereo",
    "SVG",
    "StereoCrafter",
    "ImmersePro",
    "StereoCrafter-Zero",
    "StereoPilot",
)
EXPECTED_BRANCHES = ("uniform", "ipd_gaussian")
EXPECTED_GRIDS = (
    ("416x240", 416, 240),
    ("624x360", 624, 360),
    ("832x480", 832, 480),
)
TASK_FIELDS = (
    "task_id",
    "branch",
    "method",
    "variant",
    "media_type",
    "tier",
    "grid_id",
    "width",
    "height",
    "shard_index",
    "num_shards",
    "selected_manifest",
    "selected_count",
    "prediction_root",
)
EVALUATOR_REQUIRED_FIELDS = (
    "status",
    "model_name",
    "variant",
    "metric_validity",
    "sample_view_id",
    "sample_id",
    "map_name",
    "scene_name",
    "prediction",
    "target_rgb",
    "gt_disparity_npz",
    "frames_expected",
    "frames_evaluated",
    "frame_stride",
    "max_frames",
    "metric_height",
    "metric_width",
    "pred_frames",
    "left_frames",
    "target_frames",
    "psnr",
    "ssim",
)


class ContractError(RuntimeError):
    """Raised when an immutable experiment contract is violated."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ContractError(f"{label} is missing or not a regular file: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ContractError(
            f"{label} SHA-256 mismatch: expected={expected}, observed={observed}, path={path}"
        )
    return observed


def _require_keys(mapping: Mapping[str, Any], keys: Iterable[str], label: str) -> None:
    missing = sorted(set(keys) - set(mapping))
    if missing:
        raise ContractError(f"{label} is missing required keys: {missing}")


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{label} must be a positive integer")
    return value


def is_contract_absolute(value: str) -> bool:
    """Recognize server POSIX paths even while templates are checked on Windows."""

    return (
        PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or Path(value).is_absolute()
    )


def validate_config(config: Mapping[str, Any]) -> None:
    _require_keys(
        config,
        (
            "schema_version",
            "experiment_id",
            "metrics",
            "metric_parameters",
            "transform",
            "grids",
            "shards_per_cell",
            "expected_task_count",
            "expected_merged_rows",
            "analysis_contract",
            "server",
            "branches",
            "methods",
        ),
        "config",
    )
    if config["schema_version"] != SCHEMA_VERSION:
        raise ContractError(f"unsupported config schema: {config['schema_version']!r}")
    if config["experiment_id"] != "EXP-RES-ALL11-01":
        raise ContractError("unexpected experiment_id")
    if config["metrics"] != ["psnr", "ssim"]:
        raise ContractError("this tranche must contain exactly PSNR and SSIM")
    if config["metric_parameters"] != {
        "source_view": "left",
        "frame_stride": 1,
        "ssim_border": 3,
        "psnr_data_range": 255,
        "ssim_data_range": 255,
    }:
        raise ContractError("metric parameters differ from the frozen contract")

    transform = config["transform"]
    if not isinstance(transform, Mapping):
        raise ContractError("transform must be an object")
    if transform.get("adapter") != "direct_stretch":
        raise ContractError("only direct_stretch is permitted in this tranche")
    if transform.get("interpolation") != "opencv_inter_cubic":
        raise ContractError("only OpenCV INTER_CUBIC is permitted in this tranche")

    grids = config["grids"]
    if not isinstance(grids, list):
        raise ContractError("grids must be a list")
    observed_grids = tuple(
        (row.get("grid_id"), row.get("width"), row.get("height"))
        for row in grids
        if isinstance(row, Mapping)
    )
    if observed_grids != EXPECTED_GRIDS:
        raise ContractError(f"unexpected grid contract: {observed_grids!r}")

    branches = config["branches"]
    if not isinstance(branches, list) or len(branches) != 2:
        raise ContractError("branches must contain exactly two entries")
    if tuple(row.get("branch") for row in branches) != EXPECTED_BRANCHES:
        raise ContractError("branch order or names differ from the frozen contract")
    branch_map: dict[str, Mapping[str, Any]] = {}
    for row in branches:
        if not isinstance(row, Mapping):
            raise ContractError("every branch entry must be an object")
        _require_keys(
            row,
            (
                "branch",
                "manifest",
                "manifest_sha256",
                "expected_manifest_rows",
                "selection_policy",
                "expected_selected_rows",
            ),
            f"branch {row.get('branch')}",
        )
        if not is_contract_absolute(str(row["manifest"])):
            raise ContractError(f"manifest must be absolute: {row['manifest']}")
        _positive_int(row["expected_manifest_rows"], "expected_manifest_rows")
        _positive_int(row["expected_selected_rows"], "expected_selected_rows")
        if len(str(row["manifest_sha256"])) != 64:
            raise ContractError("manifest_sha256 must contain 64 hex characters")
        branch_map[str(row["branch"])] = row
    if branch_map["uniform"]["selection_policy"] != "all_methods_exact_manifest":
        raise ContractError("uniform selection policy changed")
    if branch_map["uniform"]["expected_manifest_rows"] != 286:
        raise ContractError("uniform manifest cardinality changed")
    if branch_map["uniform"]["expected_selected_rows"] != 286:
        raise ContractError("uniform selected cardinality changed")
    if (
        branch_map["ipd_gaussian"]["selection_policy"]
        != "all_method_complete_case_intersection"
    ):
        raise ContractError("IPD selection policy changed")
    if branch_map["ipd_gaussian"]["expected_manifest_rows"] != 268:
        raise ContractError("IPD manifest cardinality changed")
    if branch_map["ipd_gaussian"]["expected_selected_rows"] != 204:
        raise ContractError("IPD complete-case cardinality changed")

    methods = config["methods"]
    if not isinstance(methods, list) or len(methods) != len(EXPECTED_METHODS):
        raise ContractError("methods must contain exactly the 11 Table-5 methods")
    names = tuple(row.get("method") for row in methods if isinstance(row, Mapping))
    if names != EXPECTED_METHODS:
        raise ContractError(f"unexpected method order or names: {names!r}")
    seen_variants: set[tuple[str, str]] = set()
    for row in methods:
        if not isinstance(row, Mapping):
            raise ContractError("every method entry must be an object")
        _require_keys(
            row,
            (
                "method",
                "variant",
                "media_type",
                "tier",
                "working_size",
                "prediction_roots",
                "expected_prediction_counts",
            ),
            f"method {row.get('method')}",
        )
        key = (str(row["method"]), str(row["variant"]))
        if key in seen_variants:
            raise ContractError(f"duplicate method/variant: {key}")
        seen_variants.add(key)
        if row["media_type"] not in {"image", "video"}:
            raise ContractError(f"invalid media_type for {row['method']}")
        if row["tier"] not in {"G0", "G1", "G2"}:
            raise ContractError(f"invalid tier for {row['method']}")
        roots = row["prediction_roots"]
        counts = row["expected_prediction_counts"]
        if not isinstance(roots, Mapping) or set(roots) != set(EXPECTED_BRANCHES):
            raise ContractError(f"prediction root map is incomplete for {row['method']}")
        if not isinstance(counts, Mapping) or set(counts) != set(EXPECTED_BRANCHES):
            raise ContractError(
                f"prediction count map is incomplete for {row['method']}"
            )
        for branch in EXPECTED_BRANCHES:
            if not is_contract_absolute(str(roots[branch])):
                raise ContractError(
                    f"prediction root must be absolute: {row['method']}/{branch}"
                )
            _positive_int(
                counts[branch],
                f"expected_prediction_counts[{row['method']}][{branch}]",
            )

    shards = _positive_int(config["shards_per_cell"], "shards_per_cell")
    task_count = len(methods) * len(branches) * len(grids) * shards
    if config["expected_task_count"] != task_count:
        raise ContractError(
            f"expected_task_count mismatch: config={config['expected_task_count']}, "
            f"derived={task_count}"
        )
    merged_rows = sum(
        int(branch["expected_selected_rows"]) * len(methods) * len(grids)
        for branch in branches
    )
    if config["expected_merged_rows"] != merged_rows:
        raise ContractError(
            f"expected_merged_rows mismatch: config={config['expected_merged_rows']}, "
            f"derived={merged_rows}"
        )

    analysis = config["analysis_contract"]
    if not isinstance(analysis, Mapping):
        raise ContractError("analysis_contract must be an object")
    expected_analysis = {
        "aggregation": "unweighted_mean_of_clip_level_metrics",
        "mode": "descriptive_sensitivity_only",
        "ranking_policy": (
            "within_tier_and_media_type_only_minimum_two_methods"
        ),
        "rank_cohorts": [
            {
                "pool": "G0:image",
                "tier": "G0",
                "media_type": "image",
                "method_count": 4,
            },
            {
                "pool": "G0:video",
                "tier": "G0",
                "media_type": "video",
                "method_count": 2,
            },
            {
                "pool": "G2:video",
                "tier": "G2",
                "media_type": "video",
                "method_count": 3,
            },
        ],
        "prohibited_claims": [
            "cross_tier_ranking",
            "cross_media_ranking",
            "equivalence_without_preregistered_margin",
            "robustness_from_point_estimates_alone",
        ],
    }
    if analysis != expected_analysis:
        raise ContractError("analysis contract differs from the frozen policy")

    server = config["server"]
    if not isinstance(server, Mapping):
        raise ContractError("server must be an object")
    _require_keys(server, ("python", "evaluator", "allowed_run_root"), "server")
    evaluator = server["evaluator"]
    if not isinstance(evaluator, Mapping):
        raise ContractError("server.evaluator must be an object")
    _require_keys(evaluator, ("path", "sha256"), "server.evaluator")
    for label in ("python", "allowed_run_root"):
        if not is_contract_absolute(str(server[label])):
            raise ContractError(f"server.{label} must be absolute")
    if not is_contract_absolute(str(evaluator["path"])):
        raise ContractError("server.evaluator.path must be absolute")
    if len(str(evaluator["sha256"])) != 64:
        raise ContractError("server.evaluator.sha256 must contain 64 hex characters")


def load_config(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    if expected_sha256 is not None:
        require_sha256(path, expected_sha256, "frozen config")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read frozen config {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ContractError("frozen config must be a JSON object")
    validate_config(config)
    return config


def assert_new_directory(path: Path, allowed_root: Path) -> None:
    allowed = allowed_root.resolve()
    candidate = path.resolve()
    if candidate == allowed or allowed not in candidate.parents:
        raise ContractError(f"output is outside the allowed root: {candidate}")
    if path.exists() or path.is_symlink():
        raise ContractError(f"refusing to overwrite existing output: {path}")


def write_json_exclusive(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv_exclusive(
    path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ContractError(f"CSV has no header: {path}")
            fields = list(reader.fieldnames)
            rows = [dict(row) for row in reader]
    except OSError as exc:
        raise ContractError(f"cannot read CSV {path}: {exc}") from exc
    return fields, rows


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ContractError(f"{label} must be a JSON object: {path}")
    return payload


def load_task_plan(path: Path) -> list[dict[str, str]]:
    fields, rows = read_csv_rows(path)
    if tuple(fields) != TASK_FIELDS:
        raise ContractError(
            f"task-plan schema mismatch: expected={TASK_FIELDS}, observed={tuple(fields)}"
        )
    for expected_id, row in enumerate(rows):
        try:
            task_id = int(row["task_id"])
        except ValueError as exc:
            raise ContractError(f"invalid task_id at task-plan row {expected_id}") from exc
        if task_id != expected_id:
            raise ContractError(
                f"task IDs must be contiguous: expected={expected_id}, observed={task_id}"
            )
        for key in ("width", "height", "num_shards", "selected_count"):
            try:
                value = int(row[key])
            except ValueError as exc:
                raise ContractError(f"invalid integer {key} in task {task_id}") from exc
            if value <= 0:
                raise ContractError(f"{key} must be positive in task {task_id}")
        try:
            shard_index = int(row["shard_index"])
            num_shards = int(row["num_shards"])
        except ValueError as exc:
            raise ContractError(f"invalid shard fields in task {task_id}") from exc
        if not 0 <= shard_index < num_shards:
            raise ContractError(f"invalid shard index in task {task_id}")
    return rows


def branch_by_name(
    config: Mapping[str, Any], branch_name: str
) -> Mapping[str, Any]:
    matches = [
        branch for branch in config["branches"] if branch["branch"] == branch_name
    ]
    if len(matches) != 1:
        raise ContractError(f"unknown or duplicate branch: {branch_name}")
    return matches[0]


def method_by_name(
    config: Mapping[str, Any], method_name: str
) -> Mapping[str, Any]:
    matches = [
        method for method in config["methods"] if method["method"] == method_name
    ]
    if len(matches) != 1:
        raise ContractError(f"unknown or duplicate method: {method_name}")
    return matches[0]


def validate_task_plan_against_config(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    prepare_dir: Path,
) -> None:
    """Require the plan to equal the deterministic Cartesian-product contract."""

    if len(rows) != int(config["expected_task_count"]):
        raise ContractError(
            f"task-plan row count mismatch: expected={config['expected_task_count']}, "
            f"observed={len(rows)}"
        )
    expected_id = 0
    shards = int(config["shards_per_cell"])
    for branch in config["branches"]:
        branch_name = str(branch["branch"])
        selected_manifest = str(
            (
                prepare_dir / "selected_manifests" / f"{branch_name}.csv"
            ).resolve()
        )
        for grid in config["grids"]:
            for method in config["methods"]:
                for shard_index in range(shards):
                    row = rows[expected_id]
                    expected = {
                        "task_id": str(expected_id),
                        "branch": branch_name,
                        "method": str(method["method"]),
                        "variant": str(method["variant"]),
                        "media_type": str(method["media_type"]),
                        "tier": str(method["tier"]),
                        "grid_id": str(grid["grid_id"]),
                        "width": str(grid["width"]),
                        "height": str(grid["height"]),
                        "shard_index": str(shard_index),
                        "num_shards": str(shards),
                        "selected_manifest": selected_manifest,
                        "selected_count": str(branch["expected_selected_rows"]),
                        "prediction_root": str(
                            method["prediction_roots"][branch_name]
                        ),
                    }
                    observed = {field: str(row[field]) for field in TASK_FIELDS}
                    if observed != expected:
                        differences = {
                            field: {
                                "expected": expected[field],
                                "observed": observed[field],
                            }
                            for field in TASK_FIELDS
                            if observed[field] != expected[field]
                        }
                        raise ContractError(
                            f"task {expected_id} differs from frozen config: "
                            f"{differences}"
                        )
                    expected_id += 1


def read_selected_manifest(
    path: Path, expected_count: int
) -> tuple[list[str], dict[str, dict[str, str]]]:
    fields, rows = read_csv_rows(path)
    required = {
        "sample_view_id",
        "sample_id",
        "map_name",
        "scene_name",
        "source_rgb",
        "target_rgb",
        "target_view",
        "frames",
        "gt_disparity_npz",
    }
    missing = sorted(required - set(fields))
    if missing:
        raise ContractError(f"selected manifest is missing fields {missing}: {path}")
    if len(rows) != expected_count:
        raise ContractError(
            f"selected manifest count mismatch: expected={expected_count}, "
            f"observed={len(rows)}, path={path}"
        )
    ids = [row["sample_view_id"].strip() for row in rows]
    if any(not sample_id for sample_id in ids):
        raise ContractError(f"selected manifest has an empty sample_view_id: {path}")
    if ids != sorted(ids):
        raise ContractError(f"selected manifest is not sorted by sample_view_id: {path}")
    if len(set(ids)) != len(ids):
        raise ContractError(f"selected manifest has duplicate sample_view_id: {path}")
    return ids, {row["sample_view_id"].strip(): row for row in rows}


def shard_ids(
    selected_ids: Sequence[str], shard_index: int, num_shards: int
) -> list[str]:
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ContractError(
            f"invalid shard contract: shard_index={shard_index}, "
            f"num_shards={num_shards}"
        )
    return [
        sample_id
        for index, sample_id in enumerate(selected_ids)
        if index % num_shards == shard_index
    ]


def metric_validity_for_tier(tier: str) -> str:
    if tier in {"G0", "G1"}:
        return "target_view_aligned"
    if tier == "G2":
        return "unaligned_diagnostic"
    raise ContractError(f"unknown metric-validity tier: {tier}")


def validate_inventory_completion(
    config: Mapping[str, Any],
    expected_config_sha256: str,
    prepare_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Authenticate inventory outputs before any scoring or merge step."""

    completion_path = prepare_dir / "INVENTORY_COMPLETION.json"
    completion = load_json_object(completion_path, "inventory completion")
    required = {
        "schema_version",
        "status",
        "experiment_id",
        "config_sha256",
        "evaluator_sha256",
        "selected_manifest_sha256",
        "selected_counts",
        "asset_inventory_rows",
        "asset_inventory_sha256",
        "selection_sha256",
        "task_plan_rows",
        "task_plan_sha256",
        "expected_merged_rows",
        "runtime_signature",
    }
    missing = sorted(required - set(completion))
    if missing:
        raise ContractError(f"inventory completion is missing keys: {missing}")
    if completion["schema_version"] != "stereogenbench-resolution-all11-inventory-v1":
        raise ContractError("unexpected inventory-completion schema")
    if completion["status"] != "complete":
        raise ContractError("inventory status is not complete")
    if completion["experiment_id"] != config["experiment_id"]:
        raise ContractError("inventory experiment_id differs from config")
    if completion["config_sha256"] != expected_config_sha256:
        raise ContractError("inventory config SHA-256 differs from invocation")
    if completion["evaluator_sha256"] != config["server"]["evaluator"]["sha256"]:
        raise ContractError("inventory evaluator SHA-256 differs from config")
    if int(completion["task_plan_rows"]) != int(config["expected_task_count"]):
        raise ContractError("inventory task count differs from config")
    if int(completion["expected_merged_rows"]) != int(
        config["expected_merged_rows"]
    ):
        raise ContractError("inventory merged-row expectation differs from config")
    if completion["runtime_signature"] != runtime_signature():
        raise ContractError(
            "current runtime differs from the inventory runtime signature"
        )

    inventory_path = prepare_dir / "asset_inventory.csv"
    selection_path = prepare_dir / "selection.json"
    task_plan_path = prepare_dir / "task_plan.csv"
    require_sha256(
        inventory_path,
        str(completion["asset_inventory_sha256"]),
        "asset inventory",
    )
    require_sha256(
        selection_path,
        str(completion["selection_sha256"]),
        "selection record",
    )
    require_sha256(
        task_plan_path,
        str(completion["task_plan_sha256"]),
        "task plan",
    )

    selected_hashes = completion["selected_manifest_sha256"]
    selected_counts = completion["selected_counts"]
    if not isinstance(selected_hashes, Mapping) or not isinstance(
        selected_counts, Mapping
    ):
        raise ContractError("inventory selected-manifest metadata is malformed")
    selection = load_json_object(selection_path, "selection record")
    if (
        selection.get("schema_version")
        != "stereogenbench-resolution-all11-selection-v1"
        or selection.get("config_sha256") != expected_config_sha256
        or not isinstance(selection.get("branches"), Mapping)
    ):
        raise ContractError("selection record identity is malformed")
    if set(selection["branches"]) != {
        str(branch["branch"]) for branch in config["branches"]
    }:
        raise ContractError("selection record branch set differs from config")
    for branch in config["branches"]:
        name = str(branch["branch"])
        if int(selected_counts.get(name, -1)) != int(
            branch["expected_selected_rows"]
        ):
            raise ContractError(f"inventory selected count differs for {name}")
        manifest_path = prepare_dir / "selected_manifests" / f"{name}.csv"
        expected_hash = selected_hashes.get(name)
        if not isinstance(expected_hash, str):
            raise ContractError(f"inventory lacks selected-manifest hash for {name}")
        require_sha256(manifest_path, expected_hash, f"{name} selected manifest")
        manifest_ids, _ = read_selected_manifest(
            manifest_path, int(branch["expected_selected_rows"])
        )
        selection_branch = selection["branches"].get(name)
        if not isinstance(selection_branch, Mapping):
            raise ContractError(f"selection branch is malformed for {name}")
        if (
            int(selection_branch.get("selected_count", -1)) != len(manifest_ids)
            or selection_branch.get("selected_ids") != manifest_ids
            or selection_branch.get("selected_ids_sha256")
            != canonical_json_sha256(manifest_ids)
            or selection_branch.get("selected_manifest_sha256") != expected_hash
        ):
            raise ContractError(f"selection record differs for {name}")

    expected_prediction_assets = sum(
        int(method["expected_prediction_counts"][branch["branch"]])
        for branch in config["branches"]
        for method in config["methods"]
    )
    expected_asset_rows = expected_prediction_assets + 3 * sum(
        int(branch["expected_selected_rows"]) for branch in config["branches"]
    )
    if int(completion["asset_inventory_rows"]) != expected_asset_rows:
        raise ContractError(
            f"inventory asset count differs: expected={expected_asset_rows}, "
            f"observed={completion['asset_inventory_rows']}"
        )

    task_rows = load_task_plan(task_plan_path)
    validate_task_plan_against_config(config, task_rows, prepare_dir)
    return completion, task_rows


def finite_float(value: str, label: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ContractError(f"{label} is not a float: {value!r}") from exc
    if not math.isfinite(number):
        raise ContractError(f"{label} is non-finite: {value!r}")
    return number


def task_row_count(selected_count: int, shard_index: int, num_shards: int) -> int:
    return sum(
        1 for index in range(selected_count) if index % num_shards == shard_index
    )


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def environment_snapshot() -> dict[str, str]:
    keys = (
        "HOSTNAME",
        "SLURM_JOB_ID",
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "CUDA_VISIBLE_DEVICES",
    )
    return {key: os.environ.get(key, "") for key in keys}


def runtime_signature() -> dict[str, Any]:
    package_versions: dict[str, str] = {}
    for package in (
        "numpy",
        "opencv-python",
        "opencv-python-headless",
        "scikit-image",
        "torch",
    ):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "not-installed"
        package_versions[package] = version
    module_versions: dict[str, str] = {}
    for module_name in ("cv2", "numpy", "skimage"):
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ContractError(
                f"required scoring module cannot be imported: {module_name}"
            ) from exc
        version = getattr(module, "__version__", None)
        if not isinstance(version, str) or not version:
            raise ContractError(
                f"required scoring module lacks __version__: {module_name}"
            )
        module_versions[module_name] = version
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "package_versions": package_versions,
        "module_versions": module_versions,
    }
