#!/usr/bin/env python3
"""Freeze the hash-bound execution plan for EXP-RES-METHOD-01 Stage B.

The plan deliberately lives outside the earlier Pair run.  It references the
Pair run's immutable manifest/prepared inputs read-only, while every new
selection, seed map, prediction and report is rooted under the new run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from resolution_seed import (
    BASE_SEEDS,
    EXPERIMENT_ID,
    SEED_DERIVATION,
    derive_sample_seed,
)

SCHEMA_VERSION = "stereogenbench-resolution-method-execution-v1"
METHODS = ("GenStereo", "ZeroStereo")
VARIANTS = ("official_native", "common_input_512")
FULL_SHARDS = 4
SCORE_SIZE_WH = (832, 480)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> str:
    actual = file_sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"{label} SHA-256 mismatch: {actual} != {expected}")
    return actual


def require_within(path: Path, root: Path, label: str) -> Path:
    result = path.resolve()
    root = root.resolve()
    try:
        result.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} escapes allowed root: {result}") from error
    return result


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=fieldnames, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _write_manifest_subset(
    path: Path, fieldnames: list[str], rows: list[dict[str, str]]
) -> None:
    _write_csv(path, fieldnames, rows)


def _load_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        fields = set(reader.fieldnames or [])
        if not {"sample_id", "scene_label"} <= fields:
            raise ValueError("manifest is missing sample_id/scene_label")
        rows = list(reader)
    sample_ids = [row["sample_id"].strip() for row in rows]
    if not sample_ids or any(not value for value in sample_ids):
        raise ValueError("manifest has an empty sample ID")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("manifest has duplicate sample IDs")
    return fieldnames, rows


def _validate_prepared_root(prepared_root: Path, sample_ids: list[str]) -> str:
    index = prepared_root / "preparation_index.csv"
    if not index.is_file():
        raise FileNotFoundError(index)
    with index.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    prepared_ids = [str(row.get("sample_id", "")).strip() for row in rows]
    if prepared_ids != sample_ids:
        raise ValueError(
            "prepared index must match the manifest exactly and in order"
        )
    return file_sha256(index)


def _validate_resolution_contract(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("resolution contract has the wrong experiment_id")
    if payload.get("base_seeds") != list(BASE_SEEDS):
        raise ValueError("resolution contract base seeds mismatch")
    if (
        payload.get("panel_rows") != 833
        or payload.get("panel_scenes") != 281
        or payload.get("minimum_coverage") != 1.0
        or payload.get("minimum_scene_coverage") != 1.0
        or payload.get("minimum_common_scenes") != 281
    ):
        raise ValueError("resolution contract positive-claim panel gate mismatch")
    seed_policy = payload.get("sample_seed_policy")
    if (
        not isinstance(seed_policy, dict)
        or seed_policy.get("expression")
        != "SHA256(UTF8(experiment_id|base_seed|sample_id))"
        or seed_policy.get("bit_selection") != "first 31 bits, big-endian"
        or seed_policy.get("reset_frequency")
        != "immediately before every sample inference"
    ):
        raise ValueError("resolution contract sample seed policy mismatch")
    variants = payload.get("variants")
    if not isinstance(variants, dict) or set(variants) != set(VARIANTS):
        raise ValueError(
            f"resolution contract variants must be exactly {VARIANTS}"
        )
    cells = payload.get("expected_cells")
    observed = {
        (str(cell.get("method")), str(cell.get("variant")))
        for cell in cells
        if isinstance(cell, dict)
    } if isinstance(cells, list) else set()
    expected = {(method, variant) for method in METHODS for variant in VARIANTS}
    if observed != expected:
        raise ValueError("resolution contract does not declare the four cells")
    common = variants["common_input_512"]
    for method in METHODS:
        size = common["input"][method]
        if (int(size["width"]), int(size["height"])) != (512, 512):
            raise ValueError(f"{method} common input is not 512x512")
    for variant in VARIANTS:
        grid = variants[variant]["scoring_grid"]
        if (int(grid["width"]), int(grid["height"])) != SCORE_SIZE_WH:
            raise ValueError(f"{variant} scorer is not 832x480")


def _task_records(
    *,
    phase: str,
    run_root: Path,
    sample_ids: list[str],
    selections: list[list[str]],
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    task_id = 0
    for method in METHODS:
        for variant in VARIANTS:
            for base_seed in BASE_SEEDS:
                for shard_index, shard_ids in enumerate(selections):
                    selection = (
                        run_root
                        / "01_execution"
                        / phase
                        / "selections"
                        / f"shard_{shard_index}.txt"
                    )
                    seed_map = (
                        run_root
                        / "01_execution"
                        / phase
                        / "seed_maps"
                        / f"base_seed_{base_seed}"
                        / f"shard_{shard_index}.csv"
                    )
                    tasks.append(
                        {
                            "task_id": task_id,
                            "method": method,
                            "variant": variant,
                            "base_seed": base_seed,
                            "shard_index": shard_index,
                            "selection_file": str(selection),
                            "selection_sha256": file_sha256(selection),
                            "seed_map": str(seed_map),
                            "seed_map_sha256": file_sha256(seed_map),
                            "sample_count": len(shard_ids),
                        }
                    )
                    task_id += 1
    expected = len(METHODS) * len(VARIANTS) * len(BASE_SEEDS) * len(selections)
    if len(tasks) != expected or [row["task_id"] for row in tasks] != list(
        range(expected)
    ):
        raise AssertionError("invalid task enumeration")
    return tasks


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    allowed_root = args.allowed_write_root.resolve()
    run_root = require_within(args.run_root, allowed_root, "run root")
    if run_root.exists():
        raise FileExistsError(f"run root already exists: {run_root}")
    manifest = require_within(args.manifest, allowed_root, "manifest")
    prepared_root = require_within(
        args.prepared_root, allowed_root, "prepared root"
    )
    geometry = require_within(
        args.geometry_contract, allowed_root, "geometry contract"
    )
    path_map = require_within(
        args.dataset_path_map, allowed_root, "dataset path map"
    )
    contract = require_within(
        args.resolution_contract, allowed_root, "resolution contract"
    )
    gen_runner = require_within(
        args.genstereo_runner, allowed_root, "GenStereo resolution runner"
    )
    zero_runner = require_within(
        args.zerostereo_runner, allowed_root, "ZeroStereo resolution runner"
    )
    zero_launcher = require_within(
        args.zerostereo_launcher,
        allowed_root,
        "ZeroStereo resolution launcher",
    )
    manifest_hash = require_hash(
        manifest, args.expected_manifest_sha256, "manifest"
    )
    geometry_hash = require_hash(
        geometry, args.expected_geometry_sha256, "geometry contract"
    )
    path_map_hash = require_hash(
        path_map, args.expected_dataset_path_map_sha256, "dataset path map"
    )
    contract_hash = require_hash(
        contract, args.expected_resolution_contract_sha256, "resolution contract"
    )
    gen_runner_hash = require_hash(
        gen_runner,
        args.expected_genstereo_runner_sha256,
        "GenStereo resolution runner",
    )
    zero_runner_hash = require_hash(
        zero_runner,
        args.expected_zerostereo_runner_sha256,
        "ZeroStereo resolution runner",
    )
    zero_launcher_hash = require_hash(
        zero_launcher,
        args.expected_zerostereo_launcher_sha256,
        "ZeroStereo resolution launcher",
    )
    _validate_resolution_contract(contract)
    manifest_fields, manifest_rows = _load_manifest(manifest)
    sample_ids = [row["sample_id"].strip() for row in manifest_rows]
    if len(sample_ids) != 833:
        raise ValueError(f"full Stage B requires 833 rows, got {len(sample_ids)}")
    scene_labels = {
        row["scene_label"].strip() for row in manifest_rows
    }
    if "" in scene_labels or len(scene_labels) != 281:
        raise ValueError(
            "full Stage B requires exactly 281 nonempty scenes"
        )
    preparation_index_hash = _validate_prepared_root(
        prepared_root, sample_ids
    )

    run_root.mkdir(parents=True)
    try:
        full_selections = [
            sample_ids[index::FULL_SHARDS] for index in range(FULL_SHARDS)
        ]
        smoke_selections = [[sample_ids[0]]]
        for phase, selections in (
            ("smoke", smoke_selections),
            ("full", full_selections),
        ):
            for shard_index, shard_ids in enumerate(selections):
                selection = (
                    run_root
                    / "01_execution"
                    / phase
                    / "selections"
                    / f"shard_{shard_index}.txt"
                )
                _atomic_write_text(selection, "\n".join(shard_ids) + "\n")
                for base_seed in BASE_SEEDS:
                    seed_map = (
                        run_root
                        / "01_execution"
                        / phase
                        / "seed_maps"
                        / f"base_seed_{base_seed}"
                        / f"shard_{shard_index}.csv"
                    )
                    _write_csv(
                        seed_map,
                        ["sample_id", "seed"],
                        [
                            {
                                "sample_id": sample_id,
                                "seed": derive_sample_seed(
                                    EXPERIMENT_ID, base_seed, sample_id
                                ),
                            }
                            for sample_id in shard_ids
                        ],
                    )

        full_tasks = _task_records(
            phase="full",
            run_root=run_root,
            sample_ids=sample_ids,
            selections=full_selections,
        )
        smoke_tasks = _task_records(
            phase="smoke",
            run_root=run_root,
            sample_ids=sample_ids,
            selections=smoke_selections,
        )
        smoke_manifest = (
            run_root / "01_execution" / "smoke" / "smoke_manifest.csv"
        )
        _write_manifest_subset(
            smoke_manifest, manifest_fields, [manifest_rows[0]]
        )
        plan = {
            "schema_version": SCHEMA_VERSION,
            "status": "READY",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_id": EXPERIMENT_ID,
            "design": {
                "methods": list(METHODS),
                "variants": list(VARIANTS),
                "base_seeds": list(BASE_SEEDS),
                "per_sample_seed": SEED_DERIVATION,
                "full_rows": 833,
                "full_shards": FULL_SHARDS,
                "smoke_rows": 1,
                "max_gpu_concurrency": 2,
                "score_width": SCORE_SIZE_WH[0],
                "score_height": SCORE_SIZE_WH[1],
            },
            "inputs": {
                "manifest": str(manifest),
                "manifest_sha256": manifest_hash,
                "prepared_root": str(prepared_root),
                "preparation_index_sha256": preparation_index_hash,
                "geometry_contract": str(geometry),
                "geometry_contract_sha256": geometry_hash,
                "dataset_path_map": str(path_map),
                "dataset_path_map_sha256": path_map_hash,
                "resolution_contract": str(contract),
                "resolution_contract_sha256": contract_hash,
                "runners": {
                    "GenStereo": {
                        "path": str(gen_runner),
                        "sha256": gen_runner_hash,
                    },
                    "ZeroStereo": {
                        "path": str(zero_runner),
                        "sha256": zero_runner_hash,
                        "launcher_path": str(zero_launcher),
                        "launcher_sha256": zero_launcher_hash,
                    },
                },
            },
            "phases": {
                "smoke": {
                    "task_count": len(smoke_tasks),
                    "slurm_array": f"0-{len(smoke_tasks) - 1}%2",
                    "scoring_manifest": str(smoke_manifest),
                    "scoring_manifest_sha256": file_sha256(smoke_manifest),
                    "tasks": smoke_tasks,
                },
                "full": {
                    "task_count": len(full_tasks),
                    "slurm_array": f"0-{len(full_tasks) - 1}%2",
                    "scoring_manifest": str(manifest),
                    "scoring_manifest_sha256": manifest_hash,
                    "tasks": full_tasks,
                },
            },
        }
        plan_path = run_root / "01_execution" / "execution_plan.json"
        _atomic_write_text(
            plan_path, json.dumps(plan, indent=2, sort_keys=True) + "\n"
        )
    except BaseException:
        # A partially prepared root is intentionally retained for audit and
        # must never be silently reused.
        raise
    return {
        "plan": str(plan_path),
        "plan_sha256": file_sha256(plan_path),
        "smoke_array": plan["phases"]["smoke"]["slurm_array"],
        "full_array": plan["phases"]["full"]["slurm_array"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--geometry-contract", type=Path, required=True)
    parser.add_argument("--expected-geometry-sha256", required=True)
    parser.add_argument("--dataset-path-map", type=Path, required=True)
    parser.add_argument("--expected-dataset-path-map-sha256", required=True)
    parser.add_argument("--resolution-contract", type=Path, required=True)
    parser.add_argument("--expected-resolution-contract-sha256", required=True)
    parser.add_argument("--genstereo-runner", type=Path, required=True)
    parser.add_argument("--expected-genstereo-runner-sha256", required=True)
    parser.add_argument("--zerostereo-runner", type=Path, required=True)
    parser.add_argument("--expected-zerostereo-runner-sha256", required=True)
    parser.add_argument("--zerostereo-launcher", type=Path, required=True)
    parser.add_argument("--expected-zerostereo-launcher-sha256", required=True)
    return parser


def main() -> None:
    print(json.dumps(prepare(build_parser().parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
