#!/usr/bin/env python3
"""Choose full/fallback from frozen resource rules and prepare main inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


METHOD_TASKS = {"GenStereo": 0, "ZeroStereo": 1}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"SHA256 mismatch for {path}: {actual} != {expected}")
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


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def attempt_number(path: Path) -> tuple[int, ...]:
    attempt_name = path.parents[1].name
    if not attempt_name.startswith("attempt_"):
        raise ValueError(f"Unexpected attempt path: {path}")
    suffix = attempt_name.removeprefix("attempt_")
    parts = suffix.split("_")
    if not parts or any(not part.isdigit() for part in parts):
        raise ValueError(f"Unexpected attempt path: {path}")
    return tuple(int(part) for part in parts)


def load_latest_pass(
    preflight_root: Path, task_id: int, method: str
) -> tuple[
    dict[str, object],
    Path,
    list[Path],
    list[dict[str, str]],
]:
    candidates: list[Path] = []
    invalid: list[dict[str, str]] = []
    paths = sorted(
        (preflight_root / f"task_{task_id}").glob(
            f"attempt_*/status/{method}.preflight_decision.json"
        ),
        key=attempt_number,
    )
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            invalid.append(
                {
                    "path": str(path.resolve()),
                    "sha256": file_sha256(path) if path.is_file() else "",
                    "error_type": type(exc).__name__,
                }
            )
            continue
        if payload.get("status") == "PASS":
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No PASS preflight decision for {method}")
    chosen = candidates[-1]
    return (
        json.loads(chosen.read_text(encoding="utf-8")),
        chosen,
        candidates,
        invalid,
    )


def manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    sample_ids = [row["sample_id"].strip() for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return rows


def projected_shard_seconds(
    decision: dict[str, object],
    *,
    row_count: int,
    shards_per_method: int,
    safety_factor: float,
) -> float:
    resources = decision["resources"]
    all_samples = resources["all_samples"]
    per_sample = float(all_samples["mean_seconds"])
    fixed_overhead = resources.get("fixed_overhead_seconds")
    if fixed_overhead is None:
        model_load = resources.get("model_load_seconds")
        fixed_overhead_seconds = (
            float(model_load) if model_load is not None else 0.0
        )
        batch_wall = resources.get("observed_batch_wall_seconds")
        if batch_wall is not None:
            fixed_overhead_seconds = max(
                fixed_overhead_seconds,
                float(batch_wall)
                - per_sample * float(decision["expected_count"]),
            )
    else:
        fixed_overhead_seconds = float(fixed_overhead)
    samples_in_largest_shard = math.ceil(row_count / shards_per_method)
    return safety_factor * (
        fixed_overhead_seconds + per_sample * samples_in_largest_shard
    )


def projected_method_working_bytes(
    decision: dict[str, object],
    *,
    row_count: int,
    shards_per_method: int,
) -> float:
    expected_count = int(decision["expected_count"])
    if expected_count <= 0:
        raise ValueError("Preflight expected_count must be positive")
    resources = decision["resources"]
    per_sample_task_bytes = (
        float(resources["task_root_bytes"]) / expected_count
    )
    per_shard_cache_bytes = float(resources["cache_root_bytes"])
    return (
        per_sample_task_bytes * row_count
        + per_shard_cache_bytes * shards_per_method
    )


def run_checked(command: list[str]) -> None:
    subprocess.run(command, check=True)


def mainprep_attempt_tag() -> str:
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    job_id = os.environ.get("SLURM_JOB_ID")
    parts = [job_id, restart] if job_id else [restart]
    if any(part is None or not part.isdigit() for part in parts):
        raise ValueError(f"Unsafe main-preparation attempt identity: {parts}")
    return "_".join(str(part) for part in parts)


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


def validate_existing_decision(
    path: Path,
    *,
    run_root: Path,
    config_hash: str,
    full_hash: str,
    fallback_hash: str,
    geometry_hash: str,
    model_asset_lock_hash: str,
) -> dict[str, object]:
    decision = json.loads(path.read_text(encoding="utf-8"))
    if decision.get("status") != "PASS":
        raise ValueError("Existing main decision is not PASS")
    if decision.get("resource_config_sha256") != config_hash:
        raise ValueError("Existing main decision resource config mismatch")
    manifest = Path(str(decision["manifest"]))
    manifest_hash = str(decision["manifest_sha256"])
    if manifest_hash not in {full_hash, fallback_hash}:
        raise ValueError("Existing main decision selected an unknown manifest")
    require_hash(manifest, manifest_hash)
    path_map = require_within(
        Path(str(decision["dataset_path_map"])),
        run_root,
        "existing dataset path map",
    )
    require_hash(path_map, str(decision["dataset_path_map_sha256"]))
    prepared_root = require_within(
        Path(str(decision["prepared_root"])),
        run_root,
        "existing prepared root",
    )
    require_hash(
        prepared_root / "preparation.summary.json",
        str(decision["preparation_summary_sha256"]),
    )
    if decision.get("geometry_contract_sha256") != geometry_hash:
        raise ValueError("Existing main decision geometry contract mismatch")
    if decision.get("model_asset_lock_sha256") != model_asset_lock_hash:
        raise ValueError("Existing main decision model asset lock mismatch")
    asset_verification = require_within(
        Path(str(decision["model_asset_verification"])),
        run_root,
        "existing model asset verification",
    )
    require_hash(
        asset_verification,
        str(decision["model_asset_verification_sha256"]),
    )
    shards = decision.get("shards")
    if not isinstance(shards, dict) or set(shards) != {
        str(index) for index in range(8)
    }:
        raise ValueError("Existing main decision shard map is incomplete")
    for task_id, shard in shards.items():
        if not isinstance(shard, dict):
            raise ValueError(f"Invalid shard record for task {task_id}")
        selection = require_within(
            Path(str(shard["selection_file"])),
            run_root,
            f"selection for task {task_id}",
        )
        require_hash(selection, str(shard["selection_file_sha256"]))
    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--preflight-root", type=Path, required=True)
    parser.add_argument("--preflight-prepared-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--expected-full-manifest-sha256", required=True)
    parser.add_argument("--full-path-map", type=Path, required=True)
    parser.add_argument("--expected-full-path-map-sha256", required=True)
    parser.add_argument("--fallback-manifest", type=Path, required=True)
    parser.add_argument("--expected-fallback-manifest-sha256", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--geometry-contract", type=Path, required=True)
    parser.add_argument("--expected-geometry-contract-sha256", required=True)
    parser.add_argument(
        "--model-asset-verification", type=Path, required=True
    )
    parser.add_argument(
        "--expected-model-asset-lock-sha256", required=True
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--decision-json", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    allowed_write_root = args.allowed_write_root.resolve()
    args.control_root = require_within(
        args.control_root, allowed_write_root, "control root"
    )
    args.run_root = require_within(
        args.run_root, allowed_write_root, "run root"
    )
    require_within(args.run_root, args.control_root, "run root")
    args.preflight_root = require_within(
        args.preflight_root, args.run_root, "preflight root"
    )
    args.preflight_prepared_root = require_within(
        args.preflight_prepared_root,
        args.run_root,
        "preflight prepared root",
    )
    args.config = require_within(args.config, args.run_root, "resource config")
    args.full_manifest = require_within(
        args.full_manifest, args.control_root, "full manifest"
    )
    args.full_path_map = require_within(
        args.full_path_map, args.run_root, "full dataset path map"
    )
    args.fallback_manifest = require_within(
        args.fallback_manifest, args.control_root, "fallback manifest"
    )
    args.geometry_contract = require_within(
        args.geometry_contract, args.run_root, "geometry contract"
    )
    args.model_asset_verification = require_within(
        args.model_asset_verification,
        args.run_root,
        "model asset verification",
    )
    args.output_root = require_within(
        args.output_root, args.run_root, "main control output root"
    )
    args.decision_json = require_within(
        args.decision_json, args.run_root, "main decision"
    )
    args.dataset_root = args.dataset_root.resolve()
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.dataset_root}")

    config_hash = require_hash(args.config, args.expected_config_sha256)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("status") != "FROZEN":
        raise ValueError("Resource decision config is not FROZEN")
    full_hash = require_hash(
        args.full_manifest, args.expected_full_manifest_sha256
    )
    fallback_hash = require_hash(
        args.fallback_manifest, args.expected_fallback_manifest_sha256
    )
    full_path_map_hash = require_hash(
        args.full_path_map, args.expected_full_path_map_sha256
    )
    geometry_hash = require_hash(
        args.geometry_contract, args.expected_geometry_contract_sha256
    )
    model_asset_verification = json.loads(
        args.model_asset_verification.read_text(encoding="utf-8")
    )
    if model_asset_verification.get("status") != "PASS":
        raise ValueError("Model asset verification is not PASS")
    if (
        model_asset_verification.get("asset_lock_sha256")
        != args.expected_model_asset_lock_sha256
    ):
        raise ValueError("Model asset verification lock hash mismatch")
    model_asset_verification_hash = file_sha256(
        args.model_asset_verification
    )
    if args.decision_json.exists():
        validate_existing_decision(
            args.decision_json,
            run_root=args.run_root,
            config_hash=config_hash,
            full_hash=full_hash,
            fallback_hash=fallback_hash,
            geometry_hash=geometry_hash,
            model_asset_lock_hash=args.expected_model_asset_lock_sha256,
        )
        print(file_sha256(args.decision_json))
        return 0

    preflight: dict[str, dict[str, object]] = {}
    preflight_paths: dict[str, Path] = {}
    all_pass_paths: dict[str, list[Path]] = {}
    invalid_preflight_candidates: dict[
        str, list[dict[str, str]]
    ] = {}
    for method, task_id in METHOD_TASKS.items():
        decision, path, candidates, invalid = load_latest_pass(
            args.preflight_root, task_id, method
        )
        preflight[method] = decision
        preflight_paths[method] = path
        all_pass_paths[method] = candidates
        invalid_preflight_candidates[method] = invalid

    probe_counts = {
        int(decision["expected_count"]) for decision in preflight.values()
    }
    if len(probe_counts) != 1:
        raise ValueError(
            f"Probe sample counts disagree across methods: {probe_counts}"
        )
    probe_sample_count = probe_counts.pop()
    if probe_sample_count <= 0:
        raise ValueError("Probe sample count must be positive")
    configured_probe_sample_count = int(config["probe_sample_count"])
    if probe_sample_count != configured_probe_sample_count:
        raise ValueError(
            "Probe sample count does not match the frozen resource config: "
            f"{probe_sample_count} != {configured_probe_sample_count}"
        )
    for method, decision in preflight.items():
        if (
            decision.get("schema_version")
            != "stereogenbench-preflight-decision-v1"
        ):
            raise ValueError(f"Unexpected probe schema for {method}")
        if decision.get("method") != method:
            raise ValueError(f"Probe method mismatch for {method}")

    shards_per_method = int(config["shards_per_method"])
    safety_factor = float(config["walltime_safety_factor"])
    full_rows = manifest_rows(args.full_manifest)
    fallback_rows = manifest_rows(args.fallback_manifest)
    full_projection = {
        method: projected_shard_seconds(
            decision,
            row_count=len(full_rows),
            shards_per_method=shards_per_method,
            safety_factor=safety_factor,
        )
        for method, decision in preflight.items()
    }
    fallback_projection = {
        method: projected_shard_seconds(
            decision,
            row_count=len(fallback_rows),
            shards_per_method=shards_per_method,
            safety_factor=safety_factor,
        )
        for method, decision in preflight.items()
    }
    full_projected_total_seconds = sum(full_projection.values())
    fallback_projected_total_seconds = sum(fallback_projection.values())

    preflight_preparation_summary_path = (
        args.preflight_prepared_root / "preparation.summary.json"
    )
    preflight_preparation_summary = json.loads(
        preflight_preparation_summary_path.read_text(encoding="utf-8")
    )
    for key, expected in {
        "status": "complete",
        "selected_count": probe_sample_count,
        "prepared_count": probe_sample_count,
        "failure_count": 0,
    }.items():
        if preflight_preparation_summary.get(key) != expected:
            raise ValueError(
                f"Preflight preparation mismatch for {key}: "
                f"{preflight_preparation_summary.get(key)!r} != {expected!r}"
            )
    preflight_prepared_bytes = directory_bytes(args.preflight_prepared_root)
    prepared_bytes_per_sample = (
        preflight_prepared_bytes / float(probe_sample_count)
    )
    full_method_working_bytes = sum(
        projected_method_working_bytes(
            decision,
            row_count=len(full_rows),
            shards_per_method=shards_per_method,
        )
        for decision in preflight.values()
    )
    fallback_method_working_bytes = sum(
        projected_method_working_bytes(
            decision,
            row_count=len(fallback_rows),
            shards_per_method=shards_per_method,
        )
        for decision in preflight.values()
    )
    preflight_free_bytes = min(
        int(decision["resources"]["filesystem_free_bytes_after"])
        for decision in preflight.values()
    )
    current_free_bytes = shutil.disk_usage(args.run_root).free
    free_bytes = min(preflight_free_bytes, current_free_bytes)
    full_disk_bytes = (
        prepared_bytes_per_sample * len(full_rows)
        + full_method_working_bytes
    )
    fallback_disk_bytes = (
        prepared_bytes_per_sample * len(fallback_rows)
        + fallback_method_working_bytes
    )

    full_allowed = (
        all(
            seconds
            <= float(config["full_max_projected_shard_hours"]) * 3600.0
            for seconds in full_projection.values()
        )
        and full_projected_total_seconds
        <= float(config["full_max_projected_total_hours"]) * 3600.0
        and full_disk_bytes
        <= free_bytes * float(config["max_fraction_of_free_disk"])
    )
    fallback_allowed = (
        all(
            seconds
            <= float(config["fallback_max_projected_shard_hours"])
            * 3600.0
            for seconds in fallback_projection.values()
        )
        and fallback_projected_total_seconds
        <= float(config["fallback_max_projected_total_hours"]) * 3600.0
        and fallback_disk_bytes
        <= free_bytes * float(config["max_fraction_of_free_disk"])
    )
    if full_allowed:
        choice = "full"
        chosen_manifest = args.full_manifest
        chosen_hash = full_hash
        chosen_rows = full_rows
        chosen_path_map = args.full_path_map
        chosen_path_map_hash = full_path_map_hash
        projections = full_projection
        predicted_disk_bytes = full_disk_bytes
    elif fallback_allowed:
        choice = "fallback"
        chosen_manifest = args.fallback_manifest
        chosen_hash = fallback_hash
        chosen_rows = fallback_rows
        attempt = mainprep_attempt_tag()
        attempt_root = args.output_root / f"attempt_{attempt}"
        attempt_root.mkdir(parents=True, exist_ok=True)
        chosen_path_map = attempt_root / "fallback_dataset_path_map.json"
        run_checked(
            [
                sys.executable,
                str(
                    args.control_root
                    / "analysis/server_rebuttal/build_dataset_path_map.py"
                ),
                "--manifest",
                str(chosen_manifest),
                "--expected-manifest-sha256",
                chosen_hash,
                "--raw-dataset-root",
                str(args.dataset_root),
                "--output",
                str(chosen_path_map),
            ]
        )
        chosen_path_map_hash = file_sha256(chosen_path_map)
        projections = fallback_projection
        predicted_disk_bytes = fallback_disk_bytes
    else:
        raise RuntimeError(
            "Neither full nor frozen fallback satisfies the resource config"
        )

    attempt = mainprep_attempt_tag()
    attempt_root = args.output_root / f"attempt_{attempt}"
    attempt_root.mkdir(parents=True, exist_ok=True)
    prepared_root = attempt_root / f"g0_inputs_{choice}"
    run_checked(
        [
            sys.executable,
            str(
                args.control_root
                / "analysis/server_rebuttal/prepare_g0_frame_inputs.py"
            ),
            "--manifest",
            str(chosen_manifest),
            "--expected-manifest-sha256",
            chosen_hash,
            "--dataset-root",
            str(args.dataset_root),
            "--dataset-path-map",
            str(chosen_path_map),
            "--expected-dataset-path-map-sha256",
            chosen_path_map_hash,
            "--output-root",
            str(prepared_root),
            "--geometry-contract",
            str(args.geometry_contract),
            "--expected-geometry-contract-sha256",
            geometry_hash,
        ]
    )

    shard_dir = attempt_root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_sample_ids = [[] for _ in range(shards_per_method)]
    for index, row in enumerate(chosen_rows):
        shard_sample_ids[index % shards_per_method].append(
            row["sample_id"].strip()
        )
    shard_specs: dict[str, dict[str, object]] = {}
    task_id = 0
    for method in ("GenStereo", "ZeroStereo"):
        for shard_index, sample_ids in enumerate(shard_sample_ids):
            selection_path = (
                shard_dir / f"{method}.shard_{shard_index:02d}.txt"
            )
            with selection_path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write("\n".join(sample_ids) + "\n")
            shard_specs[str(task_id)] = {
                "method": method,
                "shard_index": shard_index,
                "sample_count": len(sample_ids),
                "selection_file": str(selection_path.resolve()),
                "selection_file_sha256": file_sha256(selection_path),
            }
            task_id += 1

    payload = {
        "schema_version": "stereogenbench-main-resource-decision-v1",
        "status": "PASS",
        "decided_at_utc": datetime.now(timezone.utc).isoformat(),
        "choice": choice,
        "resource_config": str(args.config.resolve()),
        "resource_config_sha256": config_hash,
        "probe_sample_count": probe_sample_count,
        "mainprep_attempt": attempt,
        "preflight_decisions": {
            method: {
                "selected_path": str(preflight_paths[method].resolve()),
                "selected_sha256": file_sha256(preflight_paths[method]),
                "all_pass_candidates": [
                    str(path.resolve()) for path in all_pass_paths[method]
                ],
            }
            for method in preflight
        },
        "invalid_preflight_candidates": invalid_preflight_candidates,
        "full_projection_seconds_per_largest_shard": full_projection,
        "fallback_projection_seconds_per_largest_shard": fallback_projection,
        "full_projected_total_seconds_at_four_gpu_limit": (
            full_projected_total_seconds
        ),
        "fallback_projected_total_seconds_at_four_gpu_limit": (
            fallback_projected_total_seconds
        ),
        "selected_projection_seconds_per_largest_shard": projections,
        "predicted_selected_disk_bytes": predicted_disk_bytes,
        "predicted_full_disk_bytes": full_disk_bytes,
        "predicted_fallback_disk_bytes": fallback_disk_bytes,
        "preflight_preparation_summary_sha256": file_sha256(
            preflight_preparation_summary_path
        ),
        "preflight_filesystem_free_bytes_reference": (
            preflight_free_bytes
        ),
        "current_filesystem_free_bytes_reference": current_free_bytes,
        "filesystem_free_bytes_reference": free_bytes,
        "manifest": str(chosen_manifest.resolve()),
        "manifest_sha256": chosen_hash,
        "manifest_rows": len(chosen_rows),
        "dataset_path_map": str(chosen_path_map.resolve()),
        "dataset_path_map_sha256": chosen_path_map_hash,
        "geometry_contract": str(args.geometry_contract.resolve()),
        "geometry_contract_sha256": geometry_hash,
        "model_asset_verification": str(
            args.model_asset_verification.resolve()
        ),
        "model_asset_verification_sha256": (
            model_asset_verification_hash
        ),
        "model_asset_lock_sha256": (
            args.expected_model_asset_lock_sha256
        ),
        "prepared_root": str(prepared_root.resolve()),
        "preparation_summary_sha256": file_sha256(
            prepared_root / "preparation.summary.json"
        ),
        "shards_per_method": shards_per_method,
        "shards": shard_specs,
    }
    attempt_decision = attempt_root / "main_decision.json"
    write_json_atomic_exclusive(attempt_decision, payload)
    write_json_atomic_exclusive(args.decision_json, payload)
    print(file_sha256(args.decision_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
