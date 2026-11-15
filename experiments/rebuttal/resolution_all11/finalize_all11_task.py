#!/usr/bin/env python3
"""Validate one evaluator shard and seal it with an immutable completion record."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping

from all11_common import (
    EVALUATOR_REQUIRED_FIELDS,
    ContractError,
    canonical_json_sha256,
    environment_snapshot,
    finite_float,
    load_config,
    metric_validity_for_tier,
    read_csv_rows,
    read_selected_manifest,
    require_sha256,
    runtime_signature,
    sha256_file,
    shard_ids,
    validate_inventory_completion,
    write_csv_exclusive,
    write_json_exclusive,
)


SAMPLE_OUTPUT_FIELDS = (
    "sample_view_id",
    "path",
    "size_bytes",
    "sha256",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--started-unix", type=float, required=True)
    return parser.parse_args()


def _positive_csv_int(value: str, label: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ContractError(f"{label} is not an integer: {value!r}") from exc
    if parsed <= 0:
        raise ContractError(f"{label} must be positive: {parsed}")
    return parsed


def _same_path(left: str, right: Path) -> bool:
    return Path(left).resolve() == right.resolve()


def validate_and_finalize(
    config: Mapping[str, Any],
    expected_config_sha256: str,
    prepare_dir: Path,
    task_dir: Path,
    task_id: int,
    started_unix: float,
) -> dict[str, Any]:
    inventory, tasks = validate_inventory_completion(
        config, expected_config_sha256, prepare_dir
    )
    if not 0 <= task_id < len(tasks):
        raise ContractError(f"task_id is out of range: {task_id}")
    task = tasks[task_id]
    if int(task["task_id"]) != task_id:
        raise ContractError("task-plan index and task_id differ")

    manifest_path = Path(task["selected_manifest"])
    selected_hash = inventory["selected_manifest_sha256"][task["branch"]]
    require_sha256(
        manifest_path, str(selected_hash), "task selected manifest"
    )
    selected_ids, manifest_by_id = read_selected_manifest(
        manifest_path, int(task["selected_count"])
    )
    expected_ids = shard_ids(
        selected_ids, int(task["shard_index"]), int(task["num_shards"])
    )

    evaluator_root = (
        task_dir / "evaluator" / task["method"] / task["variant"]
    )
    shard_path = (
        evaluator_root / "shards" / f"metrics_shard_{task['shard_index']}.csv"
    )
    observed_shards = sorted(
        path.resolve()
        for path in evaluator_root.glob("shards/metrics_shard_*.csv")
    )
    if observed_shards != [shard_path.resolve()]:
        raise ContractError(
            f"unexpected evaluator shard files for task {task_id}: "
            f"{observed_shards}"
        )
    fields, rows = read_csv_rows(shard_path)
    missing_fields = sorted(set(EVALUATOR_REQUIRED_FIELDS) - set(fields))
    if missing_fields:
        raise ContractError(
            f"evaluator CSV lacks required fields: {missing_fields}"
        )
    if len(rows) != len(expected_ids):
        raise ContractError(
            f"task {task_id} row count mismatch: expected={len(expected_ids)}, "
            f"observed={len(rows)}"
        )
    observed_ids = [row["sample_view_id"].strip() for row in rows]
    if observed_ids != expected_ids:
        raise ContractError(
            f"task {task_id} sample IDs/order differ from the frozen shard"
        )
    if len(set(observed_ids)) != len(observed_ids):
        raise ContractError(f"task {task_id} has duplicate sample IDs")

    metric_validity = metric_validity_for_tier(task["tier"])
    sample_inventory: list[dict[str, Any]] = []
    for row in rows:
        sample_view_id = row["sample_view_id"].strip()
        manifest_row = manifest_by_id[sample_view_id]
        if row["status"] != "ok":
            raise ContractError(
                f"task {task_id}/{sample_view_id} status is not ok"
            )
        if row["model_name"] != task["method"] or row["variant"] != task["variant"]:
            raise ContractError(
                f"task {task_id}/{sample_view_id} method or variant mismatch"
            )
        if row["metric_validity"] != metric_validity:
            raise ContractError(
                f"task {task_id}/{sample_view_id} metric-validity mismatch"
            )
        if row["sample_id"] != manifest_row["sample_id"]:
            raise ContractError(
                f"task {task_id}/{sample_view_id} sample_id mismatch"
            )
        for optional_identity in ("map_name", "scene_name"):
            if optional_identity in manifest_row and (
                row[optional_identity] != manifest_row[optional_identity]
            ):
                raise ContractError(
                    f"task {task_id}/{sample_view_id} "
                    f"{optional_identity} mismatch"
                )
        prediction = (
            Path(task["prediction_root"])
            / sample_view_id
            / "generated_right.mp4"
        )
        if not _same_path(row["prediction"], prediction):
            raise ContractError(
                f"task {task_id}/{sample_view_id} prediction path mismatch"
            )
        if not _same_path(row["target_rgb"], Path(manifest_row["target_rgb"])):
            raise ContractError(
                f"task {task_id}/{sample_view_id} target path mismatch"
            )
        if not _same_path(
            row["gt_disparity_npz"],
            Path(manifest_row["gt_disparity_npz"]),
        ):
            raise ContractError(
                f"task {task_id}/{sample_view_id} disparity path mismatch"
            )
        if int(row["metric_width"]) != int(task["width"]) or int(
            row["metric_height"]
        ) != int(task["height"]):
            raise ContractError(
                f"task {task_id}/{sample_view_id} metric grid mismatch"
            )
        if int(row["frame_stride"]) != 1:
            raise ContractError(
                f"task {task_id}/{sample_view_id} frame_stride is not 1"
            )
        if row["max_frames"].strip() not in {"", "None", "null"}:
            raise ContractError(
                f"task {task_id}/{sample_view_id} unexpectedly caps frames"
            )
        frames_expected = _positive_csv_int(
            row["frames_expected"], "frames_expected"
        )
        if frames_expected != int(manifest_row["frames"]):
            raise ContractError(
                f"task {task_id}/{sample_view_id} frames_expected mismatch"
            )
        component_counts = [
            frames_expected,
            _positive_csv_int(row["pred_frames"], "pred_frames"),
            _positive_csv_int(row["left_frames"], "left_frames"),
            _positive_csv_int(row["target_frames"], "target_frames"),
        ]
        frames_evaluated = _positive_csv_int(
            row["frames_evaluated"], "frames_evaluated"
        )
        if frames_evaluated != min(component_counts):
            raise ContractError(
                f"task {task_id}/{sample_view_id} did not evaluate every "
                f"jointly available frame"
            )
        psnr = finite_float(row["psnr"], "psnr")
        ssim = finite_float(row["ssim"], "ssim")
        if psnr < 0:
            raise ContractError(
                f"task {task_id}/{sample_view_id} has negative PSNR"
            )
        if not -1.000001 <= ssim <= 1.000001:
            raise ContractError(
                f"task {task_id}/{sample_view_id} has out-of-range SSIM"
            )

        sample_json = evaluator_root / sample_view_id / "metrics.json"
        if not sample_json.is_file() or sample_json.stat().st_size <= 0:
            raise ContractError(
                f"task {task_id}/{sample_view_id} lacks metrics.json"
            )
        sample_inventory.append(
            {
                "sample_view_id": sample_view_id,
                "path": str(sample_json.resolve()),
                "size_bytes": sample_json.stat().st_size,
                "sha256": sha256_file(sample_json),
            }
        )

    sample_inventory_path = task_dir / "sample_output_inventory.csv"
    write_csv_exclusive(
        sample_inventory_path, SAMPLE_OUTPUT_FIELDS, sample_inventory
    )
    status_path = task_dir / "status.jsonl"
    command_path = task_dir / "COMMAND.json"
    if not status_path.is_file() or status_path.stat().st_size <= 0:
        raise ContractError(f"task {task_id} lacks a nonempty status log")
    if not command_path.is_file() or command_path.stat().st_size <= 0:
        raise ContractError(f"task {task_id} lacks its command record")
    stdout_path = task_dir / "evaluator.log"
    if not stdout_path.is_file():
        raise ContractError(f"task {task_id} lacks evaluator.log")

    completed_unix = time.time()
    completion = {
        "schema_version": "stereogenbench-resolution-all11-task-v1",
        "status": "complete",
        "task_id": task_id,
        "task_spec": dict(task),
        "task_spec_sha256": canonical_json_sha256(dict(task)),
        "config_sha256": expected_config_sha256,
        "task_plan_sha256": inventory["task_plan_sha256"],
        "selected_manifest_sha256": selected_hash,
        "expected_ids_sha256": canonical_json_sha256(expected_ids),
        "observed_ids_sha256": canonical_json_sha256(observed_ids),
        "expected_rows": len(expected_ids),
        "observed_rows": len(rows),
        "evaluator_csv": str(shard_path.resolve()),
        "evaluator_csv_sha256": sha256_file(shard_path),
        "sample_output_inventory": str(sample_inventory_path.resolve()),
        "sample_output_inventory_rows": len(sample_inventory),
        "sample_output_inventory_sha256": sha256_file(sample_inventory_path),
        "status_jsonl": str(status_path.resolve()),
        "status_jsonl_sha256": sha256_file(status_path),
        "command_record": str(command_path.resolve()),
        "command_record_sha256": sha256_file(command_path),
        "evaluator_log": str(stdout_path.resolve()),
        "evaluator_log_sha256": sha256_file(stdout_path),
        "started_unix": started_unix,
        "completed_unix": completed_unix,
        "elapsed_seconds": completed_unix - started_unix,
        "environment": environment_snapshot(),
        "runtime_signature": runtime_signature(),
    }
    write_json_exclusive(task_dir / "TASK_COMPLETION.json", completion)
    return completion


def main() -> int:
    args = parse_args()
    config = load_config(args.config, args.expected_config_sha256)
    completion = validate_and_finalize(
        config,
        args.expected_config_sha256,
        args.prepare_dir,
        args.task_dir,
        args.task_id,
        args.started_unix,
    )
    print(json.dumps(completion, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
