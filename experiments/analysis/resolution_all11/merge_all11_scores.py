#!/usr/bin/env python3
"""Fail-closed merge and descriptive summaries for all 264 scorer shards."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from all11_common import (
    EVALUATOR_REQUIRED_FIELDS,
    ContractError,
    assert_new_directory,
    canonical_json_sha256,
    finite_float,
    load_config,
    load_json_object,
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
from finalize_all11_task import SAMPLE_OUTPUT_FIELDS


ALL_METRIC_FIELDS = (
    "branch",
    "grid_id",
    "width",
    "height",
    "method",
    "variant",
    "media_type",
    "tier",
    "sample_view_id",
    "sample_id",
    "map_name",
    "scene_name",
    "frames_evaluated",
    "psnr",
    "ssim",
    "prediction",
    "target_rgb",
    "gt_disparity_npz",
    "task_id",
)
CELL_SUMMARY_FIELDS = (
    "branch",
    "grid_id",
    "width",
    "height",
    "method",
    "variant",
    "media_type",
    "tier",
    "n",
    "frames_evaluated",
    "psnr_mean",
    "psnr_std",
    "psnr_median",
    "ssim_mean",
    "ssim_std",
    "ssim_median",
    "psnr_rank_within_tier_media",
    "ssim_rank_within_tier_media",
)
DELTA_FIELDS = (
    "branch",
    "method",
    "variant",
    "media_type",
    "tier",
    "metric",
    "candidate_grid",
    "reference_grid",
    "n",
    "candidate_mean",
    "reference_mean",
    "mean_paired_delta_candidate_minus_reference",
    "median_paired_delta_candidate_minus_reference",
    "mean_absolute_paired_delta",
    "max_absolute_paired_delta",
)
RANK_STABILITY_FIELDS = (
    "branch",
    "pool",
    "tier",
    "media_type",
    "metric",
    "candidate_grid",
    "reference_grid",
    "method_count",
    "spearman_rho",
    "pairwise_order_agreement",
    "top1_same",
    "max_absolute_rank_shift",
)
TASK_LEDGER_FIELDS = (
    "task_id",
    "task_completion",
    "task_completion_sha256",
    "evaluator_csv",
    "evaluator_csv_sha256",
    "sample_output_inventory_sha256",
    "runtime_signature_sha256",
    "rows",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    parser.add_argument("--scores-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _format(number: float) -> str:
    if not math.isfinite(number):
        raise ContractError(f"refusing to serialize non-finite number: {number}")
    return format(number, ".17g")


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ContractError("cannot summarize an empty metric vector")
    return statistics.fmean(values)


def _std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _rank_desc(values: Mapping[str, float]) -> dict[str, float]:
    """Average ranks, descending (higher is better), deterministic under ties."""

    ordered = sorted(values.items(), key=lambda item: (-item[1], item[0]))
    result: dict[str, float] = {}
    index = 0
    while index < len(ordered):
        stop = index + 1
        while stop < len(ordered) and ordered[stop][1] == ordered[index][1]:
            stop += 1
        average_rank = ((index + 1) + stop) / 2.0
        for method, _ in ordered[index:stop]:
            result[method] = average_rank
        index = stop
    return result


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ContractError("rank vectors must be equally sized and nonempty")
    left_mean = _mean(left)
    right_mean = _mean(right)
    numerator = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left, right)
    )
    left_norm = math.sqrt(sum((a - left_mean) ** 2 for a in left))
    right_norm = math.sqrt(sum((b - right_mean) ** 2 for b in right))
    if left_norm == 0 or right_norm == 0:
        return 1.0 if list(left) == list(right) else 0.0
    return numerator / (left_norm * right_norm)


def _pairwise_agreement(
    candidate: Mapping[str, float], reference: Mapping[str, float]
) -> float:
    methods = sorted(candidate)
    if methods != sorted(reference):
        raise ContractError("rank-agreement method sets differ")
    agreements = 0
    comparable = 0
    for left_index, left in enumerate(methods):
        for right in methods[left_index + 1 :]:
            candidate_sign = (candidate[left] > candidate[right]) - (
                candidate[left] < candidate[right]
            )
            reference_sign = (reference[left] > reference[right]) - (
                reference[left] < reference[right]
            )
            if candidate_sign == 0 or reference_sign == 0:
                continue
            comparable += 1
            agreements += int(candidate_sign == reference_sign)
    return agreements / comparable if comparable else 1.0


def _validate_status_log(path: Path, expected_ids: Sequence[str]) -> None:
    try:
        lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except OSError as exc:
        raise ContractError(f"cannot read status log {path}: {exc}") from exc
    if len(lines) != len(expected_ids):
        raise ContractError(
            f"status-log row count mismatch: expected={len(expected_ids)}, "
            f"observed={len(lines)}, path={path}"
        )
    observed: list[str] = []
    for index, line in enumerate(lines):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError(
                f"status log has invalid JSON at line {index + 1}: {path}"
            ) from exc
        if not isinstance(payload, dict) or payload.get("status") != "ok":
            raise ContractError(
                f"status log contains a non-ok record at line {index + 1}: {path}"
            )
        observed.append(str(payload.get("sample_view_id", "")).strip())
    if observed != list(expected_ids):
        raise ContractError(f"status-log sample order differs: {path}")


def _validate_sample_inventory(
    path: Path,
    evaluator_root: Path,
    expected_ids: Sequence[str],
) -> None:
    fields, rows = read_csv_rows(path)
    if tuple(fields) != SAMPLE_OUTPUT_FIELDS:
        raise ContractError(
            f"sample-output inventory schema mismatch: {path}"
        )
    ids = [row["sample_view_id"].strip() for row in rows]
    if ids != list(expected_ids):
        raise ContractError(
            f"sample-output inventory IDs differ from shard: {path}"
        )
    for row in rows:
        expected_path = (
            evaluator_root / row["sample_view_id"] / "metrics.json"
        ).resolve()
        if Path(row["path"]).resolve() != expected_path:
            raise ContractError(
                f"sample-output inventory path differs for "
                f"{row['sample_view_id']}"
            )
        try:
            expected_size = int(row["size_bytes"])
        except ValueError as exc:
            raise ContractError(
                f"invalid sample-output size for {row['sample_view_id']}"
            ) from exc
        if expected_size <= 0 or expected_path.stat().st_size != expected_size:
            raise ContractError(
                f"sample-output size changed for {row['sample_view_id']}"
            )
        require_sha256(
            expected_path,
            row["sha256"],
            f"sample output {row['sample_view_id']}",
        )


def _expected_command(
    config: Mapping[str, Any], task: Mapping[str, str], task_dir: Path
) -> list[str]:
    return [
        str(config["server"]["python"]),
        str(config["server"]["evaluator"]["path"]),
        "--manifest",
        task["selected_manifest"],
        "--pred-root",
        task["prediction_root"],
        "--model-name",
        task["method"],
        "--variant",
        task["variant"],
        "--metric-validity",
        metric_validity_for_tier(task["tier"]),
        "--output-root",
        str((task_dir / "evaluator").resolve()),
        "--status-jsonl",
        str((task_dir / "status.jsonl").resolve()),
        "--source-view",
        "left",
        "--num-shards",
        task["num_shards"],
        "--shard-index",
        task["shard_index"],
        "--height",
        task["height"],
        "--width",
        task["width"],
        "--frame-stride",
        "1",
        "--border",
        "3",
        "--metrics",
        "psnr",
        "ssim",
        "--device",
        "cpu",
        "--fail-fast",
    ]


def _validate_task(
    config: Mapping[str, Any],
    expected_config_sha256: str,
    inventory: Mapping[str, Any],
    task: Mapping[str, str],
    task_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    task_id = int(task["task_id"])
    completion_path = task_dir / "TASK_COMPLETION.json"
    completion = load_json_object(completion_path, "task completion")
    required_completion = {
        "schema_version",
        "status",
        "task_id",
        "task_spec",
        "task_spec_sha256",
        "config_sha256",
        "task_plan_sha256",
        "selected_manifest_sha256",
        "expected_ids_sha256",
        "observed_ids_sha256",
        "expected_rows",
        "observed_rows",
        "evaluator_csv",
        "evaluator_csv_sha256",
        "sample_output_inventory",
        "sample_output_inventory_rows",
        "sample_output_inventory_sha256",
        "status_jsonl",
        "status_jsonl_sha256",
        "command_record",
        "command_record_sha256",
        "evaluator_log",
        "evaluator_log_sha256",
        "started_unix",
        "completed_unix",
        "elapsed_seconds",
        "runtime_signature",
    }
    missing = sorted(required_completion - set(completion))
    if missing:
        raise ContractError(
            f"task {task_id} completion is missing fields: {missing}"
        )
    if (
        completion["schema_version"]
        != "stereogenbench-resolution-all11-task-v1"
        or completion["status"] != "complete"
        or completion["task_id"] != task_id
    ):
        raise ContractError(f"task {task_id} completion identity is invalid")
    if completion["config_sha256"] != expected_config_sha256:
        raise ContractError(f"task {task_id} config hash differs")
    if completion["task_plan_sha256"] != inventory["task_plan_sha256"]:
        raise ContractError(f"task {task_id} plan hash differs")
    if completion["runtime_signature"] != inventory["runtime_signature"]:
        raise ContractError(f"task {task_id} runtime signature differs")
    if completion["task_spec"] != dict(task):
        raise ContractError(f"task {task_id} task_spec differs")
    if completion["task_spec_sha256"] != canonical_json_sha256(dict(task)):
        raise ContractError(f"task {task_id} task_spec hash differs")
    if completion["selected_manifest_sha256"] != inventory[
        "selected_manifest_sha256"
    ][task["branch"]]:
        raise ContractError(f"task {task_id} selected-manifest hash differs")
    started = float(completion["started_unix"])
    completed = float(completion["completed_unix"])
    elapsed = float(completion["elapsed_seconds"])
    if not all(math.isfinite(value) for value in (started, completed, elapsed)):
        raise ContractError(f"task {task_id} has non-finite timing")
    if completed < started or elapsed < 0 or abs((completed - started) - elapsed) > 1e-6:
        raise ContractError(f"task {task_id} timing is inconsistent")

    selected_ids, manifest_by_id = read_selected_manifest(
        Path(task["selected_manifest"]), int(task["selected_count"])
    )
    expected_ids = shard_ids(
        selected_ids, int(task["shard_index"]), int(task["num_shards"])
    )
    expected_ids_hash = canonical_json_sha256(expected_ids)
    if (
        completion["expected_ids_sha256"] != expected_ids_hash
        or completion["observed_ids_sha256"] != expected_ids_hash
        or int(completion["expected_rows"]) != len(expected_ids)
        or int(completion["observed_rows"]) != len(expected_ids)
    ):
        raise ContractError(f"task {task_id} shard coverage record differs")

    evaluator_root = (
        task_dir / "evaluator" / task["method"] / task["variant"]
    )
    shard_path = (
        evaluator_root / "shards" / f"metrics_shard_{task['shard_index']}.csv"
    )
    if Path(completion["evaluator_csv"]).resolve() != shard_path.resolve():
        raise ContractError(f"task {task_id} evaluator CSV path differs")
    require_sha256(
        shard_path,
        str(completion["evaluator_csv_sha256"]),
        f"task {task_id} evaluator CSV",
    )
    fields, rows = read_csv_rows(shard_path)
    missing_fields = sorted(set(EVALUATOR_REQUIRED_FIELDS) - set(fields))
    if missing_fields:
        raise ContractError(
            f"task {task_id} evaluator CSV lacks fields: {missing_fields}"
        )
    observed_ids = [row["sample_view_id"].strip() for row in rows]
    if observed_ids != expected_ids:
        raise ContractError(f"task {task_id} evaluator IDs differ")

    sample_inventory_path = task_dir / "sample_output_inventory.csv"
    if Path(completion["sample_output_inventory"]).resolve() != (
        sample_inventory_path.resolve()
    ):
        raise ContractError(f"task {task_id} sample-inventory path differs")
    require_sha256(
        sample_inventory_path,
        str(completion["sample_output_inventory_sha256"]),
        f"task {task_id} sample-output inventory",
    )
    if int(completion["sample_output_inventory_rows"]) != len(expected_ids):
        raise ContractError(f"task {task_id} sample-inventory count differs")
    _validate_sample_inventory(
        sample_inventory_path, evaluator_root, expected_ids
    )

    status_path = task_dir / "status.jsonl"
    command_path = task_dir / "COMMAND.json"
    log_path = task_dir / "evaluator.log"
    for actual, completion_key, hash_key, label in (
        (status_path, "status_jsonl", "status_jsonl_sha256", "status log"),
        (command_path, "command_record", "command_record_sha256", "command"),
        (log_path, "evaluator_log", "evaluator_log_sha256", "evaluator log"),
    ):
        if Path(completion[completion_key]).resolve() != actual.resolve():
            raise ContractError(f"task {task_id} {label} path differs")
        require_sha256(
            actual,
            str(completion[hash_key]),
            f"task {task_id} {label}",
        )
    _validate_status_log(status_path, expected_ids)
    command = load_json_object(command_path, "command record")
    if (
        command.get("schema_version")
        != "stereogenbench-resolution-all11-command-v1"
        or command.get("task_id") != task_id
        or command.get("config_sha256") != expected_config_sha256
        or command.get("evaluator_sha256")
        != config["server"]["evaluator"]["sha256"]
        or command.get("argv") != _expected_command(config, task, task_dir)
    ):
        raise ContractError(f"task {task_id} command record differs")

    metric_validity = metric_validity_for_tier(task["tier"])
    normalized: list[dict[str, Any]] = []
    for row in rows:
        sample_view_id = row["sample_view_id"].strip()
        manifest_row = manifest_by_id[sample_view_id]
        if (
            row["status"] != "ok"
            or row["model_name"] != task["method"]
            or row["variant"] != task["variant"]
            or row["metric_validity"] != metric_validity
            or int(row["metric_width"]) != int(task["width"])
            or int(row["metric_height"]) != int(task["height"])
        ):
            raise ContractError(
                f"task {task_id}/{sample_view_id} evaluator identity differs"
            )
        if row["sample_id"] != manifest_row["sample_id"]:
            raise ContractError(
                f"task {task_id}/{sample_view_id} sample_id differs"
            )
        for optional_identity in ("map_name", "scene_name"):
            if optional_identity in manifest_row and (
                row[optional_identity] != manifest_row[optional_identity]
            ):
                raise ContractError(
                    f"task {task_id}/{sample_view_id} "
                    f"{optional_identity} differs"
                )
        expected_prediction = (
            Path(task["prediction_root"])
            / sample_view_id
            / "generated_right.mp4"
        ).resolve()
        if Path(row["prediction"]).resolve() != expected_prediction:
            raise ContractError(
                f"task {task_id}/{sample_view_id} prediction path differs"
            )
        if Path(row["target_rgb"]).resolve() != Path(
            manifest_row["target_rgb"]
        ).resolve():
            raise ContractError(
                f"task {task_id}/{sample_view_id} target path differs"
            )
        if Path(row["gt_disparity_npz"]).resolve() != Path(
            manifest_row["gt_disparity_npz"]
        ).resolve():
            raise ContractError(
                f"task {task_id}/{sample_view_id} disparity path differs"
            )
        try:
            frame_stride = int(row["frame_stride"])
            frames_expected = int(row["frames_expected"])
            component_counts = [
                frames_expected,
                int(row["pred_frames"]),
                int(row["left_frames"]),
                int(row["target_frames"]),
            ]
        except ValueError as exc:
            raise ContractError(
                f"task {task_id}/{sample_view_id} invalid frame metadata"
            ) from exc
        if (
            frame_stride != 1
            or frames_expected != int(manifest_row["frames"])
            or any(value <= 0 for value in component_counts)
            or row["max_frames"].strip() not in {"", "None", "null"}
        ):
            raise ContractError(
                f"task {task_id}/{sample_view_id} frame contract differs"
            )
        psnr = finite_float(row["psnr"], "psnr")
        ssim = finite_float(row["ssim"], "ssim")
        if psnr < 0 or not -1.000001 <= ssim <= 1.000001:
            raise ContractError(
                f"task {task_id}/{sample_view_id} metric range is invalid"
            )
        try:
            frames_evaluated = int(row["frames_evaluated"])
        except ValueError as exc:
            raise ContractError(
                f"task {task_id}/{sample_view_id} invalid frame count"
            ) from exc
        if frames_evaluated <= 0:
            raise ContractError(
                f"task {task_id}/{sample_view_id} has no evaluated frames"
            )
        if frames_evaluated != min(component_counts):
            raise ContractError(
                f"task {task_id}/{sample_view_id} did not score all jointly "
                f"available frames"
            )
        normalized.append(
            {
                "branch": task["branch"],
                "grid_id": task["grid_id"],
                "width": task["width"],
                "height": task["height"],
                "method": task["method"],
                "variant": task["variant"],
                "media_type": task["media_type"],
                "tier": task["tier"],
                "sample_view_id": sample_view_id,
                "sample_id": manifest_row["sample_id"],
                "map_name": manifest_row.get("map_name", ""),
                "scene_name": manifest_row.get("scene_name", ""),
                "frames_evaluated": frames_evaluated,
                "psnr": _format(psnr),
                "ssim": _format(ssim),
                "prediction": row["prediction"],
                "target_rgb": row["target_rgb"],
                "gt_disparity_npz": row["gt_disparity_npz"],
                "task_id": task_id,
            }
        )
    ledger = {
        "task_id": task_id,
        "task_completion": str(completion_path.resolve()),
        "task_completion_sha256": sha256_file(completion_path),
        "evaluator_csv": str(shard_path.resolve()),
        "evaluator_csv_sha256": completion["evaluator_csv_sha256"],
        "sample_output_inventory_sha256": completion[
            "sample_output_inventory_sha256"
        ],
        "runtime_signature_sha256": canonical_json_sha256(
            completion["runtime_signature"]
        ),
        "rows": len(normalized),
    }
    return normalized, ledger


def _cell_summaries(
    all_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], dict[str, float]]]:
    grouped: dict[
        tuple[str, str, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    for row in all_rows:
        grouped[(row["branch"], row["grid_id"], row["method"])].append(row)
    summaries: list[dict[str, Any]] = []
    means: dict[tuple[str, str, str], dict[str, float]] = {}
    for key in sorted(grouped):
        rows = grouped[key]
        first = rows[0]
        psnr = [float(row["psnr"]) for row in rows]
        ssim = [float(row["ssim"]) for row in rows]
        cell_means = {"psnr": _mean(psnr), "ssim": _mean(ssim)}
        means[key] = cell_means
        summaries.append(
            {
                "branch": first["branch"],
                "grid_id": first["grid_id"],
                "width": first["width"],
                "height": first["height"],
                "method": first["method"],
                "variant": first["variant"],
                "media_type": first["media_type"],
                "tier": first["tier"],
                "n": len(rows),
                "frames_evaluated": sum(
                    int(row["frames_evaluated"]) for row in rows
                ),
                "psnr_mean": _format(cell_means["psnr"]),
                "psnr_std": _format(_std(psnr)),
                "psnr_median": _format(statistics.median(psnr)),
                "ssim_mean": _format(cell_means["ssim"]),
                "ssim_std": _format(_std(ssim)),
                "ssim_median": _format(statistics.median(ssim)),
            }
        )

    for branch in sorted({row["branch"] for row in summaries}):
        for grid_id in sorted({row["grid_id"] for row in summaries}):
            cells = [
                row
                for row in summaries
                if row["branch"] == branch and row["grid_id"] == grid_id
            ]
            for metric in ("psnr", "ssim"):
                for tier in ("G0", "G1", "G2"):
                    for media_type in ("image", "video"):
                        cohort = [
                            row
                            for row in cells
                            if row["tier"] == tier
                            and row["media_type"] == media_type
                        ]
                        ranks = (
                            _rank_desc(
                                {
                                    row["method"]: float(
                                        row[f"{metric}_mean"]
                                    )
                                    for row in cohort
                                }
                            )
                            if len(cohort) >= 2
                            else {}
                        )
                        for row in cohort:
                            row[
                                f"{metric}_rank_within_tier_media"
                            ] = (
                                _format(ranks[row["method"]])
                                if ranks
                                else ""
                            )
    summaries.sort(key=lambda row: (row["branch"], row["grid_id"], row["method"]))
    return summaries, means


def _grid_deltas(
    all_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    lookup: dict[
        tuple[str, str, str, str], Mapping[str, Any]
    ] = {}
    for row in all_rows:
        key = (
            str(row["branch"]),
            str(row["grid_id"]),
            str(row["method"]),
            str(row["sample_view_id"]),
        )
        if key in lookup:
            raise ContractError(f"duplicate merged metric key: {key}")
        lookup[key] = row
    output: list[dict[str, Any]] = []
    methods: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in all_rows:
        methods[(str(row["branch"]), str(row["method"]))] = row
    for (branch, method), identity in sorted(methods.items()):
        reference_ids = sorted(
            sample_id
            for observed_branch, grid, observed_method, sample_id in lookup
            if observed_branch == branch
            and grid == "832x480"
            and observed_method == method
        )
        for candidate_grid in ("416x240", "624x360"):
            candidate_ids = sorted(
                sample_id
                for observed_branch, grid, observed_method, sample_id in lookup
                if observed_branch == branch
                and grid == candidate_grid
                and observed_method == method
            )
            if candidate_ids != reference_ids:
                raise ContractError(
                    f"paired-grid sample IDs differ for "
                    f"{branch}/{method}/{candidate_grid}"
                )
            for metric in ("psnr", "ssim"):
                candidate_values = [
                    float(
                        lookup[(branch, candidate_grid, method, sample_id)][metric]
                    )
                    for sample_id in reference_ids
                ]
                reference_values = [
                    float(
                        lookup[(branch, "832x480", method, sample_id)][metric]
                    )
                    for sample_id in reference_ids
                ]
                deltas = [
                    candidate - reference
                    for candidate, reference in zip(
                        candidate_values, reference_values
                    )
                ]
                output.append(
                    {
                        "branch": branch,
                        "method": method,
                        "variant": identity["variant"],
                        "media_type": identity["media_type"],
                        "tier": identity["tier"],
                        "metric": metric,
                        "candidate_grid": candidate_grid,
                        "reference_grid": "832x480",
                        "n": len(deltas),
                        "candidate_mean": _format(_mean(candidate_values)),
                        "reference_mean": _format(_mean(reference_values)),
                        "mean_paired_delta_candidate_minus_reference": _format(
                            _mean(deltas)
                        ),
                        "median_paired_delta_candidate_minus_reference": _format(
                            statistics.median(deltas)
                        ),
                        "mean_absolute_paired_delta": _format(
                            _mean([abs(value) for value in deltas])
                        ),
                        "max_absolute_paired_delta": _format(
                            max(abs(value) for value in deltas)
                        ),
                    }
                )
    return output


def _rank_stability(
    summaries: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    branches = sorted({str(row["branch"]) for row in summaries})
    cohorts = (
        ("G0:image", "G0", "image", 4),
        ("G0:video", "G0", "video", 2),
        ("G2:video", "G2", "video", 3),
    )
    for branch in branches:
        for pool, tier, media_type, expected_method_count in cohorts:
            for metric in ("psnr", "ssim"):
                reference_values = {
                    str(row["method"]): float(row[f"{metric}_mean"])
                    for row in summaries
                    if row["branch"] == branch
                    and row["grid_id"] == "832x480"
                    and row["tier"] == tier
                    and row["media_type"] == media_type
                }
                if len(reference_values) != expected_method_count:
                    raise ContractError(
                        f"rank cohort cardinality differs for {branch}/{pool}: "
                        f"expected={expected_method_count}, "
                        f"observed={len(reference_values)}"
                    )
                reference_ranks = _rank_desc(reference_values)
                reference_order = sorted(
                    reference_values,
                    key=lambda method: (
                        -reference_values[method],
                        method,
                    ),
                )
                for candidate_grid in ("416x240", "624x360"):
                    candidate_values = {
                        str(row["method"]): float(row[f"{metric}_mean"])
                        for row in summaries
                        if row["branch"] == branch
                        and row["grid_id"] == candidate_grid
                        and row["tier"] == tier
                        and row["media_type"] == media_type
                    }
                    if set(candidate_values) != set(reference_values):
                        raise ContractError(
                            f"rank-stability method set differs for "
                            f"{branch}/{pool}/{metric}/{candidate_grid}"
                        )
                    candidate_ranks = _rank_desc(candidate_values)
                    methods = sorted(reference_values)
                    candidate_order = sorted(
                        candidate_values,
                        key=lambda method: (
                            -candidate_values[method],
                            method,
                        ),
                    )
                    output.append(
                        {
                            "branch": branch,
                            "pool": pool,
                            "tier": tier,
                            "media_type": media_type,
                            "metric": metric,
                            "candidate_grid": candidate_grid,
                            "reference_grid": "832x480",
                            "method_count": len(methods),
                            "spearman_rho": _format(
                                _pearson(
                                    [candidate_ranks[method] for method in methods],
                                    [reference_ranks[method] for method in methods],
                                )
                            ),
                            "pairwise_order_agreement": _format(
                                _pairwise_agreement(
                                    candidate_values, reference_values
                                )
                            ),
                            "top1_same": str(
                                candidate_order[0] == reference_order[0]
                            ).lower(),
                            "max_absolute_rank_shift": _format(
                                max(
                                    abs(
                                        candidate_ranks[method]
                                        - reference_ranks[method]
                                    )
                                    for method in methods
                                )
                            ),
                        }
                    )
    return output


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    config = load_config(args.config, args.expected_config_sha256)
    inventory, tasks = validate_inventory_completion(
        config, args.expected_config_sha256, args.prepare_dir
    )
    if inventory["runtime_signature"] != runtime_signature():
        raise ContractError("merge runtime differs from the scorer runtime")
    assert_new_directory(
        args.output_dir, Path(config["server"]["allowed_run_root"])
    )
    tasks_root = args.scores_dir / "tasks"
    if not tasks_root.is_dir():
        raise ContractError(f"scores task directory is missing: {tasks_root}")
    expected_names = {f"task_{index:06d}" for index in range(len(tasks))}
    observed_names = {entry.name for entry in tasks_root.iterdir()}
    if observed_names != expected_names:
        raise ContractError(
            f"score task directory set differs: "
            f"missing={sorted(expected_names - observed_names)[:10]}, "
            f"extra={sorted(observed_names - expected_names)[:10]}"
        )

    all_rows: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for task in tasks:
        task_dir = tasks_root / f"task_{int(task['task_id']):06d}"
        if not task_dir.is_dir():
            raise ContractError(f"task path is not a directory: {task_dir}")
        rows, task_ledger = _validate_task(
            config,
            args.expected_config_sha256,
            inventory,
            task,
            task_dir,
        )
        all_rows.extend(rows)
        ledger.append(task_ledger)

    if len(all_rows) != int(config["expected_merged_rows"]):
        raise ContractError(
            f"merged row count mismatch: expected={config['expected_merged_rows']}, "
            f"observed={len(all_rows)}"
        )
    keys = [
        (
            row["branch"],
            row["grid_id"],
            row["method"],
            row["sample_view_id"],
        )
        for row in all_rows
    ]
    if len(set(keys)) != len(keys):
        raise ContractError("merged rows contain duplicate cell/sample keys")
    all_rows.sort(
        key=lambda row: (
            row["branch"],
            row["grid_id"],
            row["method"],
            row["sample_view_id"],
        )
    )
    summaries, _ = _cell_summaries(all_rows)
    deltas = _grid_deltas(all_rows)
    rank_stability = _rank_stability(summaries)

    if len(summaries) != 66:
        raise ContractError(
            f"cell-summary row count mismatch: expected=66, observed={len(summaries)}"
        )
    if len(deltas) != 88:
        raise ContractError(
            f"grid-delta row count mismatch: expected=88, observed={len(deltas)}"
        )
    if len(rank_stability) != 24:
        raise ContractError(
            f"rank-stability row count mismatch: expected=24, "
            f"observed={len(rank_stability)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    all_path = args.output_dir / "all_metrics.csv"
    summary_path = args.output_dir / "cell_summary.csv"
    delta_path = args.output_dir / "grid_deltas_vs_832.csv"
    rank_path = args.output_dir / "rank_stability_vs_832.csv"
    ledger_path = args.output_dir / "task_completion_ledger.csv"
    write_csv_exclusive(all_path, ALL_METRIC_FIELDS, all_rows)
    write_csv_exclusive(summary_path, CELL_SUMMARY_FIELDS, summaries)
    write_csv_exclusive(delta_path, DELTA_FIELDS, deltas)
    write_csv_exclusive(
        rank_path, RANK_STABILITY_FIELDS, rank_stability
    )
    write_csv_exclusive(ledger_path, TASK_LEDGER_FIELDS, ledger)
    completed = time.time()
    completion = {
        "schema_version": "stereogenbench-resolution-all11-merge-v1",
        "status": "complete",
        "experiment_id": config["experiment_id"],
        "config_sha256": args.expected_config_sha256,
        "task_plan_sha256": inventory["task_plan_sha256"],
        "task_count": len(tasks),
        "all_metrics_rows": len(all_rows),
        "cell_summary_rows": len(summaries),
        "grid_delta_rows": len(deltas),
        "rank_stability_rows": len(rank_stability),
        "artifacts": {
            "all_metrics.csv": sha256_file(all_path),
            "cell_summary.csv": sha256_file(summary_path),
            "grid_deltas_vs_832.csv": sha256_file(delta_path),
            "rank_stability_vs_832.csv": sha256_file(rank_path),
            "task_completion_ledger.csv": sha256_file(ledger_path),
        },
        "task_completion_set_sha256": canonical_json_sha256(
            [
                {
                    "task_id": row["task_id"],
                    "task_completion_sha256": row["task_completion_sha256"],
                }
                for row in ledger
            ]
        ),
        "runtime_signature": inventory["runtime_signature"],
        "runtime_signature_sha256": canonical_json_sha256(
            inventory["runtime_signature"]
        ),
        "started_unix": started,
        "completed_unix": completed,
        "elapsed_seconds": completed - started,
    }
    write_json_exclusive(args.output_dir / "MERGE_COMPLETION.json", completion)
    return completion


def main() -> int:
    args = parse_args()
    print(json.dumps(run(args), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
