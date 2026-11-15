#!/usr/bin/env python3
"""Choose 833-row full or frozen 176-row fallback from the one-row smoke."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from g1_utils import (
    load_json_object,
    require_sha256,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-g1-resource-decision-v1"
MARKER_SCHEMA = "stereogenbench-g1-task-complete-v1"


def projected_wall_hours(
    *,
    rows: int,
    conditions: int,
    shards: int,
    concurrent_gpus: int,
    seconds_per_prediction: float,
    model_load_seconds: float,
    safety_factor: float,
) -> float:
    if (
        rows <= 0
        or conditions <= 0
        or shards <= 0
        or concurrent_gpus <= 0
        or concurrent_gpus > shards
        or not math.isfinite(seconds_per_prediction)
        or seconds_per_prediction <= 0
        or not math.isfinite(model_load_seconds)
        or model_load_seconds < 0
        or not math.isfinite(safety_factor)
        or safety_factor < 1
    ):
        raise ValueError("Invalid resource projection inputs")
    largest_shard_samples = math.ceil(rows / shards)
    one_wave_seconds = (
        model_load_seconds
        + largest_shard_samples * conditions * seconds_per_prediction
    )
    waves = math.ceil(shards / concurrent_gpus)
    return one_wave_seconds * waves * safety_factor / 3600.0


def decide(
    smoke_marker_path: Path,
    *,
    expected_smoke_marker_sha256: str,
    maximum_wall_hours: float = 28.0,
    safety_factor: float = 1.35,
    full_rows: int = 833,
    fallback_rows: int = 176,
    conditions: int = 6,
    shards: int = 4,
    concurrent_gpus: int = 2,
) -> dict[str, object]:
    marker_hash = require_sha256(
        smoke_marker_path,
        expected_smoke_marker_sha256,
        "smoke completion marker",
    )
    marker = load_json_object(smoke_marker_path, "smoke completion marker")
    if (
        marker.get("schema_version") != MARKER_SCHEMA
        or marker.get("status") != "PASS"
        or marker.get("accounting_complete") is not True
        or marker.get("require_zero_failures") is not True
        or marker.get("sample_count") != 1
        or marker.get("expected_condition_sample_count") != conditions
        or marker.get("successful_condition_sample_count") != conditions
        or marker.get("failed_condition_sample_count") != 0
        or marker.get("smoke_repeat_check_requested") is not True
        or marker.get("smoke_repeat_pass") is not True
    ):
        raise ValueError("One-row/six-condition smoke is not a clean deterministic PASS")
    seconds_per_prediction = marker.get("max_prediction_seconds")
    model_load_seconds = marker.get("model_load_seconds")
    if isinstance(seconds_per_prediction, bool) or not isinstance(
        seconds_per_prediction, (int, float)
    ):
        raise ValueError("Smoke marker has no valid prediction timing")
    if isinstance(model_load_seconds, bool) or not isinstance(
        model_load_seconds, (int, float)
    ):
        raise ValueError("Smoke marker has no valid model-load timing")

    full_hours = projected_wall_hours(
        rows=full_rows,
        conditions=conditions,
        shards=shards,
        concurrent_gpus=concurrent_gpus,
        seconds_per_prediction=float(seconds_per_prediction),
        model_load_seconds=float(model_load_seconds),
        safety_factor=safety_factor,
    )
    fallback_hours = projected_wall_hours(
        rows=fallback_rows,
        conditions=conditions,
        shards=shards,
        concurrent_gpus=concurrent_gpus,
        seconds_per_prediction=float(seconds_per_prediction),
        model_load_seconds=float(model_load_seconds),
        safety_factor=safety_factor,
    )
    if full_hours <= maximum_wall_hours:
        choice = "full"
        rows = full_rows
        reason = "833-row projection is within the frozen 28-hour G1 budget"
    elif fallback_hours <= maximum_wall_hours:
        choice = "fallback"
        rows = fallback_rows
        reason = (
            "833-row projection exceeds 28 hours; frozen 176-row fallback "
            "is within budget"
        )
    else:
        choice = "blocked"
        rows = 0
        reason = "Both 833-row full and frozen 176-row fallback exceed 28 hours"

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if choice != "blocked" else "BLOCKED",
        "choice": choice,
        "selected_rows": rows,
        "full_rows": full_rows,
        "fallback_rows": fallback_rows,
        "conditions": conditions,
        "shards": shards,
        "concurrent_gpus": concurrent_gpus,
        "all_unfinished_experiments_target_hours": 48.0,
        "other_experiments_reserved_gpu_hours": {
            "resolution_upper_bound": 14.0,
            "frame20": 2.0,
            "b300_probes": 2.0,
            "total": 18.0,
        },
        "non_gpu_and_external_execution_buffer_hours": 2.0,
        "maximum_projected_wall_hours": maximum_wall_hours,
        "safety_factor": safety_factor,
        "observed_max_prediction_seconds": float(seconds_per_prediction),
        "observed_model_load_seconds": float(model_load_seconds),
        "projected_full_two_gpu_wall_hours": full_hours,
        "projected_fallback_two_gpu_wall_hours": fallback_hours,
        "smoke_completion_sha256": marker_hash,
        "selection_rule": (
            "Use 833 full unless its four-shard/two-concurrent-GPU projection "
            "exceeds 28 hours; "
            "only then permit the already frozen 176-row fallback"
        ),
        "queue_wait_treatment": (
            "reported separately and excluded from measured GPU execution projection"
        ),
        "reason": reason,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-marker", type=Path, required=True)
    parser.add_argument("--expected-smoke-marker-sha256", required=True)
    parser.add_argument("--maximum-wall-hours", type=float, default=28.0)
    parser.add_argument("--safety-factor", type=float, default=1.35)
    parser.add_argument("--full-rows", type=int, default=833)
    parser.add_argument("--fallback-rows", type=int, default=176)
    parser.add_argument("--conditions", type=int, default=6)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--concurrent-gpus", type=int, default=2)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    payload = decide(
        args.smoke_marker,
        expected_smoke_marker_sha256=args.expected_smoke_marker_sha256,
        maximum_wall_hours=args.maximum_wall_hours,
        safety_factor=args.safety_factor,
        full_rows=args.full_rows,
        fallback_rows=args.fallback_rows,
        conditions=args.conditions,
        shards=args.shards,
        concurrent_gpus=args.concurrent_gpus,
    )
    output_hash = write_json_exclusive(
        args.output, payload, args.allowed_write_root
    )
    print(output_hash)
    return 0 if payload["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
