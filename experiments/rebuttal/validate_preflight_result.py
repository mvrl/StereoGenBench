#!/usr/bin/env python3
"""Validate a 10-sample preflight and summarize resource extrapolation inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def timing_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {
            "count": 0,
            "mean_seconds": None,
            "median_seconds": None,
            "min_seconds": None,
            "max_seconds": None,
        }
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Timing values must be finite and non-negative")
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": statistics.median(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--expected-count", type=int, default=10)
    parser.add_argument("--method-status", type=Path, required=True)
    parser.add_argument("--telemetry-json", type=Path)
    parser.add_argument("--runtime-environment", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--scorer-summary", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--task-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint-file-bytes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    method_status = json.loads(args.method_status.read_text(encoding="utf-8"))
    scorer = json.loads(args.scorer_summary.read_text(encoding="utf-8"))
    environment = json.loads(args.runtime_environment.read_text(encoding="utf-8"))
    metrics = csv_rows(args.metrics_csv)
    failures = csv_rows(args.failure_csv)

    if args.telemetry_json is not None:
        telemetry = json.loads(args.telemetry_json.read_text(encoding="utf-8"))
        successful_calls = [
            call
            for call in telemetry.get("inference_calls", [])
            if call.get("status") == "success"
        ]
        timings = [float(call["wall_seconds"]) for call in successful_calls]
        allocated = [
            int(call["peak_cuda_allocated_bytes"]) for call in successful_calls
        ]
        reserved = [
            int(call["peak_cuda_reserved_bytes"]) for call in successful_calls
        ]
    else:
        telemetry = None
        method_results = method_status.get("results", [])
        timings = [float(result["wall_seconds"]) for result in method_results]
        allocated = [
            int(result["peak_cuda_allocated_bytes"]) for result in method_results
        ]
        reserved = [
            int(result["peak_cuda_reserved_bytes"]) for result in method_results
        ]

    prediction_files = sorted(args.prediction_root.glob("*.png"))
    prediction_sizes = [path.stat().st_size for path in prediction_files]
    observed_batch_wall_seconds = method_status.get("batch_wall_seconds")
    explicit_model_load_seconds = method_status.get("model_load_seconds")
    if observed_batch_wall_seconds is not None:
        fixed_overhead_seconds = max(
            0.0,
            float(observed_batch_wall_seconds) - sum(timings),
        )
    elif explicit_model_load_seconds is not None:
        fixed_overhead_seconds = float(explicit_model_load_seconds)
    else:
        fixed_overhead_seconds = 0.0
    checks = {
        "method_complete": method_status.get("status") == "complete",
        "method_matches": method_status.get("method") == args.method,
        "method_success_count": (
            method_status.get("success_count") == args.expected_count
        ),
        "method_failure_count_zero": method_status.get("failure_count") == 0,
        "scorer_complete": scorer.get("status") == "complete",
        "scorer_expected_count": (
            scorer.get("expected_sample_count") == args.expected_count
        ),
        "scorer_scored_count": (
            scorer.get("scored_sample_count") == args.expected_count
        ),
        "scorer_failure_count_zero": scorer.get("failure_count") == 0,
        "metric_row_count": len(metrics) == args.expected_count,
        "failure_row_count_zero": len(failures) == 0,
        "prediction_count": len(prediction_files) == args.expected_count,
        "timing_count": len(timings) == args.expected_count,
        "no_recorded_oom": not any(
            "OutOfMemory" in str(item)
            for item in [
                *method_status.get("failures", []),
                *(telemetry.get("inference_calls", []) if telemetry else []),
            ]
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    disk = shutil.disk_usage(args.task_root)
    payload = {
        "schema_version": "stereogenbench-preflight-decision-v1",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "method": args.method,
        "expected_count": args.expected_count,
        "checks": checks,
        "resources": {
            "warmup_wall_seconds": timings[0] if timings else None,
            "steady_state": timing_summary(timings[1:]),
            "all_samples": timing_summary(timings),
            "model_load_seconds": explicit_model_load_seconds,
            "fixed_overhead_seconds": fixed_overhead_seconds,
            "observed_batch_wall_seconds": observed_batch_wall_seconds,
            "peak_cuda_allocated_bytes": max(allocated) if allocated else None,
            "peak_cuda_reserved_bytes": max(reserved) if reserved else None,
            "prediction_total_bytes": sum(prediction_sizes),
            "prediction_mean_bytes": (
                statistics.fmean(prediction_sizes) if prediction_sizes else None
            ),
            "task_root_bytes": directory_bytes(args.task_root),
            "cache_root_bytes": directory_bytes(args.cache_root),
            "checkpoint_file_bytes": args.checkpoint_file_bytes,
            "filesystem_free_bytes_after": disk.free,
            "gpu": environment.get("nvidia_smi"),
            "python_version": environment.get("python_version"),
            "torch_version": environment.get("torch_version"),
            "torch_cuda_version": environment.get("torch_cuda_version"),
            "quota": environment.get("quota"),
        },
        "artifacts": {
            "method_status_sha256": file_sha256(args.method_status),
            "telemetry_sha256": (
                file_sha256(args.telemetry_json)
                if args.telemetry_json is not None
                else None
            ),
            "runtime_environment_sha256": file_sha256(args.runtime_environment),
            "metrics_csv_sha256": file_sha256(args.metrics_csv),
            "failure_csv_sha256": file_sha256(args.failure_csv),
            "scorer_summary_sha256": file_sha256(args.scorer_summary),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if status != "PASS":
        raise RuntimeError(f"Preflight validation failed: {checks}")
    print(file_sha256(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
