#!/usr/bin/env python3
"""Fail closed unless one-sample method inference and scoring fully succeeded."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--expected-sample-id", required=True)
    parser.add_argument("--method-status", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--scorer-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    method_status = json.loads(args.method_status.read_text(encoding="utf-8"))
    scorer = json.loads(args.scorer_summary.read_text(encoding="utf-8"))
    metric_rows = csv_rows(args.metrics_csv)
    failure_rows = csv_rows(args.failure_csv)

    checks = {
        "method_status_complete": method_status.get("status") == "complete",
        "method_matches": method_status.get("method") == args.method,
        "method_success_count_one": method_status.get("success_count") == 1,
        "method_failure_count_zero": method_status.get("failure_count") == 0,
        "scorer_status_complete": scorer.get("status") == "complete",
        "scorer_expected_count_one": scorer.get("expected_sample_count") == 1,
        "scorer_scored_count_one": scorer.get("scored_sample_count") == 1,
        "scorer_failure_count_zero": scorer.get("failure_count") == 0,
        "metric_row_count_one": len(metric_rows) == 1,
        "failure_row_count_zero": len(failure_rows) == 0,
        "metric_sample_matches": (
            len(metric_rows) == 1
            and metric_rows[0].get("sample_id") == args.expected_sample_id
        ),
        "metric_method_matches": (
            len(metric_rows) == 1
            and metric_rows[0].get("method") == args.method
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    payload = {
        "schema_version": "stereogenbench-smoke-decision-v1",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "method": args.method,
        "expected_sample_id": args.expected_sample_id,
        "checks": checks,
        "artifacts": {
            "method_status_sha256": file_sha256(args.method_status),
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
        raise RuntimeError(f"Smoke validation failed: {checks}")
    print(file_sha256(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
