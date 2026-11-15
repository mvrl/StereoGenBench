#!/usr/bin/env python3
"""Fail-closed completion marker for one resolution-method array task."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from get_resolution_method_task_spec import load_task
from prepare_resolution_method_execution import file_sha256, require_within


MARKER_SCHEMA = "stereogenbench-resolution-method-task-complete-v1"


def mark(args: argparse.Namespace) -> dict[str, Any]:
    allowed = args.allowed_write_root.resolve()
    run = require_within(args.run_root, allowed, "run root")
    output = require_within(args.output, run, "completion marker")
    status_path = require_within(args.method_status, run, "method status")
    prediction_root = require_within(
        args.prediction_root, run, "prediction root"
    )
    provenance_root = require_within(
        args.provenance_root, run, "provenance root"
    )
    if output.exists():
        raise FileExistsError(output)
    task = load_task(
        plan_path=args.plan,
        expected_plan_sha256=args.expected_plan_sha256,
        phase=args.phase,
        task_id=args.task_id,
        run_root=run,
        allowed_write_root=allowed,
    )
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        raise ValueError("method status is not complete")
    results = status.get("results")
    if not isinstance(results, list):
        raise ValueError("method status results are missing")
    if int(status.get("failure_count", -1)) != 0:
        raise ValueError("method status records failures")
    if int(status.get("success_count", -1)) != int(task["sample_count"]):
        raise ValueError("method success count mismatch")

    import csv

    with Path(str(task["seed_map"])).open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        seed_rows = list(csv.DictReader(stream))
    expected_seeds = {
        row["sample_id"].strip(): int(row["seed"]) for row in seed_rows
    }
    by_id: dict[str, dict[str, Any]] = {}
    for result in results:
        if not isinstance(result, dict):
            raise ValueError("invalid result record")
        sample_id = str(result.get("sample_id", "")).strip()
        if sample_id in by_id:
            raise ValueError(f"duplicate result: {sample_id}")
        if sample_id not in expected_seeds:
            raise ValueError(f"unexpected result: {sample_id}")
        if int(result.get("sample_seed", -1)) != expected_seeds[sample_id]:
            raise ValueError(f"result seed mismatch: {sample_id}")
        by_id[sample_id] = result
    if set(by_id) != set(expected_seeds):
        raise ValueError("result sample set mismatch")

    files: dict[str, dict[str, Any]] = {}
    for sample_id, seed in expected_seeds.items():
        prediction = require_within(
            prediction_root / f"{sample_id}.png", run, "prediction"
        )
        provenance = require_within(
            provenance_root / f"{sample_id}.json", run, "provenance"
        )
        prediction_hash = file_sha256(prediction)
        provenance_hash = file_sha256(provenance)
        provenance_payload = json.loads(provenance.read_text(encoding="utf-8"))
        if provenance_payload.get("sample_id") != sample_id:
            raise ValueError(f"provenance sample mismatch: {sample_id}")
        if int(provenance_payload.get("sample_seed", -1)) != seed:
            raise ValueError(f"provenance seed mismatch: {sample_id}")
        result_prediction = by_id[sample_id].get("prediction")
        if not isinstance(result_prediction, dict):
            raise ValueError(f"result prediction ledger missing: {sample_id}")
        if result_prediction.get("sha256") != prediction_hash:
            raise ValueError(f"prediction hash mismatch: {sample_id}")
        if Path(str(result_prediction.get("path", ""))).resolve() != prediction:
            raise ValueError(f"prediction path mismatch: {sample_id}")
        files[sample_id] = {
            "seed": seed,
            "prediction": str(prediction),
            "prediction_sha256": prediction_hash,
            "provenance": str(provenance),
            "provenance_sha256": provenance_hash,
        }
    marker = {
        "schema_version": MARKER_SCHEMA,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": args.phase,
        "task_id": args.task_id,
        "method": task["method"],
        "variant": task["variant"],
        "base_seed": task["base_seed"],
        "shard_index": task["shard_index"],
        "sample_count": task["sample_count"],
        "plan_sha256": task["plan_sha256"],
        "selection_sha256": task["selection_sha256"],
        "seed_map_sha256": task["seed_map_sha256"],
        "method_status": str(status_path),
        "method_status_sha256": file_sha256(status_path),
        "files": files,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    temporary.write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    return marker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--method-status", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--provenance-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    marker = mark(build_parser().parse_args())
    print(json.dumps(marker, sort_keys=True))


if __name__ == "__main__":
    main()
