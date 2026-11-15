#!/usr/bin/env python3
"""Collect one complete hash-verified Stage B full array into canonical cells."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from get_resolution_method_task_spec import load_task
from mark_resolution_method_task_complete import MARKER_SCHEMA
from prepare_resolution_method_execution import (
    BASE_SEEDS,
    METHODS,
    VARIANTS,
    file_sha256,
    require_within,
)


COLLECTION_SCHEMA = "stereogenbench-resolution-method-collection-v1"


def _select_attempt(
    task_root: Path,
    array_job_id: str,
    task: dict[str, object],
    run_root: Path,
) -> tuple[Path, dict[str, Any]]:
    candidates: list[tuple[int, Path, dict[str, Any]]] = []
    pattern = re.compile(rf"^attempt_{re.escape(array_job_id)}_([0-9]+)$")
    if task_root.is_dir():
        for path in task_root.iterdir():
            match = pattern.fullmatch(path.name)
            if not match or not path.is_dir():
                continue
            marker_path = path / "status" / "task_complete.json"
            if not marker_path.is_file():
                continue
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("schema_version") != MARKER_SCHEMA:
                continue
            if marker.get("status") != "complete":
                continue
            required_matches = {
                "task_id": task["task_id"],
                "method": task["method"],
                "variant": task["variant"],
                "base_seed": task["base_seed"],
                "shard_index": task["shard_index"],
                "sample_count": task["sample_count"],
                "plan_sha256": task["plan_sha256"],
                "selection_sha256": task["selection_sha256"],
                "seed_map_sha256": task["seed_map_sha256"],
            }
            if any(marker.get(key) != value for key, value in required_matches.items()):
                continue
            files = marker.get("files")
            if not isinstance(files, dict) or len(files) != int(task["sample_count"]):
                continue
            valid = True
            for sample_id, record in files.items():
                if not isinstance(record, dict):
                    valid = False
                    break
                prediction = require_within(
                    Path(str(record.get("prediction", ""))),
                    run_root,
                    "prediction",
                )
                provenance = require_within(
                    Path(str(record.get("provenance", ""))),
                    run_root,
                    "provenance",
                )
                if (
                    not prediction.is_file()
                    or not provenance.is_file()
                    or file_sha256(prediction)
                    != record.get("prediction_sha256")
                    or file_sha256(provenance)
                    != record.get("provenance_sha256")
                ):
                    valid = False
                    break
                if prediction.stem != sample_id or provenance.stem != sample_id:
                    valid = False
                    break
            if valid:
                candidates.append((int(match.group(1)), path, marker))
    if not candidates:
        raise ValueError(f"no valid attempt for full task {task['task_id']}")
    candidates.sort(key=lambda row: row[0])
    _, path, marker = candidates[-1]
    return path, marker


def _verify_existing(
    output_root: Path, plan_sha256: str, array_job_id: str
) -> dict[str, Any]:
    summary_path = output_root / "collection_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("schema_version") != COLLECTION_SCHEMA
        or summary.get("status") != "complete"
        or summary.get("plan_sha256") != plan_sha256
        or summary.get("array_job_id") != array_job_id
    ):
        raise ValueError("existing collection does not match this invocation")
    cells = summary.get("cells")
    if not isinstance(cells, dict):
        raise ValueError("existing collection cell ledger is missing")
    for cell in cells.values():
        if not isinstance(cell, dict):
            raise ValueError("invalid existing cell")
        files = cell.get("files")
        if not isinstance(files, dict):
            raise ValueError("invalid existing file ledger")
        for sample_id, record in files.items():
            base = Path(str(cell["root"]))
            prediction = base / "predictions" / f"{sample_id}.png"
            provenance = base / "provenance" / f"{sample_id}.json"
            if (
                file_sha256(prediction) != record["prediction_sha256"]
                or file_sha256(provenance) != record["provenance_sha256"]
            ):
                raise ValueError("existing canonical file hash mismatch")
    return summary


def collect(args: argparse.Namespace) -> dict[str, Any]:
    if re.fullmatch(r"[1-9][0-9]*", args.array_job_id) is None:
        raise ValueError("array job ID must be a positive integer")
    allowed = args.allowed_write_root.resolve()
    run = require_within(args.run_root, allowed, "run root")
    output = require_within(args.output_root, run, "canonical root")
    plan_hash = file_sha256(args.plan.resolve())
    if plan_hash.lower() != args.expected_plan_sha256.lower():
        raise ValueError("plan SHA-256 mismatch")
    if output.exists():
        return _verify_existing(output, plan_hash, args.array_job_id)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    manifest_path = Path(str(plan["inputs"]["manifest"]))
    import csv

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_ids = [row["sample_id"].strip() for row in csv.DictReader(stream)]
    tasks: list[dict[str, object]] = []
    attempts: dict[int, tuple[Path, dict[str, Any]]] = {}
    records: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {
        (method, variant, seed): {}
        for method in METHODS
        for variant in VARIANTS
        for seed in BASE_SEEDS
    }
    count = int(plan["phases"]["full"]["task_count"])
    for task_id in range(count):
        task = load_task(
            plan_path=args.plan,
            expected_plan_sha256=args.expected_plan_sha256,
            phase="full",
            task_id=task_id,
            run_root=run,
            allowed_write_root=allowed,
        )
        tasks.append(task)
        attempt = _select_attempt(
            run / "03_full" / f"task_{task_id}",
            args.array_job_id,
            task,
            run,
        )
        attempts[task_id] = attempt
        key = (
            str(task["method"]),
            str(task["variant"]),
            int(task["base_seed"]),
        )
        for sample_id, record in attempt[1]["files"].items():
            if sample_id in records[key]:
                raise ValueError(f"duplicate canonical sample in {key}: {sample_id}")
            records[key][sample_id] = record
    for key, cell_records in records.items():
        if set(cell_records) != set(manifest_ids):
            raise ValueError(f"canonical coverage mismatch for {key}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent)
    )
    try:
        cells: dict[str, Any] = {}
        for (method, variant, seed), cell_records in records.items():
            relative = Path(method) / variant / f"base_seed_{seed}"
            cell_root = staging / relative
            prediction_root = cell_root / "predictions"
            provenance_root = cell_root / "provenance"
            prediction_root.mkdir(parents=True)
            provenance_root.mkdir(parents=True)
            ledger: dict[str, Any] = {}
            for sample_id in manifest_ids:
                record = cell_records[sample_id]
                prediction = prediction_root / f"{sample_id}.png"
                provenance = provenance_root / f"{sample_id}.json"
                os.link(Path(record["prediction"]), prediction)
                os.link(Path(record["provenance"]), provenance)
                if (
                    file_sha256(prediction) != record["prediction_sha256"]
                    or file_sha256(provenance)
                    != record["provenance_sha256"]
                ):
                    raise ValueError(f"hardlink verification failed: {sample_id}")
                ledger[sample_id] = {
                    "seed": record["seed"],
                    "prediction_sha256": record["prediction_sha256"],
                    "provenance_sha256": record["provenance_sha256"],
                }
            cell_id = f"{method}/{variant}/base_seed_{seed}"
            cells[cell_id] = {
                "method": method,
                "variant": variant,
                "base_seed": seed,
                "sample_count": len(ledger),
                "root": str(output / relative),
                "files": ledger,
            }
        summary = {
            "schema_version": COLLECTION_SCHEMA,
            "status": "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "plan": str(args.plan.resolve()),
            "plan_sha256": plan_hash,
            "array_job_id": args.array_job_id,
            "manifest": str(manifest_path),
            "manifest_sha256": plan["inputs"]["manifest_sha256"],
            "selected_attempts": {
                str(task_id): {
                    "path": str(attempts[task_id][0]),
                    "marker_sha256": file_sha256(
                        attempts[task_id][0] / "status" / "task_complete.json"
                    ),
                }
                for task_id in range(count)
            },
            "cells": cells,
        }
        (staging / "collection_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.rename(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--array-job-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main() -> None:
    print(json.dumps(collect(build_parser().parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
