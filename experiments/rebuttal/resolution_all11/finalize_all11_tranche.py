#!/usr/bin/env python3
"""Second-pass re-authentication of inputs, shards, and merged outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from all11_common import (
    ContractError,
    canonical_json_sha256,
    load_config,
    load_json_object,
    read_csv_rows,
    require_sha256,
    sha256_file,
    validate_inventory_completion,
    write_json_exclusive,
)
from merge_all11_scores import (
    ALL_METRIC_FIELDS,
    CELL_SUMMARY_FIELDS,
    DELTA_FIELDS,
    RANK_STABILITY_FIELDS,
    TASK_LEDGER_FIELDS,
    _cell_summaries,
    _grid_deltas,
    _rank_stability,
    _validate_task,
)
from prepare_all11_inventory import ASSET_FIELDS


EXPECTED_MERGE_ARTIFACT_ROWS = {
    "all_metrics.csv": 16170,
    "cell_summary.csv": 66,
    "grid_deltas_vs_832.csv": 88,
    "rank_stability_vs_832.csv": 24,
    "task_completion_ledger.csv": 264,
}
EXPECTED_TEMPLATE_FILES = {
    "README.md",
    "all11_common.py",
    "all11_resolution_config.frozen.json",
    "finalize_all11_task.py",
    "finalize_all11_tranche.py",
    "merge_all11_scores.py",
    "merge_finalize_all11_cpu.sbatch",
    "prepare_all11_cpu.sbatch",
    "prepare_all11_inventory.py",
    "record_all11_failure.py",
    "run_all11_score_task.py",
    "score_all11_cpu_array.sbatch",
    "submit_all11.sh",
    "test_all11_tranche.py",
    "verify_all11_contract.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--template-root", type=Path, required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    parser.add_argument("--scores-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--submission-journal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _verify_template_snapshot(template_root: Path) -> dict[str, str]:
    checksum_path = template_root / "TEMPLATE_SHA256SUMS"
    if not checksum_path.is_file():
        raise ContractError(
            f"template snapshot lacks TEMPLATE_SHA256SUMS: {template_root}"
        )
    hashes: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        checksum_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ContractError(
                f"invalid template checksum line {line_number}: {raw_line!r}"
            )
        digest, relative = parts
        if relative.startswith("*"):
            relative = relative[1:]
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ContractError(
                f"unsafe template checksum path at line {line_number}: {relative}"
            )
        if relative in hashes:
            raise ContractError(f"duplicate template checksum path: {relative}")
        if (template_root / path).is_symlink():
            raise ContractError(f"template file must not be a symlink: {relative}")
        require_sha256(
            template_root / path, digest, f"template file {relative}"
        )
        hashes[relative] = digest
    if set(hashes) != EXPECTED_TEMPLATE_FILES:
        raise ContractError(
            f"template checksum file set differs: "
            f"missing={sorted(EXPECTED_TEMPLATE_FILES - set(hashes))}, "
            f"extra={sorted(set(hashes) - EXPECTED_TEMPLATE_FILES)}"
        )
    return hashes


def _verify_frozen_assets(
    prepare_dir: Path, inventory: dict[str, Any]
) -> tuple[int, str]:
    inventory_path = prepare_dir / "asset_inventory.csv"
    fields, rows = read_csv_rows(inventory_path)
    if tuple(fields) != ASSET_FIELDS:
        raise ContractError("asset-inventory schema differs")
    if len(rows) != int(inventory["asset_inventory_rows"]):
        raise ContractError(
            f"asset-inventory row count differs: "
            f"expected={inventory['asset_inventory_rows']}, observed={len(rows)}"
        )
    identities: set[tuple[str, str, str, str, str]] = set()
    verified_records: list[dict[str, Any]] = []
    for row in rows:
        identity = (
            row["branch"],
            row["asset_kind"],
            row["method"],
            row["variant"],
            row["sample_view_id"],
        )
        if identity in identities:
            raise ContractError(f"duplicate asset-inventory identity: {identity}")
        identities.add(identity)
        if row["selected"] not in {"true", "false"}:
            raise ContractError(f"invalid selected flag for asset {identity}")
        path = Path(row["path"])
        try:
            expected_size = int(row["size_bytes"])
        except ValueError as exc:
            raise ContractError(f"invalid asset size for {identity}") from exc
        if expected_size <= 0 or not path.is_file():
            raise ContractError(f"frozen asset missing or empty: {path}")
        if path.stat().st_size != expected_size:
            raise ContractError(f"frozen asset size changed: {path}")
        require_sha256(path, row["sha256"], f"frozen asset {identity}")
        verified_records.append(
            {
                "identity": identity,
                "path": str(path.resolve()),
                "size_bytes": expected_size,
                "sha256": row["sha256"],
            }
        )
    return len(rows), canonical_json_sha256(verified_records)


def _verify_merge(
    config: dict[str, Any],
    expected_config_sha256: str,
    inventory: dict[str, Any],
    merged_dir: Path,
    expected_rows_by_name: dict[str, tuple[tuple[str, ...], list[dict[str, Any]]]],
) -> tuple[dict[str, Any], dict[str, str]]:
    completion_path = merged_dir / "MERGE_COMPLETION.json"
    completion = load_json_object(completion_path, "merge completion")
    required = {
        "schema_version",
        "status",
        "experiment_id",
        "config_sha256",
        "task_plan_sha256",
        "task_count",
        "all_metrics_rows",
        "cell_summary_rows",
        "grid_delta_rows",
        "rank_stability_rows",
        "artifacts",
        "task_completion_set_sha256",
        "runtime_signature",
        "runtime_signature_sha256",
        "started_unix",
        "completed_unix",
        "elapsed_seconds",
    }
    missing = sorted(required - set(completion))
    if missing:
        raise ContractError(f"merge completion lacks keys: {missing}")
    if (
        completion["schema_version"]
        != "stereogenbench-resolution-all11-merge-v1"
        or completion["status"] != "complete"
        or completion["experiment_id"] != config["experiment_id"]
        or completion["config_sha256"] != expected_config_sha256
        or completion["task_plan_sha256"] != inventory["task_plan_sha256"]
        or int(completion["task_count"]) != int(config["expected_task_count"])
        or int(completion["all_metrics_rows"])
        != int(config["expected_merged_rows"])
        or int(completion["cell_summary_rows"]) != 66
        or int(completion["grid_delta_rows"]) != 88
        or int(completion["rank_stability_rows"]) != 24
        or completion["runtime_signature"] != inventory["runtime_signature"]
        or completion["runtime_signature_sha256"]
        != canonical_json_sha256(inventory["runtime_signature"])
    ):
        raise ContractError("merge completion differs from the frozen contract")
    started = float(completion["started_unix"])
    completed = float(completion["completed_unix"])
    elapsed = float(completion["elapsed_seconds"])
    if (
        not all(math.isfinite(value) for value in (started, completed, elapsed))
        or completed < started
        or elapsed < 0
        or abs((completed - started) - elapsed) > 1e-6
    ):
        raise ContractError("merge timing record is invalid")
    artifacts = completion["artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) != set(
        EXPECTED_MERGE_ARTIFACT_ROWS
    ):
        raise ContractError("merge artifact set differs")
    verified_hashes: dict[str, str] = {}
    for name, expected_rows in EXPECTED_MERGE_ARTIFACT_ROWS.items():
        path = merged_dir / name
        digest = require_sha256(path, str(artifacts[name]), f"merge artifact {name}")
        fields, rows = read_csv_rows(path)
        if len(rows) != expected_rows:
            raise ContractError(
                f"merge artifact row count differs for {name}: "
                f"expected={expected_rows}, observed={len(rows)}"
            )
        expected_fields, expected_content = expected_rows_by_name[name]
        if tuple(fields) != expected_fields:
            raise ContractError(
                f"merge artifact schema differs for {name}: "
                f"expected={expected_fields}, observed={tuple(fields)}"
            )
        normalized_expected = [
            {field: str(row.get(field, "")) for field in expected_fields}
            for row in expected_content
        ]
        if rows != normalized_expected:
            raise ContractError(
                f"merge artifact content differs from independently "
                f"revalidated shards: {name}"
            )
        verified_hashes[name] = digest
    verified_hashes["MERGE_COMPLETION.json"] = sha256_file(completion_path)
    return completion, verified_hashes


def _verify_submission_journal(path: Path) -> tuple[str, list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None:
                raise ContractError("submission journal has no header")
            fields = list(reader.fieldnames)
            rows = [dict(row) for row in reader]
    except OSError as exc:
        raise ContractError(f"cannot read submission journal {path}: {exc}") from exc
    expected_fields = ("stage", "job_id", "dependency", "submitted_utc")
    if tuple(fields) != expected_fields:
        raise ContractError(
            f"submission-journal schema mismatch: expected={expected_fields}, "
            f"observed={tuple(fields)}"
        )
    if [row["stage"] for row in rows] != [
        "prepare",
        "score_array",
        "merge_finalize",
    ]:
        raise ContractError("submission-journal stage sequence differs")
    if any(not row["job_id"].isdigit() for row in rows):
        raise ContractError("submission journal contains a nonnumeric job ID")
    if rows[0]["dependency"] != "-":
        raise ContractError("prepare job unexpectedly has a dependency")
    if rows[1]["dependency"] != f"afterok:{rows[0]['job_id']}":
        raise ContractError("score-array dependency differs")
    if rows[2]["dependency"] != f"afterany:{rows[1]['job_id']}":
        raise ContractError("merge/finalizer dependency differs")
    if any(not row["submitted_utc"].endswith("Z") for row in rows):
        raise ContractError("submission journal lacks UTC timestamps")
    submitted_times: list[datetime] = []
    try:
        for row in rows:
            parsed = datetime.fromisoformat(
                row["submitted_utc"].removesuffix("Z") + "+00:00"
            )
            if parsed.utcoffset() is None:
                raise ValueError("timestamp is timezone-naive")
            submitted_times.append(parsed)
    except ValueError as exc:
        raise ContractError("submission journal has an invalid UTC timestamp") from exc
    if submitted_times != sorted(submitted_times):
        raise ContractError("submission journal timestamps are not ordered")
    if len({row["job_id"] for row in rows}) != len(rows):
        raise ContractError("submission journal reuses a job ID")
    return sha256_file(path), rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    if args.output.exists() or args.output.is_symlink():
        raise ContractError(f"refusing to overwrite final completion: {args.output}")
    config = load_config(args.config, args.expected_config_sha256)
    allowed_root = Path(config["server"]["allowed_run_root"]).resolve()
    output_path = args.output.resolve()
    if output_path == allowed_root or allowed_root not in output_path.parents:
        raise ContractError(
            f"final completion is outside the allowed run root: {output_path}"
        )
    require_sha256(
        Path(config["server"]["evaluator"]["path"]),
        str(config["server"]["evaluator"]["sha256"]),
        "frozen evaluator at finalization",
    )
    template_hashes = _verify_template_snapshot(args.template_root)
    if (
        template_hashes["all11_resolution_config.frozen.json"]
        != args.expected_config_sha256
    ):
        raise ContractError("template snapshot config hash differs from invocation")
    inventory, tasks = validate_inventory_completion(
        config, args.expected_config_sha256, args.prepare_dir
    )
    submission_sha, submission_rows = _verify_submission_journal(
        args.submission_journal
    )

    task_completion_records: list[dict[str, Any]] = []
    independently_validated_rows: list[dict[str, Any]] = []
    independently_validated_ledger: list[dict[str, Any]] = []
    total_rows = 0
    for task in tasks:
        task_dir = (
            args.scores_dir
            / "tasks"
            / f"task_{int(task['task_id']):06d}"
        )
        rows, ledger = _validate_task(
            config,
            args.expected_config_sha256,
            inventory,
            task,
            task_dir,
        )
        total_rows += len(rows)
        independently_validated_rows.extend(rows)
        independently_validated_ledger.append(ledger)
        task_completion_records.append(
            {
                "task_id": ledger["task_id"],
                "task_completion_sha256": ledger[
                    "task_completion_sha256"
                ],
            }
        )
    if total_rows != int(config["expected_merged_rows"]):
        raise ContractError(
            f"independent task recount differs: expected="
            f"{config['expected_merged_rows']}, observed={total_rows}"
        )
    independently_validated_rows.sort(
        key=lambda row: (
            row["branch"],
            row["grid_id"],
            row["method"],
            row["sample_view_id"],
        )
    )
    summaries, _ = _cell_summaries(independently_validated_rows)
    deltas = _grid_deltas(independently_validated_rows)
    rank_stability = _rank_stability(summaries)
    expected_merge_content = {
        "all_metrics.csv": (ALL_METRIC_FIELDS, independently_validated_rows),
        "cell_summary.csv": (CELL_SUMMARY_FIELDS, summaries),
        "grid_deltas_vs_832.csv": (DELTA_FIELDS, deltas),
        "rank_stability_vs_832.csv": (
            RANK_STABILITY_FIELDS,
            rank_stability,
        ),
        "task_completion_ledger.csv": (
            TASK_LEDGER_FIELDS,
            independently_validated_ledger,
        ),
    }

    merge_completion, merge_hashes = _verify_merge(
        config,
        args.expected_config_sha256,
        inventory,
        args.merged_dir,
        expected_merge_content,
    )
    task_set_hash = canonical_json_sha256(task_completion_records)
    if task_set_hash != merge_completion["task_completion_set_sha256"]:
        raise ContractError(
            "independent task-completion set differs from merge completion"
        )
    asset_rows, asset_verification_sha = _verify_frozen_assets(
        args.prepare_dir, inventory
    )
    completed = time.time()
    completion = {
        "schema_version": "stereogenbench-resolution-all11-final-v1",
        "status": "complete",
        "experiment_id": config["experiment_id"],
        "config_sha256": args.expected_config_sha256,
        "template_snapshot_sha256": sha256_file(
            args.template_root / "TEMPLATE_SHA256SUMS"
        ),
        "inventory_completion_sha256": sha256_file(
            args.prepare_dir / "INVENTORY_COMPLETION.json"
        ),
        "asset_inventory_sha256": inventory["asset_inventory_sha256"],
        "asset_inventory_rows_reverified": asset_rows,
        "asset_reverification_set_sha256": asset_verification_sha,
        "task_plan_sha256": inventory["task_plan_sha256"],
        "task_count_reverified": len(tasks),
        "metric_rows_reverified": total_rows,
        "task_completion_set_sha256": task_set_hash,
        "runtime_signature": inventory["runtime_signature"],
        "runtime_signature_sha256": canonical_json_sha256(
            inventory["runtime_signature"]
        ),
        "submission_journal_sha256": submission_sha,
        "submission_job_ids": {
            row["stage"]: row["job_id"] for row in submission_rows
        },
        "merge_artifacts": merge_hashes,
        "started_unix": started,
        "completed_unix": completed,
        "elapsed_seconds": completed - started,
        "requested_gpu_count": 0,
    }
    write_json_exclusive(args.output, completion)
    return completion


def main() -> int:
    args = parse_args()
    print(json.dumps(run(args), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
