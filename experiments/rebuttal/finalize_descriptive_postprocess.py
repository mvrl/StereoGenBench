#!/usr/bin/env python3
"""Fail-closed completion marker for descriptive PAIR postprocessing."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from get_main_task_spec import file_sha256, require_within


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def atomic_exclusive_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--collection-summary", type=Path, required=True)
    parser.add_argument("--scorer-summary", type=Path, action="append", required=True)
    parser.add_argument("--merge-summary", type=Path, required=True)
    parser.add_argument("--analysis-json", type=Path, action="append", required=True)
    parser.add_argument("--analysis-md", type=Path, action="append", required=True)
    parser.add_argument("--main-array-job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_root = require_within(
        args.run_root, args.allowed_write_root.resolve(), "run root"
    )
    decision = require_within(args.decision, run_root, "decision")
    collection_path = require_within(
        args.collection_summary, run_root, "collection summary"
    )
    merge_path = require_within(args.merge_summary, run_root, "merge summary")
    output = require_within(args.output, run_root, "completion marker")
    scorer_paths = [
        require_within(path, run_root, "scorer summary")
        for path in args.scorer_summary
    ]
    analysis_json_paths = [
        require_within(path, run_root, "analysis JSON")
        for path in args.analysis_json
    ]
    analysis_md_paths = [
        require_within(path, run_root, "analysis Markdown")
        for path in args.analysis_md
    ]
    if len(scorer_paths) != 2:
        raise ValueError("Exactly two scorer summaries are required")
    if len(analysis_json_paths) != 2 or len(analysis_md_paths) != 2:
        raise ValueError("Exactly two analysis JSON/Markdown pairs are required")

    decision_hash = file_sha256(decision)
    collection = load_object(collection_path)
    if (
        collection.get("status") != "complete"
        or collection.get("decision_sha256") != decision_hash
        or collection.get("main_array_job_id") != args.main_array_job_id
        or collection.get("analysis_scope") != "descriptive_only"
        or collection.get("claim_validation_status")
        != "pending_author_scientific_configuration"
    ):
        raise ValueError("Collection summary identity/status mismatch")
    manifest_hash = str(collection["manifest_sha256"])
    expected_count = sum(
        int(task["sample_count"])
        for task in load_object(decision)["shards"].values()
        if task["method"] == "GenStereo"
    )

    methods: set[str] = set()
    artifacts: dict[str, str] = {}
    for path in scorer_paths:
        summary = load_object(path)
        method = str(summary.get("method", ""))
        if (
            summary.get("status") != "complete"
            or summary.get("manifest_sha256") != manifest_hash
            or summary.get("metrics") != ["psnr", "ssim"]
            or summary.get("score_width") != 832
            or summary.get("score_height") != 480
            or summary.get("expected_sample_count") != expected_count
            or summary.get("scored_sample_count") != expected_count
            or summary.get("failure_count") != 0
            or method not in {"GenStereo", "ZeroStereo"}
        ):
            raise ValueError(f"Invalid scorer summary: {path}")
        methods.add(method)
        output_csv = require_within(
            Path(str(summary["output_csv"])), run_root, "scorer output"
        )
        failure_csv = require_within(
            Path(str(summary["failure_csv"])), run_root, "failure ledger"
        )
        if (
            file_sha256(output_csv) != summary.get("output_csv_sha256")
            or file_sha256(failure_csv) != summary.get("failure_csv_sha256")
        ):
            raise ValueError(f"Scorer artifact hash mismatch: {path}")
        artifacts[str(path)] = file_sha256(path)
        artifacts[str(output_csv)] = file_sha256(output_csv)
        artifacts[str(failure_csv)] = file_sha256(failure_csv)
    if methods != {"GenStereo", "ZeroStereo"}:
        raise ValueError("Scorer methods are not exactly the expected pair")

    merge = load_object(merge_path)
    merge_output = require_within(
        Path(str(merge["output"]["path"])), run_root, "merged CSV"
    )
    merge_manifest = merge.get("provenance", {}).get(
        "expected_manifest", {}
    )
    merge_accounting = merge.get("accounting", {})
    if (
        merge.get("schema_version") != "stereogenbench-paired-metric-merge-v1"
        or merge.get("status") != "complete"
        or merge_manifest.get("sha256") != manifest_hash
        or merge_accounting.get("n_expected") != expected_count
        or merge_accounting.get("n_success_per_method") != expected_count
        or merge_accounting.get("n_failure_per_method") != 0
        or merge_accounting.get("n_output_rows") != 2 * expected_count
        or file_sha256(merge_output) != merge["output"].get("sha256")
    ):
        raise ValueError("Merged metric artifact mismatch")
    artifacts[str(collection_path)] = file_sha256(collection_path)
    artifacts[str(merge_path)] = file_sha256(merge_path)
    artifacts[str(merge_output)] = file_sha256(merge_output)
    for path in [*analysis_json_paths, *analysis_md_paths]:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing/empty analysis artifact: {path}")
        artifacts[str(path)] = file_sha256(path)

    payload = {
        "schema_version": "stereogenbench-descriptive-postprocess-complete-v1",
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "main_array_job_id": args.main_array_job_id,
        "decision_sha256": decision_hash,
        "manifest_sha256": manifest_hash,
        "sample_count_per_method": expected_count,
        "metrics": ["psnr", "ssim"],
        "score_resolution": [832, 480],
        "analysis_scope": "descriptive_only",
        "claim_validation_status": "pending_author_scientific_configuration",
        "artifacts": dict(sorted(artifacts.items())),
    }
    if output.exists():
        existing = load_object(output)
        for key, value in payload.items():
            if key != "completed_at_utc" and existing.get(key) != value:
                raise ValueError(f"Existing completion marker mismatch: {key}")
    else:
        atomic_exclusive_json(output, payload)
    print(file_sha256(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
