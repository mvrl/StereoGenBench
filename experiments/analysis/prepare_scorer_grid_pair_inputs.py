#!/usr/bin/env python3
"""Create deterministic per-grid inputs for the existing Pair validator.

``EXP-RES-SCORER-01`` produces one six-cell raw CSV (two methods by three
grids).  The frozen Pair analyzer/validator operates on one two-method panel,
so this helper validates the Stage-A contract and then emits one exact
projection plus two method-specific failure ledgers for each scorer grid.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import validate_resolution_decision as resolution
from analysis_core import file_sha256


SCHEMA_VERSION = "stereogenbench-scorer-grid-pair-projections-v1"
TOOL_VERSION = "1.0.0"
FAILURE_FIELDS = ["sample_id", "stage", "error_type", "error"]


def _atomic_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _checked_hash(path: Path, expected: str, label: str) -> str:
    expected = expected.strip().lower()
    if len(expected) != 64 or any(
        character not in "0123456789abcdef" for character in expected
    ):
        raise ValueError(f"{label} expected SHA-256 is invalid")
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    input_csv = args.input_csv.expanduser().resolve()
    manifest_path = args.expected_manifest.expanduser().resolve()
    failure_path = args.failure_ledger.expanduser().resolve()
    config_path = args.config_json.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    for path in (input_csv, manifest_path, failure_path, config_path):
        if not path.is_file():
            raise ValueError(f"Required input is not a file: {path}")
    input_sha = _checked_hash(
        input_csv, args.expected_input_sha256, "raw metric CSV"
    )
    manifest_sha = _checked_hash(
        manifest_path, args.expected_manifest_sha256, "expected manifest"
    )
    failure_sha = _checked_hash(
        failure_path, args.expected_failure_sha256, "failure ledger"
    )
    config, config_sha = resolution._load_and_validate_config(
        config_path,
        expected_sha256=args.expected_config_sha256,
    )
    if config["study_scope"] != resolution.EVALUATOR_GRID_STUDY_SCOPE:
        raise ValueError("Pair projections require evaluator_grid_only Stage A")
    methods = config["ranking_methods"]
    if methods != ["GenStereo", "ZeroStereo"]:
        raise ValueError(
            "The frozen Pair projection requires method order "
            "['GenStereo', 'ZeroStereo']"
        )

    manifest = resolution._load_manifest(manifest_path)
    raw_rows = resolution._load_metric_rows(
        input_csv,
        metrics=config["metrics"],
        expected_cells=set(config["expected_cells"]),
        manifest=manifest,
    )
    provenance = resolution._validate_evaluator_grid_raw_provenance(
        input_csv,
        config=config,
        manifest=manifest,
    )
    success_keys = {
        (method, variant, sample_id)
        for (method, variant), samples in raw_rows.items()
        for sample_id in samples
    }
    failure_info = resolution._load_failure_ledger(
        failure_path,
        expected_cells=set(config["expected_cells"]),
        expected_ids=set(manifest),
        success_keys=success_keys,
    )

    with input_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        input_fields = list(reader.fieldnames or [])
        source_rows = list(reader)
    if not input_fields:
        raise ValueError("Raw metric CSV has no header")
    source_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for row_number, row in enumerate(source_rows, start=2):
        key = (
            row["method"].strip(),
            row["variant"].strip(),
            row["sample_id"].strip(),
        )
        if key in source_by_key:
            raise ValueError(f"Duplicate raw projection key at row {row_number}")
        source_by_key[key] = row

    manifest_order = list(manifest)
    projections = []
    for variant in sorted(resolution.SCORER_GRID_STAGE_A_VARIANTS):
        variant_root = output_root / variant
        paired_path = variant_root / "paired_metrics.csv"
        failure_paths = {
            method: variant_root / f"{method}.failures.csv"
            for method in methods
        }
        summary_path = variant_root / "projection.summary.json"
        outputs = [paired_path, summary_path, *failure_paths.values()]
        if not args.overwrite and any(path.exists() for path in outputs):
            raise FileExistsError(
                f"Projection output exists for {variant}; pass --overwrite"
            )

        paired_rows = [
            source_by_key[(method, variant, sample_id)]
            for sample_id in manifest_order
            for method in methods
            if (method, variant, sample_id) in source_by_key
        ]
        _atomic_csv(paired_path, input_fields, paired_rows)

        method_failure_hashes: dict[str, str] = {}
        method_failure_counts: dict[str, int] = {}
        for method in methods:
            rows = [
                {
                    "sample_id": sample_id,
                    **failure_info["records"][(method, variant, sample_id)],
                }
                for sample_id in manifest_order
                if (method, variant, sample_id) in failure_info["records"]
            ]
            _atomic_csv(failure_paths[method], FAILURE_FIELDS, rows)
            method_failure_hashes[method] = file_sha256(failure_paths[method])
            method_failure_counts[method] = len(rows)

        cell_counts = {
            method: len(raw_rows[(method, variant)]) for method in methods
        }
        summary = {
            "schema_version": SCHEMA_VERSION,
            "tool": {
                "name": Path(__file__).name,
                "version": TOOL_VERSION,
                "source_sha256": file_sha256(Path(__file__).resolve()),
            },
            "variant": variant,
            "grid": {
                "width": resolution.SCORER_GRID_STAGE_A_VARIANTS[variant][0],
                "height": resolution.SCORER_GRID_STAGE_A_VARIANTS[variant][1],
            },
            "methods": methods,
            "expected_sample_count": len(manifest),
            "successful_rows_by_method": cell_counts,
            "failures_by_method": method_failure_counts,
            "input_csv": str(input_csv),
            "input_csv_sha256": input_sha,
            "expected_manifest": str(manifest_path),
            "expected_manifest_sha256": manifest_sha,
            "failure_ledger": str(failure_path),
            "failure_ledger_sha256": failure_sha,
            "resolution_config": str(config_path),
            "resolution_config_sha256": config_sha,
            "evaluator_grid_provenance": provenance,
            "paired_metrics_csv": str(paired_path),
            "paired_metrics_csv_sha256": file_sha256(paired_path),
            "failure_csv_sha256_by_method": method_failure_hashes,
        }
        temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, summary_path)
        projections.append(
            {
                "variant": variant,
                "summary": str(summary_path),
                "summary_sha256": file_sha256(summary_path),
            }
        )

    top_summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "input_csv_sha256": input_sha,
        "expected_manifest_sha256": manifest_sha,
        "failure_ledger_sha256": failure_sha,
        "resolution_config_sha256": config_sha,
        "projection_count": len(projections),
        "projections": projections,
    }
    top_path = output_root / "pair_projections.summary.json"
    temporary = top_path.with_suffix(top_path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        json.dumps(top_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, top_path)
    return top_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--failure-ledger", type=Path, required=True)
    parser.add_argument("--expected-failure-sha256", required=True)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    summary = prepare(build_parser().parse_args())
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
