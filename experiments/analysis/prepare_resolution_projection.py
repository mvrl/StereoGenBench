"""Create a deterministic shared-ranking projection for the resolution analyzer.

``analyze_resolution_ranking.py`` requires a Cartesian method-by-variant
panel.  The frozen resolution config may additionally contain legal
method-only sensitivity variants.  This tool validates the complete raw CSV
against that config and the expected manifest, then emits only the shared
ranking cells for one configured metric.

All validation completes before either output is written.  Existing outputs
are never replaced unless ``overwrite=True``/``--overwrite`` is explicit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import tempfile
from pathlib import Path

from analysis_core import file_sha256
import validate_resolution_decision as resolution_contract


SCHEMA_VERSION = "stereogenbench-resolution-projection-v1"
TOOL_VERSION = "1.0.0"
BASE_COLUMNS = {"method", "variant", "sample_id", "scene_label"}
MANIFEST_COLUMNS = {"sample_id", "scene_label"}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _validate_hash_text(value: str, label: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must contain exactly 64 hexadecimal digits")
    return value.lower()


def _check_expected_hash(path: Path, expected: str | None, label: str) -> str:
    actual = file_sha256(path)
    if expected is not None:
        expected_normalized = _validate_hash_text(expected, f"{label} SHA-256")
        if actual.lower() != expected_normalized:
            raise ValueError(
                f"{label} SHA-256 mismatch: expected {expected_normalized}, "
                f"observed {actual}"
            )
    return actual


def _validate_headers(
    fieldnames: list[str] | None,
    *,
    required: set[str],
    label: str,
) -> list[str]:
    if fieldnames is None:
        raise ValueError(f"{label} has no header")
    if len(fieldnames) != len(set(fieldnames)):
        raise ValueError(f"{label} contains duplicate header names")
    missing = required - set(fieldnames)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    return fieldnames


def _load_manifest(path: Path) -> tuple[list[str], dict[str, str]]:
    order: list[str] = []
    scenes: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _validate_headers(
            reader.fieldnames,
            required=MANIFEST_COLUMNS,
            label="Expected manifest",
        )
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Malformed expected-manifest row {row_number}")
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if not sample_id or not scene:
                raise ValueError(
                    f"Empty sample_id/scene_label in manifest row {row_number}"
                )
            if sample_id in scenes:
                raise ValueError(
                    f"Duplicate sample_id in expected manifest: {sample_id}"
                )
            order.append(sample_id)
            scenes[sample_id] = scene
    if not order:
        raise ValueError("Expected manifest contains no rows")
    return order, scenes


def _canonical_number(value: str, *, metric: str, row_number: int) -> str:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid {metric} in raw metric row {row_number}"
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {metric} in raw metric row {row_number}")
    if parsed == 0.0:
        parsed = 0.0
    return format(parsed, ".17g")


def _load_raw_rows(
    path: Path,
    *,
    metric: str,
    expected_cells: set[tuple[str, str]],
    manifest: dict[str, str],
) -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {
        cell: {} for cell in expected_cells
    }
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _validate_headers(
            reader.fieldnames,
            required=BASE_COLUMNS | {metric},
            label="Complete raw resolution CSV",
        )
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Malformed raw metric row {row_number}")
            method = row["method"].strip()
            variant = row["variant"].strip()
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if not all((method, variant, sample_id, scene)):
                raise ValueError(f"Empty identifier in raw metric row {row_number}")
            cell = (method, variant)
            if cell not in expected_cells:
                raise ValueError(
                    f"Illegal method/variant cell in raw metric row {row_number}: "
                    f"{method}/{variant}"
                )
            if sample_id not in manifest:
                raise ValueError(
                    f"Unexpected sample_id in raw metric row {row_number}: "
                    f"{sample_id}"
                )
            if scene != manifest[sample_id]:
                raise ValueError(
                    f"Manifest scene mismatch for {sample_id}: "
                    f"{scene!r} != {manifest[sample_id]!r}"
                )
            if sample_id in rows[cell]:
                raise ValueError(
                    "Duplicate method/variant/sample_id key in raw metric CSV: "
                    f"{method}/{variant}/{sample_id}"
                )
            rows[cell][sample_id] = _canonical_number(
                row[metric],
                metric=metric,
                row_number=row_number,
            )
    if not any(rows.values()):
        raise ValueError("Complete raw resolution CSV contains no rows")
    return rows


def _require_distinct_paths(paths: list[Path], label: str) -> None:
    if len(paths) != len(set(paths)):
        raise ValueError(f"{label} paths must be distinct")


def _atomic_write_csv(
    path: Path,
    *,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=fieldnames,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def prepare_resolution_projection(
    input_csv: Path,
    expected_manifest: Path,
    config_json: Path,
    output_csv: Path,
    summary_json: Path,
    *,
    metric: str,
    expected_config_sha256: str,
    expected_manifest_sha256: str,
    expected_input_sha256: str | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Validate complete resolution rows and emit one analyzer projection."""

    input_csv = Path(input_csv).resolve()
    expected_manifest = Path(expected_manifest).resolve()
    config_json = Path(config_json).resolve()
    output_csv = Path(output_csv).resolve()
    summary_json = Path(summary_json).resolve()
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be boolean")
    if not metric or not metric.strip():
        raise ValueError("metric must be non-empty")
    metric = metric.strip()

    inputs = [input_csv, expected_manifest, config_json]
    _require_distinct_paths(inputs, "Input")
    _require_distinct_paths([output_csv, summary_json], "Output")
    if output_csv in inputs or summary_json in inputs:
        raise ValueError("Output paths must not alias input artifacts")
    existing = [path for path in (output_csv, summary_json) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing artifact(s): "
            + ", ".join(str(path) for path in existing)
        )

    config, config_sha = resolution_contract._load_and_validate_config(
        config_json,
        expected_sha256=expected_config_sha256,
    )
    if metric not in config["metrics"]:
        raise ValueError(f"Metric {metric!r} is not declared in frozen config")
    manifest_expected = _validate_hash_text(
        expected_manifest_sha256,
        "expected manifest SHA-256",
    )
    manifest_sha = _check_expected_hash(
        expected_manifest,
        manifest_expected,
        "Expected manifest",
    )
    input_sha = _check_expected_hash(
        input_csv,
        expected_input_sha256,
        "Complete raw resolution CSV",
    )

    manifest_order, manifest = _load_manifest(expected_manifest)
    expected_ids = set(manifest)
    expected_cells = set(config["expected_cells"])
    raw_rows = _load_raw_rows(
        input_csv,
        metric=metric,
        expected_cells=expected_cells,
        manifest=manifest,
    )
    evaluator_grid_provenance = (
        resolution_contract._validate_evaluator_grid_raw_provenance(
            input_csv,
            config=config,
            manifest=manifest,
        )
    )
    shared_variants = list(config["shared_variants"])
    ranking_methods = list(config["ranking_methods"])
    shared_cells = [
        (method, variant)
        for variant in shared_variants
        for method in ranking_methods
    ]
    empty_shared_cells = [cell for cell in shared_cells if not raw_rows[cell]]
    if empty_shared_cells:
        raise ValueError(
            "Shared-ranking projection has cells with zero successful rows: "
            f"{empty_shared_cells}"
        )

    output_rows: list[dict[str, str]] = []
    for sample_id in manifest_order:
        for variant in shared_variants:
            for method in ranking_methods:
                cell = (method, variant)
                if sample_id not in raw_rows[cell]:
                    continue
                output_rows.append(
                    {
                        "method": method,
                        "variant": variant,
                        "sample_id": sample_id,
                        "scene_label": manifest[sample_id],
                        metric: raw_rows[cell][sample_id],
                    }
                )
    if not output_rows:
        raise ValueError("Shared-ranking projection contains no output rows")

    success_sets = {cell: set(raw_rows[cell]) for cell in shared_cells}
    common_ids = set.intersection(*(success_sets[cell] for cell in shared_cells))
    missing_sets = {
        cell: expected_ids - success_sets[cell] for cell in shared_cells
    }
    shared_missing_sets_identical = len(
        {frozenset(values) for values in missing_sets.values()}
    ) == 1
    requires_allow_incomplete = any(missing_sets.values())
    sensitivity_cells = sorted(
        cell
        for cell in expected_cells
        if config["variants"][cell[1]]["scope"]
        == resolution_contract.SENSITIVITY_SCOPE
    )

    output_fields = ["method", "variant", "sample_id", "scene_label", metric]
    _atomic_write_csv(
        output_csv,
        fieldnames=output_fields,
        rows=output_rows,
    )
    output_sha = file_sha256(output_csv)
    tool_path = Path(__file__).resolve()
    contract_path = Path(resolution_contract.__file__).resolve()
    cell_accounting = {
        f"{method}/{variant}": {
            "scope": config["variants"][variant]["scope"],
            "n_expected": len(expected_ids),
            "n_success": len(raw_rows[(method, variant)]),
            "n_missing": len(expected_ids - set(raw_rows[(method, variant)])),
            "coverage": len(raw_rows[(method, variant)]) / len(expected_ids),
            "missing_sample_ids": sorted(
                expected_ids - set(raw_rows[(method, variant)])
            ),
        }
        for method, variant in sorted(expected_cells)
    }
    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "tool": {
            "name": tool_path.name,
            "version": TOOL_VERSION,
            "path": str(tool_path),
            "sha256": file_sha256(tool_path),
            "dependencies": {
                "resolution_config_contract": {
                    "path": str(contract_path),
                    "sha256": file_sha256(contract_path),
                    "config_schema_version": (
                        resolution_contract.CONFIG_SCHEMA_VERSION
                    ),
                }
            },
        },
        "status": (
            "incomplete_projection"
            if requires_allow_incomplete
            else "complete_projection"
        ),
        "scientific_decision": "NOT_EVALUATED",
        "configuration": {
            "study_scope": config["study_scope"],
            "metric": metric,
            "higher_is_better": config["metrics"][metric]["higher_is_better"],
            "metric_unit": config["metrics"][metric]["unit"],
            "ranking_methods": ranking_methods,
            "shared_variants": shared_variants,
            "reference_variant": config["reference_variant"],
            "canonical_order": (
                "expected-manifest row, then shared variant lexical order, "
                "then frozen ranking-method order"
            ),
            "method_only_cells_excluded_from_projection": [
                {"method": method, "variant": variant}
                for method, variant in sensitivity_cells
            ],
        },
        "provenance": {
            "config_json": {
                "path": str(config_json),
                "sha256": config_sha,
                "expected_sha256": expected_config_sha256.lower(),
                "frozen_sha256_verified": True,
            },
            "complete_raw_csv": {
                "path": str(input_csv),
                "sha256": input_sha,
            },
            "expected_manifest": {
                "path": str(expected_manifest),
                "sha256": manifest_sha,
                "expected_sha256": manifest_expected,
                "frozen_sha256_verified": True,
            },
        },
        "accounting": {
            "n_expected_samples": len(expected_ids),
            "n_expected_cells": len(expected_cells),
            "n_shared_cells": len(shared_cells),
            "n_method_only_cells": len(sensitivity_cells),
            "n_projection_rows": len(output_rows),
            "n_shared_common_samples": len(common_ids),
            "shared_common_sample_ids": sorted(common_ids),
            "shared_missing_sets_identical": shared_missing_sets_identical,
            "requires_analyzer_allow_incomplete": requires_allow_incomplete,
            "cells": cell_accounting,
        },
        "output": {
            "path": str(output_csv),
            "sha256": output_sha,
            "fieldnames": output_fields,
        },
        "evaluator_grid_provenance": evaluator_grid_provenance,
    }
    _atomic_write_json(summary_json, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a complete resolution CSV and emit the frozen "
            "shared-ranking analyzer projection."
        )
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = prepare_resolution_projection(
        args.input_csv,
        args.expected_manifest,
        args.config_json,
        args.output_csv,
        args.summary_json,
        metric=args.metric,
        expected_config_sha256=args.expected_config_sha256,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_input_sha256=args.expected_input_sha256,
        overwrite=args.overwrite,
    )
    summary_path = args.summary_json.resolve()
    print(f"Wrote {Path(summary['output']['path'])}")
    print(f"output_sha256={summary['output']['sha256']}")
    print(f"summary_json={summary_path}")
    print(f"summary_sha256={file_sha256(summary_path)}")


if __name__ == "__main__":
    main()
