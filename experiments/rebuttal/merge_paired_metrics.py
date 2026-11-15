"""Deterministically validate and merge two PAIR scorer outputs.

This tool is the only supported bridge from the separate GenStereo and
ZeroStereo scorer artifacts to the single CSV consumed by
``analyze_paired_baseline.py``.  It verifies a pre-frozen manifest hash,
requires exact per-method success/failure accounting, rejects asymmetric
missingness, and never overwrites an existing output unless explicitly asked.

All validation completes before either output artifact is written.  The
canonical CSV is ordered by frozen-manifest row and then method A/method B.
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
from typing import Any, Iterable

from analysis_core import file_sha256


SCHEMA_VERSION = "stereogenbench-paired-metric-merge-v1"
SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
MANIFEST_REQUIRED_COLUMNS = {
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
}
SCORER_BASE_COLUMNS = [
    "method",
    "variant",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
    "prediction_relpath",
    "prediction_sha256",
    "target_rgb_relpath",
    "prediction_native_width",
    "prediction_native_height",
    "target_native_width",
    "target_native_height",
    "score_width",
    "score_height",
]
SCORER_REQUIRED_COLUMNS = set(SCORER_BASE_COLUMNS)
FAILURE_COLUMNS = ["sample_id", "stage", "error_type", "error"]
INTEGER_COLUMNS = {
    "frame_index",
    "prediction_native_width",
    "prediction_native_height",
    "target_native_width",
    "target_native_height",
    "score_width",
    "score_height",
}
POSITIVE_INTEGER_COLUMNS = INTEGER_COLUMNS - {"frame_index"}
NONEMPTY_STRING_COLUMNS = {
    "method",
    "variant",
    "sample_id",
    "pair_id",
    "scene_label",
    "baseline_bin_cm",
    "prediction_relpath",
    "prediction_sha256",
    "target_rgb_relpath",
}
SHARED_SCORER_COLUMNS = {
    "variant",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
    "target_rgb_relpath",
    "target_native_width",
    "target_native_height",
    "score_width",
    "score_height",
}


def _require_distinct_paths(paths: Iterable[Path], label: str) -> None:
    resolved = [path.resolve() for path in paths]
    if len(resolved) != len(set(resolved)):
        raise ValueError(f"{label} paths must be distinct")


def _validated_headers(
    fieldnames: list[str] | None,
    *,
    path: Path,
    required: set[str],
    exact: bool = False,
) -> list[str]:
    if fieldnames is None:
        raise ValueError(f"CSV has no header: {path}")
    if len(fieldnames) != len(set(fieldnames)):
        raise ValueError(f"CSV contains duplicate header names: {path}")
    fields = set(fieldnames)
    missing = required - fields
    if missing:
        raise ValueError(f"CSV {path} is missing columns: {sorted(missing)}")
    if exact and fields != required:
        raise ValueError(
            f"CSV {path} must contain exactly {sorted(required)}"
        )
    return fieldnames


def _parse_int(
    value: str,
    *,
    field: str,
    source: str,
    minimum: int,
) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid integer {field} in {source}") from error
    if parsed < minimum:
        raise ValueError(f"{field} must be >= {minimum} in {source}")
    return parsed


def _parse_float(value: str, *, field: str, source: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid number {field} in {source}") from error
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {field} in {source}")
    return parsed


def _canonical_float(value: float) -> str:
    if value == 0.0:
        value = 0.0
    return format(value, ".17g")


def _canonical_manifest_metadata(
    row: dict[str, str],
    *,
    source: str,
) -> dict[str, str]:
    for field in ("sample_id", "pair_id", "scene_label", "baseline_bin_cm"):
        if not row[field].strip():
            raise ValueError(f"Empty {field} in {source}")
    frame_index = _parse_int(
        row["frame_index"],
        field="frame_index",
        source=source,
        minimum=0,
    )
    baseline = _parse_float(
        row["baseline_cm"],
        field="baseline_cm",
        source=source,
    )
    return {
        "sample_id": row["sample_id"].strip(),
        "pair_id": row["pair_id"].strip(),
        "scene_label": row["scene_label"].strip(),
        "frame_index": str(frame_index),
        "baseline_cm": _canonical_float(baseline),
        "baseline_bin_cm": row["baseline_bin_cm"].strip(),
    }


def _load_manifest(
    path: Path,
) -> tuple[list[str], dict[str, dict[str, str]]]:
    order: list[str] = []
    rows: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _validated_headers(
            reader.fieldnames,
            path=path,
            required=MANIFEST_REQUIRED_COLUMNS,
        )
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Malformed manifest row {row_number}")
            metadata = _canonical_manifest_metadata(
                row,
                source=f"manifest row {row_number}",
            )
            sample_id = metadata["sample_id"]
            if sample_id in rows:
                raise ValueError(
                    f"Duplicate sample_id in manifest: {sample_id}"
                )
            if "target_rgb_relpath" in row:
                target_path = row["target_rgb_relpath"].strip()
                if not target_path:
                    raise ValueError(
                        f"Empty target_rgb_relpath in manifest row {row_number}"
                    )
                metadata["target_rgb_relpath"] = target_path
            rows[sample_id] = metadata
            order.append(sample_id)
    if not rows:
        raise ValueError("Expected manifest contains no rows")
    return order, rows


def _load_metric_csv(
    path: Path,
    *,
    expected_method: str,
    expected_variant: str,
    expected_manifest: dict[str, dict[str, str]],
    required_metrics: tuple[str, ...],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    output: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = _validated_headers(
            reader.fieldnames,
            path=path,
            required=SCORER_REQUIRED_COLUMNS | set(required_metrics),
        )
        metric_columns = sorted(set(fieldnames) - SCORER_REQUIRED_COLUMNS)
        if not metric_columns:
            raise ValueError(f"Metric CSV has no metric columns: {path}")
        for row_number, row in enumerate(reader, start=2):
            source = f"{path} row {row_number}"
            if None in row:
                raise ValueError(f"Malformed metric row: {source}")
            for field in NONEMPTY_STRING_COLUMNS:
                if not row[field].strip():
                    raise ValueError(f"Empty {field} in {source}")
            method = row["method"].strip()
            variant = row["variant"].strip()
            sample_id = row["sample_id"].strip()
            if method != expected_method:
                raise ValueError(
                    f"Method mismatch in {source}: "
                    f"{method!r} != {expected_method!r}"
                )
            if variant != expected_variant:
                raise ValueError(
                    f"Variant mismatch in {source}: "
                    f"{variant!r} != {expected_variant!r}"
                )
            if sample_id in output:
                raise ValueError(
                    "Duplicate method/sample_id key: "
                    f"{expected_method}/{sample_id}"
                )
            if sample_id not in expected_manifest:
                raise ValueError(
                    f"Unexpected metric sample_id in {source}: {sample_id}"
                )

            canonical = {
                field: row[field].strip() for field in SCORER_BASE_COLUMNS
            }
            canonical["method"] = method
            canonical["variant"] = variant
            canonical["sample_id"] = sample_id
            prediction_sha256 = canonical["prediction_sha256"].lower()
            if SHA256_RE.fullmatch(prediction_sha256) is None:
                raise ValueError(
                    f"Invalid prediction_sha256 in {source}"
                )
            canonical["prediction_sha256"] = prediction_sha256
            for field in INTEGER_COLUMNS:
                minimum = 1 if field in POSITIVE_INTEGER_COLUMNS else 0
                canonical[field] = str(
                    _parse_int(
                        row[field],
                        field=field,
                        source=source,
                        minimum=minimum,
                    )
                )
            canonical["baseline_cm"] = _canonical_float(
                _parse_float(
                    row["baseline_cm"],
                    field="baseline_cm",
                    source=source,
                )
            )
            for field in metric_columns:
                canonical[field] = _canonical_float(
                    _parse_float(
                        row[field],
                        field=field,
                        source=source,
                    )
                )

            expected_metadata = expected_manifest[sample_id]
            for field, expected_value in expected_metadata.items():
                if canonical[field] != expected_value:
                    raise ValueError(
                        f"Manifest metadata mismatch for {sample_id}/{field}: "
                        f"{canonical[field]!r} != {expected_value!r}"
                    )
            output[sample_id] = canonical
    if not output:
        raise ValueError(f"Metric CSV contains no successful rows: {path}")
    return fieldnames, output


def _load_failure_csv(
    path: Path,
    *,
    expected_ids: set[str],
    success_ids: set[str],
) -> tuple[set[str], dict[str, int]]:
    failure_ids: set[str] = set()
    reason_counts: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _validated_headers(
            reader.fieldnames,
            path=path,
            required=set(FAILURE_COLUMNS),
            exact=True,
        )
        for row_number, row in enumerate(reader, start=2):
            source = f"{path} row {row_number}"
            if None in row:
                raise ValueError(f"Malformed failure row: {source}")
            sample_id = row["sample_id"].strip()
            stage = row["stage"].strip()
            error_type = row["error_type"].strip()
            if not sample_id or not stage or not error_type:
                raise ValueError(
                    f"Empty sample_id/stage/error_type in {source}"
                )
            if sample_id in failure_ids:
                raise ValueError(
                    f"Duplicate failure sample_id in {path}: {sample_id}"
                )
            if sample_id not in expected_ids:
                raise ValueError(
                    f"Unexpected failure sample_id in {source}: {sample_id}"
                )
            if sample_id in success_ids:
                raise ValueError(
                    f"Sample appears in both metric and failure CSV: "
                    f"{sample_id}"
                )
            failure_ids.add(sample_id)
            reason = f"{stage}:{error_type}"
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return failure_ids, dict(sorted(reason_counts.items()))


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
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:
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


def merge_paired_metrics(
    expected_manifest: Path,
    metric_csv_a: Path,
    metric_csv_b: Path,
    failure_csv_a: Path,
    failure_csv_b: Path,
    output_csv: Path,
    summary_json: Path,
    *,
    expected_manifest_sha256: str,
    method_a: str,
    method_b: str,
    expected_variant: str,
    required_metrics: tuple[str, ...] = ("psnr", "ssim"),
    allow_incomplete: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    """Validate two scorer runs and write one canonical analyzer input."""

    expected_manifest = Path(expected_manifest).resolve()
    metric_csv_a = Path(metric_csv_a).resolve()
    metric_csv_b = Path(metric_csv_b).resolve()
    failure_csv_a = Path(failure_csv_a).resolve()
    failure_csv_b = Path(failure_csv_b).resolve()
    output_csv = Path(output_csv).resolve()
    summary_json = Path(summary_json).resolve()

    if not method_a.strip() or not method_b.strip() or method_a == method_b:
        raise ValueError("Two distinct non-empty method names are required")
    if not expected_variant.strip():
        raise ValueError("expected_variant must be non-empty")
    if (
        not required_metrics
        or any(not metric.strip() for metric in required_metrics)
        or len(required_metrics) != len(set(required_metrics))
    ):
        raise ValueError("required_metrics must be non-empty and unique")
    if not isinstance(allow_incomplete, bool) or not isinstance(overwrite, bool):
        raise ValueError("allow_incomplete and overwrite must be boolean")
    if SHA256_RE.fullmatch(expected_manifest_sha256) is None:
        raise ValueError(
            "expected_manifest_sha256 must contain 64 hex digits"
        )
    expected_manifest_sha256 = expected_manifest_sha256.lower()

    input_paths = [
        expected_manifest,
        metric_csv_a,
        metric_csv_b,
        failure_csv_a,
        failure_csv_b,
    ]
    _require_distinct_paths(
        [metric_csv_a, metric_csv_b],
        "Metric CSV",
    )
    _require_distinct_paths(
        [failure_csv_a, failure_csv_b],
        "Failure CSV",
    )
    _require_distinct_paths([output_csv, summary_json], "Output")
    if output_csv in input_paths or summary_json in input_paths:
        raise ValueError("Output paths must not alias input artifacts")
    existing = [path for path in (output_csv, summary_json) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing artifact(s): "
            + ", ".join(str(path) for path in existing)
        )

    observed_manifest_sha256 = file_sha256(expected_manifest)
    if observed_manifest_sha256 != expected_manifest_sha256:
        raise ValueError(
            "Expected manifest SHA-256 mismatch: expected "
            f"{expected_manifest_sha256}, observed "
            f"{observed_manifest_sha256}"
        )
    manifest_order, manifest = _load_manifest(expected_manifest)
    expected_ids = set(manifest)

    headers_a, rows_a = _load_metric_csv(
        metric_csv_a,
        expected_method=method_a,
        expected_variant=expected_variant,
        expected_manifest=manifest,
        required_metrics=required_metrics,
    )
    headers_b, rows_b = _load_metric_csv(
        metric_csv_b,
        expected_method=method_b,
        expected_variant=expected_variant,
        expected_manifest=manifest,
        required_metrics=required_metrics,
    )
    if set(headers_a) != set(headers_b):
        raise ValueError(
            "Metric CSV header sets differ across methods; canonical merge "
            "would be ambiguous"
        )
    metric_columns = sorted(set(headers_a) - SCORER_REQUIRED_COLUMNS)

    common_success_ids = set(rows_a) & set(rows_b)
    for sample_id in sorted(common_success_ids):
        for field in SHARED_SCORER_COLUMNS:
            if rows_a[sample_id][field] != rows_b[sample_id][field]:
                raise ValueError(
                    f"Cross-method scorer metadata mismatch for "
                    f"{sample_id}/{field}"
                )

    failure_ids_a, failure_reasons_a = _load_failure_csv(
        failure_csv_a,
        expected_ids=expected_ids,
        success_ids=set(rows_a),
    )
    failure_ids_b, failure_reasons_b = _load_failure_csv(
        failure_csv_b,
        expected_ids=expected_ids,
        success_ids=set(rows_b),
    )
    accounted_a = set(rows_a) | failure_ids_a
    accounted_b = set(rows_b) | failure_ids_b
    unaccounted_a = expected_ids - accounted_a
    unaccounted_b = expected_ids - accounted_b
    if unaccounted_a or unaccounted_b:
        raise ValueError(
            "Failure ledgers do not exactly account for missing samples; "
            f"{method_a} unaccounted={sorted(unaccounted_a)}, "
            f"{method_b} unaccounted={sorted(unaccounted_b)}"
        )
    if accounted_a != expected_ids or accounted_b != expected_ids:
        raise ValueError("Success/failure accounting does not match manifest")
    if failure_ids_a != failure_ids_b:
        raise ValueError(
            "Asymmetric missing/failure sample sets across methods: "
            f"{method_a}={sorted(failure_ids_a)}, "
            f"{method_b}={sorted(failure_ids_b)}"
        )
    if set(rows_a) != set(rows_b):
        raise ValueError("Asymmetric successful sample sets across methods")
    if failure_ids_a and not allow_incomplete:
        raise ValueError(
            "Symmetric failures are present; rerun only with "
            "--allow-incomplete after explicitly accepting a partial panel"
        )

    output_fields = [*SCORER_BASE_COLUMNS, *metric_columns]
    output_rows: list[dict[str, str]] = []
    for sample_id in manifest_order:
        if sample_id in failure_ids_a:
            continue
        output_rows.append(rows_a[sample_id])
        output_rows.append(rows_b[sample_id])
    expected_output_count = 2 * (len(expected_ids) - len(failure_ids_a))
    if len(output_rows) != expected_output_count:
        raise ValueError("Internal canonical row-count mismatch")

    _atomic_write_csv(
        output_csv,
        fieldnames=output_fields,
        rows=output_rows,
    )
    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "partial" if failure_ids_a else "complete",
        "configuration": {
            "method_a": method_a,
            "method_b": method_b,
            "expected_variant": expected_variant,
            "required_metrics": list(required_metrics),
            "allow_incomplete": allow_incomplete,
            "canonical_order": "manifest row, then method_a/method_b",
        },
        "provenance": {
            "expected_manifest": {
                "path": str(expected_manifest),
                "sha256": observed_manifest_sha256,
                "expected_sha256": expected_manifest_sha256,
                "frozen_sha256_verified": True,
            },
            "metric_csv_a": {
                "path": str(metric_csv_a),
                "sha256": file_sha256(metric_csv_a),
            },
            "metric_csv_b": {
                "path": str(metric_csv_b),
                "sha256": file_sha256(metric_csv_b),
            },
            "failure_csv_a": {
                "path": str(failure_csv_a),
                "sha256": file_sha256(failure_csv_a),
            },
            "failure_csv_b": {
                "path": str(failure_csv_b),
                "sha256": file_sha256(failure_csv_b),
            },
            "merge_tool": {
                "path": str(Path(__file__).resolve()),
                "sha256": file_sha256(Path(__file__).resolve()),
            },
        },
        "accounting": {
            "n_expected": len(expected_ids),
            "n_success_per_method": len(rows_a),
            "n_failure_per_method": len(failure_ids_a),
            "n_output_rows": len(output_rows),
            "coverage_per_method": len(rows_a) / len(expected_ids),
            "failure_sample_ids": sorted(failure_ids_a),
            "failure_sets_identical": True,
            "success_sets_identical": True,
            "all_manifest_samples_accounted_for": True,
            "failure_reason_counts": {
                method_a: failure_reasons_a,
                method_b: failure_reasons_b,
            },
        },
        "output": {
            "path": str(output_csv),
            "sha256": file_sha256(output_csv),
            "fieldnames": output_fields,
        },
    }
    _atomic_write_json(summary_json, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and deterministically merge two PAIR metric/failure "
            "artifact pairs."
        )
    )
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--metric-csv-a", type=Path, required=True)
    parser.add_argument("--metric-csv-b", type=Path, required=True)
    parser.add_argument("--failure-csv-a", type=Path, required=True)
    parser.add_argument("--failure-csv-b", type=Path, required=True)
    parser.add_argument("--method-a", required=True)
    parser.add_argument("--method-b", required=True)
    parser.add_argument("--expected-variant", required=True)
    parser.add_argument(
        "--required-metrics",
        nargs="+",
        default=["psnr", "ssim"],
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = merge_paired_metrics(
        args.expected_manifest,
        args.metric_csv_a,
        args.metric_csv_b,
        args.failure_csv_a,
        args.failure_csv_b,
        args.output_csv,
        args.summary_json,
        expected_manifest_sha256=args.expected_manifest_sha256,
        method_a=args.method_a,
        method_b=args.method_b,
        expected_variant=args.expected_variant,
        required_metrics=tuple(args.required_metrics),
        allow_incomplete=args.allow_incomplete,
        overwrite=args.overwrite,
    )
    print(f"Wrote {Path(summary['output']['path'])}")
    print(f"output_sha256={summary['output']['sha256']}")
    print(f"summary_json={args.summary_json.resolve()}")


if __name__ == "__main__":
    main()
