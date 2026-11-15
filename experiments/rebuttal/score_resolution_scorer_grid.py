#!/usr/bin/env python3
"""Re-score one frozen prediction panel at the three Stage-A scorer grids.

This is the data-production step for ``EXP-RES-SCORER-01``.  It deliberately
does not run either generation method.  For each manifest sample it decodes
the target frame once, loads each method's already-frozen prediction once,
and evaluates the same bytes at 416x240, 624x360, and 832x480.

The output schema includes the byte hashes, native shapes, and paths required
by :mod:`validate_resolution_decision`.  A unified, exhaustive failure ledger
is always written.  Any recorded failure makes the CLI exit non-zero after
the evidence files have been committed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from dataset_path_map import load_path_map, resolve_mapped_path
from score_frame_predictions import (
    METRIC_CONTRACT_VERSION,
    SUPPORTED_METRICS,
    atomic_write_csv,
    decode_rgb_frame,
    load_manifest,
    load_prediction,
    prediction_path_for_row,
    resize_rgb,
    score_images,
    sha256_file,
)


SCHEMA_VERSION = "stereogenbench-scorer-grid-raw-v1"
SCORER_VERSION = "1.0.0"
STAGE_A_GRIDS: tuple[tuple[str, int, int], ...] = (
    ("scorer_416x240", 416, 240),
    ("scorer_624x360", 624, 360),
    ("scorer_832x480", 832, 480),
)
OUTPUT_BASE_FIELDS = [
    "method",
    "variant",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
    "prediction_root",
    "prediction_relpath",
    "prediction_sha256",
    "prediction_native_width",
    "prediction_native_height",
    "target_rgb_relpath",
    "target_rgb_sha256",
    "target_native_width",
    "target_native_height",
    "score_width",
    "score_height",
]
FAILURE_FIELDS = [
    "method",
    "variant",
    "sample_id",
    "stage",
    "error_type",
    "error",
]


def _checked_sha(path: Path, expected: str | None, label: str) -> str:
    actual = sha256_file(path)
    if expected is not None:
        normalized = expected.strip().lower()
        if len(normalized) != 64 or any(
            character not in "0123456789abcdef" for character in normalized
        ):
            raise ValueError(f"{label} expected SHA-256 is invalid")
        if actual != normalized:
            raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def _parse_method_roots(values: list[str]) -> list[tuple[str, Path]]:
    methods: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for value in values:
        method, separator, root_text = value.partition("=")
        method = method.strip()
        root_text = root_text.strip()
        if not separator or not method or not root_text:
            raise ValueError(
                "--method-prediction-root must be formatted METHOD=/absolute/path"
            )
        if method in seen:
            raise ValueError(f"Duplicate method prediction root: {method}")
        root = Path(root_text).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Prediction root is not a directory: {root}")
        seen.add(method)
        methods.append((method, root))
    if len(methods) < 2:
        raise ValueError("At least two method prediction roots are required")
    return methods


def _load_collection_hashes(
    path: Path,
    *,
    expected_sha256: str | None,
    manifest_sha256: str,
    methods: list[str],
    expected_sample_ids: set[str],
) -> tuple[dict[tuple[str, str], str], str]:
    collection_sha = _checked_sha(
        path, expected_sha256, "prediction collection summary"
    )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Prediction collection summary is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("Prediction collection summary must be an object")
    if str(payload.get("manifest_sha256", "")).lower() != manifest_sha256:
        raise ValueError("Prediction collection manifest SHA-256 mismatch")
    method_payloads = payload.get("methods")
    if not isinstance(method_payloads, dict):
        raise ValueError("Prediction collection is missing methods")

    expected_hashes: dict[tuple[str, str], str] = {}
    for method in methods:
        method_payload = method_payloads.get(method)
        if not isinstance(method_payload, dict):
            raise ValueError(f"Prediction collection is missing method {method}")
        files = method_payload.get("files")
        if not isinstance(files, dict):
            raise ValueError(f"Prediction collection files are missing for {method}")
        observed_ids = set(files)
        if observed_ids != expected_sample_ids:
            raise ValueError(
                f"Prediction collection sample set mismatch for {method}: "
                f"missing={len(expected_sample_ids - observed_ids)}, "
                f"extra={len(observed_ids - expected_sample_ids)}"
            )
        for sample_id in sorted(expected_sample_ids):
            record = files[sample_id]
            if not isinstance(record, dict):
                raise ValueError(
                    f"Prediction collection record is invalid for {method}/{sample_id}"
                )
            digest = str(record.get("prediction_sha256", "")).strip().lower()
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(
                    f"Prediction collection hash is invalid for {method}/{sample_id}"
                )
            expected_hashes[(method, sample_id)] = digest
    return expected_hashes, collection_sha


def _record_failures(
    failures: list[dict[str, str]],
    *,
    methods: list[str],
    variants: list[str],
    sample_id: str,
    stage: str,
    error: Exception,
) -> None:
    for method in methods:
        for variant in variants:
            failures.append(
                {
                    "method": method,
                    "variant": variant,
                    "sample_id": sample_id,
                    "stage": stage,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest = args.manifest.expanduser().resolve()
    manifest_sha = _checked_sha(
        manifest, args.expected_manifest_sha256, "manifest"
    )
    dataset_root = args.dataset_root.expanduser().resolve()
    path_map_path = args.dataset_path_map.expanduser().resolve()
    path_map, path_map_sha = load_path_map(
        path_map_path,
        expected_sha256=args.expected_dataset_path_map_sha256,
        expected_manifest_sha256=manifest_sha,
        raw_dataset_root=dataset_root,
    )
    methods_and_roots = _parse_method_roots(args.method_prediction_root)
    methods = [method for method, _root in methods_and_roots]
    roots = dict(methods_and_roots)
    metrics = tuple(dict.fromkeys(args.metrics))
    unsupported = set(metrics) - set(SUPPORTED_METRICS)
    if unsupported:
        raise ValueError(f"Unsupported metrics: {sorted(unsupported)}")
    if "lpips" in metrics:
        raise ValueError(
            "EXP-RES-SCORER-01 CPU Stage A supports PSNR/SSIM only; "
            "LPIPS requires a separately frozen learned-metric contract"
        )

    manifest_rows = load_manifest(manifest)
    expected_ids = {row["sample_id"].strip() for row in manifest_rows}
    expected_prediction_hashes, collection_sha = _load_collection_hashes(
        args.collection_summary.expanduser().resolve(),
        expected_sha256=args.expected_collection_summary_sha256,
        manifest_sha256=manifest_sha,
        methods=methods,
        expected_sample_ids=expected_ids,
    )

    output_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    target_hash_cache: dict[Path, str] = {}
    variants = [variant for variant, _width, _height in STAGE_A_GRIDS]
    prediction_shapes: dict[str, set[str]] = {
        method: set() for method in methods
    }
    target_shapes: set[str] = set()

    for row in manifest_rows:
        sample_id = row["sample_id"].strip()
        frame_index = int(row["frame_index"])
        try:
            target_path = resolve_mapped_path(
                dataset_root, path_map, row["target_rgb_relpath"]
            )
            target_sha = target_hash_cache.get(target_path)
            if target_sha is None:
                target_sha = sha256_file(target_path)
                target_hash_cache[target_path] = target_sha
            target_native = decode_rgb_frame(str(target_path), frame_index)
            target_shapes.add(
                f"{target_native.shape[1]}x{target_native.shape[0]}"
            )
        except Exception as error:  # noqa: BLE001 - exhaustive ledger by design
            _record_failures(
                failures,
                methods=methods,
                variants=variants,
                sample_id=sample_id,
                stage="load_target",
                error=error,
            )
            continue

        resized_targets = {
            variant: resize_rgb(target_native, width, height)
            for variant, width, height in STAGE_A_GRIDS
        }
        for method in methods:
            prediction_root = roots[method]
            try:
                prediction_path = prediction_path_for_row(
                    prediction_root, args.prediction_template, row
                )
                prediction_sha = sha256_file(prediction_path)
                expected_sha = expected_prediction_hashes[(method, sample_id)]
                if prediction_sha != expected_sha:
                    raise ValueError(
                        "Prediction SHA-256 differs from the frozen "
                        f"collection summary for {method}/{sample_id}"
                    )
                prediction_native = load_prediction(prediction_path)
                prediction_shapes[method].add(
                    f"{prediction_native.shape[1]}x{prediction_native.shape[0]}"
                )
                prediction_relpath = prediction_path.relative_to(
                    prediction_root
                ).as_posix()
            except Exception as error:  # noqa: BLE001 - exhaustive ledger by design
                _record_failures(
                    failures,
                    methods=[method],
                    variants=variants,
                    sample_id=sample_id,
                    stage="load_prediction",
                    error=error,
                )
                continue

            for variant, width, height in STAGE_A_GRIDS:
                try:
                    prediction = resize_rgb(prediction_native, width, height)
                    values = score_images(
                        prediction,
                        resized_targets[variant],
                        metrics,
                        lpips_metric=None,
                    )
                    output_rows.append(
                        {
                            "method": method,
                            "variant": variant,
                            "sample_id": sample_id,
                            "pair_id": row["pair_id"].strip(),
                            "scene_label": row["scene_label"].strip(),
                            "frame_index": frame_index,
                            "baseline_cm": float(row["baseline_cm"]),
                            "baseline_bin_cm": row["baseline_bin_cm"].strip(),
                            "prediction_root": str(prediction_root),
                            "prediction_relpath": prediction_relpath,
                            "prediction_sha256": prediction_sha,
                            "prediction_native_width": prediction_native.shape[1],
                            "prediction_native_height": prediction_native.shape[0],
                            "target_rgb_relpath": row[
                                "target_rgb_relpath"
                            ].strip(),
                            "target_rgb_sha256": target_sha,
                            "target_native_width": target_native.shape[1],
                            "target_native_height": target_native.shape[0],
                            "score_width": width,
                            "score_height": height,
                            **values,
                        }
                    )
                except Exception as error:  # noqa: BLE001 - ledger by design
                    failures.append(
                        {
                            "method": method,
                            "variant": variant,
                            "sample_id": sample_id,
                            "stage": "score",
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )

    output_path = args.output_csv.expanduser().resolve()
    failure_path = args.failure_csv.expanduser().resolve()
    atomic_write_csv(
        output_path,
        [*OUTPUT_BASE_FIELDS, *metrics],
        output_rows,
    )
    atomic_write_csv(failure_path, FAILURE_FIELDS, failures)

    expected_per_cell = len(manifest_rows)
    success_counts = Counter(
        (str(row["method"]), str(row["variant"])) for row in output_rows
    )
    failure_counts = Counter(
        (row["method"], row["variant"]) for row in failures
    )
    cells = []
    for method in methods:
        for variant in variants:
            success = success_counts[(method, variant)]
            failure = failure_counts[(method, variant)]
            cells.append(
                {
                    "method": method,
                    "variant": variant,
                    "expected": expected_per_cell,
                    "success": success,
                    "failure": failure,
                    "accounting_complete": success + failure == expected_per_cell,
                }
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "scorer": {
            "name": Path(__file__).name,
            "version": SCORER_VERSION,
            "source_sha256": sha256_file(Path(__file__).resolve()),
        },
        "status": "complete" if not failures else "partial",
        "controlled_axis": "scoring_grid",
        "manifest": str(manifest),
        "manifest_sha256": manifest_sha,
        "dataset_root": str(dataset_root),
        "dataset_path_map": str(path_map_path),
        "dataset_path_map_sha256": path_map_sha,
        "collection_summary": str(args.collection_summary.expanduser().resolve()),
        "collection_summary_sha256": collection_sha,
        "methods": methods,
        "prediction_roots": {
            method: str(roots[method]) for method in methods
        },
        "prediction_template": args.prediction_template,
        "metrics": list(metrics),
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "grids": [
            {"variant": variant, "width": width, "height": height}
            for variant, width, height in STAGE_A_GRIDS
        ],
        "expected_sample_count": len(manifest_rows),
        "expected_row_count": len(manifest_rows) * len(methods) * len(variants),
        "successful_row_count": len(output_rows),
        "failure_count": len(failures),
        "cell_accounting": cells,
        "native_prediction_shapes": {
            method: sorted(shapes)
            for method, shapes in prediction_shapes.items()
        },
        "native_target_shapes": sorted(target_shapes),
        "target_artifacts_hashed": len(target_hash_cache),
        "output_csv": str(output_path),
        "output_csv_sha256": sha256_file(output_path),
        "failure_csv": str(failure_path),
        "failure_csv_sha256": sha256_file(failure_path),
    }
    summary_path = args.summary_json.expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, summary_path)
    print(json.dumps(summary, sort_keys=True))
    if failures:
        raise RuntimeError(
            f"{len(failures)} expected cells failed; see {failure_path}"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-path-map", type=Path, required=True)
    parser.add_argument("--expected-dataset-path-map-sha256", required=True)
    parser.add_argument("--collection-summary", type=Path, required=True)
    parser.add_argument("--expected-collection-summary-sha256", required=True)
    parser.add_argument(
        "--method-prediction-root",
        action="append",
        required=True,
        metavar="METHOD=PATH",
    )
    parser.add_argument("--prediction-template", default="{sample_id}.png")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=SUPPORTED_METRICS,
        default=["psnr", "ssim"],
    )
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
