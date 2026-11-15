#!/usr/bin/env python3
"""Score collected StereoSpace outputs on the frozen paired 768-pixel target."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

REPO_ROOT = SCRIPT_DIR.parents[2]
METRIC_DIR = REPO_ROOT / "release_candidate" / "evaluation" / "metrics"
if str(METRIC_DIR) not in sys.path:
    sys.path.insert(0, str(METRIC_DIR))

from metric_contracts import psnr_uint8, ssim_uint8

from g1_utils import (
    CONDITIONS,
    file_sha256,
    load_json_object,
    require_sha256,
    resolve_under,
    safe_error_text,
    write_csv_exclusive,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-g1-score-v1"
METRIC_FIELDS = [
    "condition",
    "sample_id",
    "scene_label",
    "psnr",
    "ssim",
    "prediction_sha256",
    "target_sha256",
]
FAILURE_FIELDS = ["condition", "sample_id", "stage", "error_type", "error"]


def _load_manifest(path: Path) -> tuple[list[str], dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "scene_label"}
        if required - set(reader.fieldnames or []):
            raise ValueError("Execution manifest lacks sample_id/scene_label")
        rows = list(reader)
    ids: list[str] = []
    scenes: dict[str, str] = {}
    for row in rows:
        sample_id = row["sample_id"].strip()
        scene = row["scene_label"].strip()
        if not sample_id or not scene or sample_id in scenes:
            raise ValueError("Execution manifest has invalid sample identity")
        ids.append(sample_id)
        scenes[sample_id] = scene
    if not ids:
        raise ValueError("Execution manifest is empty")
    return ids, scenes


def _load_csv_index(
    path: Path,
    key_fields: tuple[str, str],
) -> dict[tuple[str, str], dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row.get(key_fields[0], "").strip(), row.get(key_fields[1], "").strip())
        if not all(key) or key in result:
            raise ValueError(f"CSV index has malformed or duplicate key: {key}")
        result[key] = row
    return result


def _load_rgb(path: Path, expected_hash: str, label: str) -> tuple[np.ndarray, str]:
    actual_hash = require_sha256(path, expected_hash, label)
    with Image.open(path) as image:
        value = np.asarray(image.convert("RGB")).copy()
    if value.dtype != np.uint8 or value.shape != (768, 768, 3):
        raise ValueError(f"{label} must be 768x768 RGB uint8")
    return value, actual_hash


def score(
    *,
    manifest_path: Path,
    expected_manifest_sha256: str,
    collection_root: Path,
    collection_summary_path: Path,
    expected_collection_summary_sha256: str,
    prepared_root: Path,
    preparation_summary_path: Path,
    expected_preparation_summary_sha256: str,
    output_root: Path,
    allowed_write_root: Path,
) -> dict[str, object]:
    manifest_hash = require_sha256(
        manifest_path, expected_manifest_sha256, "execution manifest"
    )
    sample_ids, scenes = _load_manifest(manifest_path)
    expected_pairs = {
        (condition, sample_id)
        for sample_id in sample_ids
        for condition in CONDITIONS
    }

    collection_hash = require_sha256(
        collection_summary_path,
        expected_collection_summary_sha256,
        "collection summary",
    )
    collection = load_json_object(collection_summary_path, "collection summary")
    if (
        collection.get("schema_version") != "stereogenbench-g1-collection-v1"
        or collection.get("status") != "ACCOUNTED"
        or collection.get("expected_condition_sample_count") != len(expected_pairs)
    ):
        raise ValueError("Collection summary is not an exact ACCOUNTED set")
    index_path = collection_root / "collection_index.csv"
    failure_path = collection_root / "failures.csv"
    require_sha256(
        index_path,
        str(collection.get("collection_index_sha256")),
        "collection index",
    )
    require_sha256(
        failure_path,
        str(collection.get("failure_csv_sha256")),
        "collection failure ledger",
    )
    successes = _load_csv_index(index_path, ("condition", "sample_id"))
    inference_failures = _load_csv_index(
        failure_path, ("condition", "sample_id")
    )
    if set(successes) & set(inference_failures):
        raise ValueError("Collection success/failure sets overlap")
    if set(successes) | set(inference_failures) != expected_pairs:
        raise ValueError("Collection index and failures do not cover manifest")

    preparation_hash = require_sha256(
        preparation_summary_path,
        expected_preparation_summary_sha256,
        "preparation summary",
    )
    preparation = load_json_object(preparation_summary_path, "preparation summary")
    if (
        preparation.get("status") != "PASS"
        or preparation.get("manifest_sha256") != manifest_hash
        or preparation.get("prepared_count") != len(sample_ids)
    ):
        raise ValueError("RGB preparation is not a matching PASS")
    preparation_index_path = prepared_root / "preparation_index.csv"
    require_sha256(
        preparation_index_path,
        str(preparation.get("preparation_index_sha256")),
        "preparation index",
    )
    prepared_by_key = _load_csv_index(
        preparation_index_path, ("sample_id", "scene_label")
    )
    prepared_by_id = {sample_id: row for (sample_id, _), row in prepared_by_key.items()}
    if set(prepared_by_id) != set(sample_ids):
        raise ValueError("Prepared target set differs from execution manifest")

    output_root = resolve_under(allowed_write_root, output_root, "score root")
    if output_root.exists():
        raise FileExistsError(f"Refusing to reuse score root: {output_root}")
    output_root.mkdir(parents=True)

    provisional: dict[tuple[str, str], dict[str, object]] = {}
    score_failures: dict[tuple[str, str], dict[str, str]] = {}
    target_cache: dict[str, tuple[np.ndarray, str]] = {}
    for condition, sample_id in sorted(successes):
        stage = "resolve_prediction"
        try:
            row = successes[(condition, sample_id)]
            prediction_relative = Path(row["prediction_relpath"])
            if prediction_relative.is_absolute() or ".." in prediction_relative.parts:
                raise ValueError("Unsafe collected prediction path")
            prediction_path = resolve_under(
                collection_root,
                collection_root / prediction_relative,
                "collected prediction",
            )
            stage = "load_prediction"
            prediction, prediction_hash = _load_rgb(
                prediction_path,
                row["prediction_sha256"],
                "collected prediction",
            )
            if sample_id not in target_cache:
                prepared = prepared_by_id[sample_id]
                target_relative = Path(prepared["target_png_relpath"])
                if target_relative.is_absolute() or ".." in target_relative.parts:
                    raise ValueError("Unsafe prepared target path")
                target_path = resolve_under(
                    prepared_root,
                    prepared_root / target_relative,
                    "prepared target",
                )
                target_cache[sample_id] = _load_rgb(
                    target_path,
                    prepared["target_png_sha256"],
                    "prepared target",
                )
            target, target_hash = target_cache[sample_id]
            stage = "score"
            provisional[(condition, sample_id)] = {
                "condition": condition,
                "sample_id": sample_id,
                "scene_label": scenes[sample_id],
                "psnr": psnr_uint8(prediction, target),
                "ssim": ssim_uint8(prediction, target),
                "prediction_sha256": prediction_hash,
                "target_sha256": target_hash,
            }
        except Exception as error:
            score_failures[(condition, sample_id)] = {
                "condition": condition,
                "sample_id": sample_id,
                "stage": stage,
                "error_type": type(error).__name__,
                "error": safe_error_text(error),
            }

    actual_failures: dict[tuple[str, str], dict[str, str]] = {}
    for pair, row in inference_failures.items():
        actual_failures[pair] = {
            field: row[field].strip() for field in FAILURE_FIELDS
        }
    for pair, row in score_failures.items():
        actual_failures[pair] = row

    metric_rows: list[dict[str, object]] = []
    final_failures: list[dict[str, str]] = []
    excluded_samples: list[str] = []
    for sample_id in sample_ids:
        sample_pairs = [(condition, sample_id) for condition in CONDITIONS]
        failing = [pair for pair in sample_pairs if pair in actual_failures]
        if not failing and all(pair in provisional for pair in sample_pairs):
            metric_rows.extend(provisional[pair] for pair in sample_pairs)
            continue
        excluded_samples.append(sample_id)
        cause_labels = ",".join(condition for condition, _ in failing) or "unknown"
        for pair in sample_pairs:
            if pair in actual_failures:
                final_failures.append(actual_failures[pair])
            else:
                condition, _ = pair
                final_failures.append(
                    {
                        "condition": condition,
                        "sample_id": sample_id,
                        "stage": "paired_panel",
                        "error_type": "SymmetricPairedExclusion",
                        "error": (
                            "Excluded to preserve the predeclared symmetric "
                            f"six-condition panel; failing conditions={cause_labels}"
                        ),
                    }
                )

    metric_rows.sort(key=lambda row: (str(row["condition"]), str(row["sample_id"])))
    final_failures.sort(
        key=lambda row: (row["condition"], row["sample_id"])
    )
    metric_hash = write_csv_exclusive(
        output_root / "g1_metrics.csv",
        METRIC_FIELDS,
        metric_rows,
        allowed_write_root,
    )
    failure_hash = write_csv_exclusive(
        output_root / "g1_failures.csv",
        FAILURE_FIELDS,
        final_failures,
        allowed_write_root,
    )
    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "manifest_sha256": manifest_hash,
        "collection_summary_sha256": collection_hash,
        "preparation_summary_sha256": preparation_hash,
        "expected_sample_count": len(sample_ids),
        "paired_success_sample_count": len(sample_ids) - len(excluded_samples),
        "paired_excluded_sample_count": len(excluded_samples),
        "paired_excluded_sample_ids": excluded_samples,
        "metric_row_count": len(metric_rows),
        "failure_row_count": len(final_failures),
        "symmetric_missing_sets_enforced": True,
        "metric_csv_sha256": metric_hash,
        "failure_csv_sha256": failure_hash,
        "target_preprocessing": (
            "frozen StereoSpace-aligned 768x768 PIL LANCZOS resize and "
            "integer center crop; no scorer-side resize"
        ),
    }
    summary_hash = write_json_exclusive(
        output_root / "score_summary.json",
        summary,
        allowed_write_root,
    )
    summary["score_summary_sha256"] = summary_hash
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--collection-summary", type=Path, required=True)
    parser.add_argument("--expected-collection-summary-sha256", required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--preparation-summary", type=Path, required=True)
    parser.add_argument("--expected-preparation-summary-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = score(
        manifest_path=args.manifest,
        expected_manifest_sha256=args.expected_manifest_sha256,
        collection_root=args.collection_root,
        collection_summary_path=args.collection_summary,
        expected_collection_summary_sha256=args.expected_collection_summary_sha256,
        prepared_root=args.prepared_root,
        preparation_summary_path=args.preparation_summary,
        expected_preparation_summary_sha256=args.expected_preparation_summary_sha256,
        output_root=args.output_root,
        allowed_write_root=args.allowed_write_root,
    )
    print(result["score_summary_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
