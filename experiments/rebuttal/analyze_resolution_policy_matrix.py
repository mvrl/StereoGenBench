#!/usr/bin/env python3
"""Audit and summarize the frozen resolution scoring-policy matrix.

This analyzer is deliberately diagnostic.  Formal confirmatory scorer-grid
decisions remain in ``validate_resolution_decision.py``.  The tool enforces the
matrix claim boundary: only cells explicitly marked cross-method-valid receive
an inter-method gap; prediction-native and method-conditioned-GT cells receive
within-method deltas only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = "stereogenbench-resolution-policy-analysis-v1"
REFERENCE_VARIANT = "direct_common__832x480__stretch__bicubic"
METRICS = ("psnr", "ssim")
MARGINS = {"psnr": 0.5, "ssim": 0.005}
REQUIRED_COLUMNS = {
    "method",
    "variant",
    "protocol",
    "comparison_scope",
    "cross_method_ranking_valid",
    "claim_role",
    "adapter",
    "interpolation",
    "scientific_interpolation_valid",
    "interpolation_validity_reason",
    "sample_id",
    "scene_label",
    "score_width",
    "score_height",
    "metric_reporting_policy",
    "psnr_masked",
    "ssim_masked",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str | None, label: str) -> str:
    actual = sha256_file(path)
    if expected is not None and actual != expected.lower():
        raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def parse_bool(value: str, label: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{label} must be true or false")


def finite_float(value: str, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not numeric") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} is non-finite")
    return result


def bootstrap_mean_ci(
    values: np.ndarray,
    indices: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    if values.ndim != 1 or values.size < 2:
        raise ValueError("bootstrap values must contain at least two scenes")
    draws = values[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return (
        float(values.mean()),
        float(np.quantile(draws, tail)),
        float(np.quantile(draws, 1.0 - tail)),
    )


def atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    fields = list(rows[0]) if rows else [
        "metric",
        "variant",
        "protocol",
        "adapter",
        "interpolation",
        "n_common_scenes",
        "method_a",
        "method_b",
        "method_a_mean",
        "method_b_mean",
        "gap_mean",
        "gap_ci_low",
        "gap_ci_high",
        "did_vs_reference_mean",
        "did_vs_reference_ci_low",
        "did_vs_reference_ci_high",
        "point_reversal_vs_reference",
        "did_equivalence_supported",
    ]
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_markdown(
    path: Path,
    *,
    status: str,
    cross_rows: list[dict[str, object]],
    within_count: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    lines = [
        "# Resolution policy matrix analysis",
        "",
        f"Status: `{status}`.",
        "",
        (
            "Cross-method rows are emitted only for common-grid protocols. "
            "Prediction-native and method-conditioned-GT protocols are "
            "within-method diagnostics and are excluded from ranking."
        ),
        "",
        f"Cross-method diagnostic contrasts: {len(cross_rows)}.",
        f"Within-method diagnostic contrasts: {within_count}.",
        "",
        "| Metric | Variant | Gap | 95% CI | DiD vs canonical | 95% CI |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in cross_rows:
        lines.append(
            "| {metric} | {variant} | {gap_mean:.6f} | "
            "[{gap_ci_low:.6f}, {gap_ci_high:.6f}] | "
            "{did_vs_reference_mean:.6f} | "
            "[{did_vs_reference_ci_low:.6f}, "
            "{did_vs_reference_ci_high:.6f}] |".format(**row)
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def analyze(args: argparse.Namespace) -> dict[str, object]:
    input_csv = args.input_csv.resolve()
    summary_path = args.summary_json.resolve()
    failure_path = args.failure_csv.resolve()
    input_hash = require_hash(
        input_csv, args.expected_input_sha256, "policy-matrix CSV"
    )
    summary_hash = require_hash(
        summary_path, args.expected_summary_sha256, "policy-matrix summary"
    )
    failure_hash = require_hash(
        failure_path, args.expected_failure_sha256, "policy-matrix failures"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        not isinstance(summary, dict)
        or summary.get("schema_version")
        != "stereogenbench-resolution-policy-matrix-v1"
        or summary.get("output_csv_sha256") != input_hash
        or summary.get("failure_csv_sha256") != failure_hash
        or summary.get("matrix_definition", {}).get("canonical_reference_cell")
        != REFERENCE_VARIANT
    ):
        raise ValueError("policy-matrix summary binding mismatch")
    methods = list(summary.get("methods", []))
    if len(methods) != 2 or len(set(methods)) != 2:
        raise ValueError("this diagnostic analyzer requires exactly two methods")
    method_a, method_b = methods

    with failure_path.open("r", encoding="utf-8-sig", newline="") as stream:
        failure_rows = list(csv.DictReader(stream))
    if len(failure_rows) != int(summary.get("failure_count", -1)):
        raise ValueError("failure-ledger count mismatch")

    scene_values: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    variant_meta: dict[str, dict[str, object]] = {}
    method_variant_size: dict[tuple[str, str], tuple[int, int]] = {}
    variant_scientific_validity: dict[str, bool] = {}
    variant_exclusion_reasons: dict[str, set[str]] = defaultdict(set)
    observed_keys: set[tuple[str, str, str]] = set()
    row_count = 0
    with input_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        if not REQUIRED_COLUMNS <= fields:
            raise ValueError(
                f"policy-matrix CSV missing columns: {sorted(REQUIRED_COLUMNS - fields)}"
            )
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            variant = row["variant"].strip()
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            key = (method, variant, sample_id)
            if method not in methods or not variant or not sample_id or not scene:
                raise ValueError(f"invalid identifier at row {row_number}")
            if key in observed_keys:
                raise ValueError(f"duplicate method/variant/sample at row {row_number}")
            observed_keys.add(key)
            cross_valid = parse_bool(
                row["cross_method_ranking_valid"],
                f"cross_method_ranking_valid row {row_number}",
            )
            score_size = (int(row["score_width"]), int(row["score_height"]))
            if score_size[0] <= 0 or score_size[1] <= 0:
                raise ValueError(f"invalid score size at row {row_number}")
            metadata = {
                "protocol": row["protocol"].strip(),
                "comparison_scope": row["comparison_scope"].strip(),
                "cross_method_ranking_valid": cross_valid,
                "claim_role": row["claim_role"].strip(),
                "adapter": row["adapter"].strip(),
                "interpolation": row["interpolation"].strip(),
                "metric_reporting_policy": row[
                    "metric_reporting_policy"
                ].strip(),
            }
            if variant in variant_meta and variant_meta[variant] != metadata:
                raise ValueError(f"variant metadata mismatch: {variant}")
            variant_meta[variant] = metadata
            scientific_valid = parse_bool(
                row["scientific_interpolation_valid"],
                f"scientific_interpolation_valid row {row_number}",
            )
            variant_scientific_validity[variant] = (
                variant_scientific_validity.get(variant, True)
                and scientific_valid
            )
            if not scientific_valid:
                reason = row["interpolation_validity_reason"].strip()
                if not reason:
                    raise ValueError(
                        f"missing interpolation exclusion reason at row "
                        f"{row_number}"
                    )
                variant_exclusion_reasons[variant].add(reason)
            size_key = (method, variant)
            if (
                size_key in method_variant_size
                and method_variant_size[size_key] != score_size
            ):
                raise ValueError(
                    f"method/variant score-size mismatch: {method}/{variant}"
                )
            method_variant_size[size_key] = score_size
            for metric in METRICS:
                value = finite_float(
                    row[f"{metric}_masked"], f"{metric}_masked row {row_number}"
                )
                scene_values[(method, variant, metric)][scene].append(value)
            row_count += 1

    if row_count != int(summary.get("successful_row_count", -1)):
        raise ValueError("successful-row count mismatch")
    if (
        row_count + len(failure_rows)
        != int(summary.get("expected_row_count", -1))
    ):
        raise ValueError("expected = success + failure accounting mismatch")
    if REFERENCE_VARIANT not in variant_meta:
        raise ValueError("canonical reference variant is missing")
    for variant, metadata in variant_meta.items():
        if not bool(metadata["cross_method_ranking_valid"]):
            continue
        observed_sizes = [
            method_variant_size[(method, variant)]
            for method in methods
            if (method, variant) in method_variant_size
        ]
        if len(observed_sizes) == len(methods) and len(set(observed_sizes)) != 1:
            raise ValueError(
                f"cross-method variant has unequal score grids: {variant}"
            )

    scene_means: dict[tuple[str, str, str], dict[str, float]] = {}
    for key, scenes in scene_values.items():
        scene_means[key] = {
            scene: float(np.mean(values)) for scene, values in scenes.items()
        }

    all_scenes = sorted(
        set(scene_means[(method_a, REFERENCE_VARIANT, "psnr")])
        & set(scene_means[(method_b, REFERENCE_VARIANT, "psnr")])
    )
    if len(all_scenes) < 2:
        raise ValueError("fewer than two common reference scenes")
    rng = np.random.default_rng(args.seed)
    bootstrap_indices = rng.integers(
        0, len(all_scenes), size=(args.bootstrap_iterations, len(all_scenes))
    )

    cross_rows: list[dict[str, object]] = []
    within_rows: list[dict[str, object]] = []
    for metric in METRICS:
        reference_a = scene_means[(method_a, REFERENCE_VARIANT, metric)]
        reference_b = scene_means[(method_b, REFERENCE_VARIANT, metric)]
        reference_gap = np.array(
            [reference_a[scene] - reference_b[scene] for scene in all_scenes],
            dtype=np.float64,
        )
        reference_gap_mean = float(reference_gap.mean())
        for variant in sorted(variant_meta):
            metadata = variant_meta[variant]
            if not variant_scientific_validity.get(variant, False):
                continue
            for method in methods:
                if (method, variant) not in method_variant_size:
                    continue
                score_width, score_height = method_variant_size[(method, variant)]
                candidate = scene_means.get((method, variant, metric), {})
                reference = scene_means[(method, REFERENCE_VARIANT, metric)]
                common = [
                    scene for scene in all_scenes
                    if scene in candidate and scene in reference
                ]
                if len(common) < 2:
                    continue
                delta = np.array(
                    [candidate[scene] - reference[scene] for scene in common],
                    dtype=np.float64,
                )
                local_indices = (
                    bootstrap_indices
                    if len(common) == len(all_scenes)
                    else rng.integers(
                        0,
                        len(common),
                        size=(args.bootstrap_iterations, len(common)),
                    )
                )
                delta_mean, delta_low, delta_high = bootstrap_mean_ci(
                    delta, local_indices
                )
                margin = MARGINS[metric]
                within_rows.append(
                    {
                        "metric": metric,
                        "method": method,
                        "variant": variant,
                        **metadata,
                        "score_width": score_width,
                        "score_height": score_height,
                        "n_common_scenes": len(common),
                        "delta_vs_reference_mean": delta_mean,
                        "delta_vs_reference_ci_low": delta_low,
                        "delta_vs_reference_ci_high": delta_high,
                        "equivalence_margin": margin,
                        "equivalence_supported": (
                            delta_low >= -margin and delta_high <= margin
                        ),
                    }
                )

            if not bool(metadata["cross_method_ranking_valid"]):
                continue
            values_a = scene_means.get((method_a, variant, metric), {})
            values_b = scene_means.get((method_b, variant, metric), {})
            common = [
                scene for scene in all_scenes
                if scene in values_a and scene in values_b
            ]
            if len(common) < 2:
                continue
            a = np.array([values_a[scene] for scene in common], dtype=np.float64)
            b = np.array([values_b[scene] for scene in common], dtype=np.float64)
            gap = a - b
            reference_for_common = np.array(
                [
                    reference_a[scene] - reference_b[scene]
                    for scene in common
                ],
                dtype=np.float64,
            )
            did = gap - reference_for_common
            local_indices = (
                bootstrap_indices
                if len(common) == len(all_scenes)
                else rng.integers(
                    0,
                    len(common),
                    size=(args.bootstrap_iterations, len(common)),
                )
            )
            gap_mean, gap_low, gap_high = bootstrap_mean_ci(gap, local_indices)
            did_mean, did_low, did_high = bootstrap_mean_ci(did, local_indices)
            margin = MARGINS[metric]
            score_width, score_height = method_variant_size[(method_a, variant)]
            cross_rows.append(
                {
                    "metric": metric,
                    "variant": variant,
                    "protocol": metadata["protocol"],
                    "adapter": metadata["adapter"],
                    "interpolation": metadata["interpolation"],
                    "score_width": score_width,
                    "score_height": score_height,
                    "n_common_scenes": len(common),
                    "method_a": method_a,
                    "method_b": method_b,
                    "method_a_mean": float(a.mean()),
                    "method_b_mean": float(b.mean()),
                    "gap_mean": gap_mean,
                    "gap_ci_low": gap_low,
                    "gap_ci_high": gap_high,
                    "reference_gap_mean": reference_gap_mean,
                    "did_vs_reference_mean": did_mean,
                    "did_vs_reference_ci_low": did_low,
                    "did_vs_reference_ci_high": did_high,
                    "equivalence_margin": margin,
                    "point_reversal_vs_reference": (
                        gap_mean * reference_gap_mean < 0.0
                    ),
                    "did_equivalence_supported": (
                        did_low >= -margin and did_high <= margin
                    ),
                }
            )

    complete = (
        not failure_rows
        and summary.get("status") == "complete"
        and bool(summary.get("cell_accounting_complete"))
    )
    status = "COMPLETE_DIAGNOSTIC" if complete else "PARTIAL_DIAGNOSTIC"
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_scope": (
            "descriptive scoring-policy sensitivity; formal Stage A decisions "
            "are separate"
        ),
        "reference_variant": REFERENCE_VARIANT,
        "methods": methods,
        "metrics": list(METRICS),
        "bootstrap": {
            "unit": "scene",
            "iterations": args.bootstrap_iterations,
            "seed": args.seed,
            "confidence_level": 0.95,
            "multiplicity": (
                "none; diagnostic intervals only. Confirmatory scorer-grid "
                "contrasts use the frozen decision validator."
            ),
        },
        "accounting": {
            "expected_rows": int(summary["expected_row_count"]),
            "successful_rows": row_count,
            "failure_rows": len(failure_rows),
            "variant_count": len(variant_meta),
            "cross_method_contrast_count": len(cross_rows),
            "within_method_contrast_count": len(within_rows),
            "scientifically_excluded_variant_count": sum(
                not valid for valid in variant_scientific_validity.values()
            ),
        },
        "scientifically_excluded_variants": [
            {
                "variant": variant,
                "reasons": sorted(variant_exclusion_reasons.get(variant, set())),
            }
            for variant, valid in sorted(variant_scientific_validity.items())
            if not valid
        ],
        "claim_boundaries": [
            (
                "Only rows whose frozen cross_method_ranking_valid field is "
                "true receive an inter-method gap."
            ),
            (
                "Prediction-native and method-conditioned-GT protocols are "
                "within-method diagnostics only."
            ),
            (
                "Letterbox uses masked metrics; unmasked padding diagnostics "
                "are excluded."
            ),
            (
                "Diagnostic 95% intervals are unadjusted and cannot replace "
                "the confirmatory Stage A decision."
            ),
            (
                "AREA cells containing any upsampling step remain in raw "
                "evidence as code negative controls and receive no scientific "
                "contrast."
            ),
        ],
        "provenance": {
            "input_csv": str(input_csv),
            "input_csv_sha256": input_hash,
            "summary_json": str(summary_path),
            "summary_json_sha256": summary_hash,
            "failure_csv": str(failure_path),
            "failure_csv_sha256": failure_hash,
        },
        "cross_method": cross_rows,
        "within_method": within_rows,
    }
    atomic_json(args.output_json.resolve(), report)
    atomic_csv(args.output_csv.resolve(), cross_rows)
    atomic_markdown(
        args.output_md.resolve(),
        status=status,
        cross_rows=cross_rows,
        within_count=len(within_rows),
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--expected-summary-sha256")
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--expected-failure-sha256")
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.bootstrap_iterations < 100:
        raise ValueError("bootstrap iterations must be at least 100")
    report = analyze(args)
    print(json.dumps(report["accounting"], sort_keys=True))


if __name__ == "__main__":
    main()
