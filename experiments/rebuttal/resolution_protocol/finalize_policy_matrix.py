#!/usr/bin/env python3
"""Fail-closed completion record for the exhaustive scoring-policy matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_METHODS = {"GenStereo", "ZeroStereo"}
EXPECTED_SAMPLES = 833
EXPECTED_VARIANTS_PER_METHOD = 72
EXPECTED_ROWS = (
    len(EXPECTED_METHODS) * EXPECTED_SAMPLES * EXPECTED_VARIANTS_PER_METHOD
)
REFERENCE_VARIANT = "direct_common__832x480__stretch__bicubic"
EXPECTED_WORKING_SIZES = {
    "GenStereo": (768, 768),
    "ZeroStereo": (1280, 1280),
}
EXPECTED_NATIVE_SIZES = dict(EXPECTED_WORKING_SIZES)
TARGET_NATIVE_SIZE = (1280, 1280)
ADAPTERS = (
    "stretch",
    "center_crop_to_target_aspect",
    "aspect_fit_letterbox_valid_mask",
)
INTERPOLATIONS = ("bicubic", "area", "bilinear", "lanczos")
COMMON_GRIDS = ("416x240", "624x360", "832x480")
PROTOCOLS = (
    "prediction_native",
    "gt_native_1280",
    "gt_via_working_to_832",
)
RAW_FIELDS = {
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
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
    "prediction_root",
    "prediction_relpath",
    "prediction_container_sha256",
    "prediction_decoded_rgb_sha256",
    "prediction_native_width",
    "prediction_native_height",
    "target_rgb_relpath",
    "target_container_sha256",
    "target_decoded_rgb_sha256",
    "target_native_width",
    "target_native_height",
    "working_width",
    "working_height",
    "score_width",
    "score_height",
    "prediction_transform_json",
    "target_transform_json",
    "prediction_scored_rgb_sha256",
    "target_scored_rgb_sha256",
    "valid_mask_sha256",
    "valid_pixel_count",
    "total_pixel_count",
    "valid_pixel_fraction",
    "valid_ssim_window_count",
    "total_ssim_window_count",
    "metric_reporting_policy",
    "psnr_masked",
    "ssim_masked",
    "psnr_unmasked",
    "ssim_unmasked",
}
FAILURE_FIELDS = {
    "method",
    "variant",
    "protocol",
    "sample_id",
    "stage",
    "error_type",
    "error",
}
EXPECTED_EXCLUDED_VARIANTS = {
    "direct_common__832x480__stretch__area",
    "direct_common__832x480__center_crop_to_target_aspect__area",
    "gt_native_1280__stretch__area",
    "gt_native_1280__center_crop_to_target_aspect__area",
    "gt_native_1280__aspect_fit_letterbox_valid_mask__area",
    "gt_via_working_to_832__stretch__area",
    "gt_via_working_to_832__center_crop_to_target_aspect__area",
}
EXPECTED_CROSS_FIELDS = (
    "metric",
    "variant",
    "protocol",
    "adapter",
    "interpolation",
    "score_width",
    "score_height",
    "n_common_scenes",
    "method_a",
    "method_b",
    "method_a_mean",
    "method_b_mean",
    "gap_mean",
    "gap_ci_low",
    "gap_ci_high",
    "reference_gap_mean",
    "did_vs_reference_mean",
    "did_vs_reference_ci_low",
    "did_vs_reference_ci_high",
    "equivalence_margin",
    "point_reversal_vs_reference",
    "did_equivalence_supported",
)
EXPECTED_WITHIN_FIELDS = {
    "metric",
    "method",
    "variant",
    "protocol",
    "comparison_scope",
    "cross_method_ranking_valid",
    "claim_role",
    "adapter",
    "interpolation",
    "metric_reporting_policy",
    "score_width",
    "score_height",
    "n_common_scenes",
    "delta_vs_reference_mean",
    "delta_vs_reference_ci_low",
    "delta_vs_reference_ci_high",
    "equivalence_margin",
    "equivalence_supported",
}


def expected_variants() -> dict[str, tuple[str, str, str]]:
    result = {}
    for grid in COMMON_GRIDS:
        for adapter in ADAPTERS:
            for interpolation in INTERPOLATIONS:
                variant = (
                    f"direct_common__{grid}__{adapter}__{interpolation}"
                )
                result[variant] = ("direct_common", adapter, interpolation)
    for protocol in PROTOCOLS:
        for adapter in ADAPTERS:
            for interpolation in INTERPOLATIONS:
                variant = f"{protocol}__{adapter}__{interpolation}"
                result[variant] = (protocol, adapter, interpolation)
    if len(result) != EXPECTED_VARIANTS_PER_METHOD:
        raise AssertionError("internal policy-variant universe mismatch")
    return result


EXPECTED_VARIANTS = expected_variants()


def expected_transform(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    adapter: str,
    interpolation: str,
) -> dict[str, object]:
    common: dict[str, object] = {
        "adapter": adapter,
        "interpolation": interpolation,
        "source_width": source_width,
        "source_height": source_height,
        "target_width": target_width,
        "target_height": target_height,
    }
    if (source_width, source_height) == (target_width, target_height):
        return {**common, "operation": "identity"}
    if adapter == "stretch":
        return {
            **common,
            "operation": "anisotropic_resize",
            "scale_x": target_width / source_width,
            "scale_y": target_height / source_height,
        }
    if adapter == "center_crop_to_target_aspect":
        source_aspect = source_width / source_height
        target_aspect = target_width / target_height
        if source_aspect > target_aspect:
            crop_height = source_height
            crop_width = max(
                1,
                min(
                    source_width,
                    int(math.floor(source_height * target_aspect)),
                ),
            )
        else:
            crop_width = source_width
            crop_height = max(
                1,
                min(
                    source_height,
                    int(math.floor(source_width / target_aspect)),
                ),
            )
        left = (source_width - crop_width) // 2
        top = (source_height - crop_height) // 2
        return {
            **common,
            "operation": "integer_center_crop_then_resize",
            "crop_left": left,
            "crop_top": top,
            "crop_width": crop_width,
            "crop_height": crop_height,
            "scale_x": target_width / crop_width,
            "scale_y": target_height / crop_height,
        }
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(
        1, min(target_width, int(round(source_width * scale)))
    )
    resized_height = max(
        1, min(target_height, int(round(source_height * scale)))
    )
    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2
    return {
        **common,
        "operation": "aspect_fit_resize_then_zero_letterbox",
        "uniform_scale": scale,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "pad_left": left,
        "pad_right": target_width - resized_width - left,
        "pad_top": top,
        "pad_bottom": target_height - resized_height - top,
        "mask_semantics": "true only for nonpadding source support",
    }


def transform_has_upsampling(value: dict[str, object]) -> bool:
    steps = value.get("steps")
    if isinstance(steps, list):
        return any(
            transform_has_upsampling(step)
            for step in steps
            if isinstance(step, dict)
        )
    if value.get("operation") == "identity":
        return False
    return any(
        isinstance(value.get(field), (int, float))
        and float(value[field]) > 1.0 + 1e-12
        for field in ("scale_x", "scale_y", "uniform_scale")
    )


def expected_semantics(
    method: str, variant: str
) -> dict[str, object]:
    protocol, adapter, interpolation = EXPECTED_VARIANTS[variant]
    working_width, working_height = EXPECTED_WORKING_SIZES[method]
    native_width, native_height = EXPECTED_NATIVE_SIZES[method]
    if protocol == "direct_common":
        grid = variant.split("__", 2)[1]
        score_width, score_height = map(int, grid.split("x"))
    elif protocol == "prediction_native":
        score_width, score_height = native_width, native_height
    elif protocol == "gt_native_1280":
        score_width, score_height = TARGET_NATIVE_SIZE
    else:
        score_width, score_height = 832, 480
    prediction_transform = expected_transform(
        native_width,
        native_height,
        score_width,
        score_height,
        adapter,
        interpolation,
    )
    if protocol == "gt_via_working_to_832":
        target_transform: dict[str, object] = {
            "operation": "method_conditioned_two_stage_gt_chain",
            "steps": [
                expected_transform(
                    TARGET_NATIVE_SIZE[0],
                    TARGET_NATIVE_SIZE[1],
                    working_width,
                    working_height,
                    adapter,
                    interpolation,
                ),
                expected_transform(
                    working_width,
                    working_height,
                    score_width,
                    score_height,
                    adapter,
                    interpolation,
                ),
            ],
        }
    else:
        target_transform = expected_transform(
            TARGET_NATIVE_SIZE[0],
            TARGET_NATIVE_SIZE[1],
            score_width,
            score_height,
            adapter,
            interpolation,
        )
    cross_valid = protocol in {"direct_common", "gt_native_1280"}
    scope = {
        "direct_common": "cross_method_scorer_policy_sensitivity",
        "gt_native_1280": "cross_method_shared_gt_grid_sensitivity",
        "prediction_native": "within_method_only",
        "gt_via_working_to_832": "method_conditioned_diagnostic_only",
    }[protocol]
    claim_role = (
        "canonical_reference_reproduction"
        if variant == REFERENCE_VARIANT
        else "sensitivity_or_diagnostic"
    )
    scientific_valid = not (
        interpolation == "area"
        and (
            transform_has_upsampling(prediction_transform)
            or transform_has_upsampling(target_transform)
        )
    )
    return {
        "protocol": protocol,
        "adapter": adapter,
        "interpolation": interpolation,
        "comparison_scope": scope,
        "cross_method_ranking_valid": str(cross_valid).lower(),
        "claim_role": claim_role,
        "working_width": working_width,
        "working_height": working_height,
        "prediction_native_width": native_width,
        "prediction_native_height": native_height,
        "target_native_width": TARGET_NATIVE_SIZE[0],
        "target_native_height": TARGET_NATIVE_SIZE[1],
        "score_width": score_width,
        "score_height": score_height,
        "prediction_transform": prediction_transform,
        "target_transform": target_transform,
        "scientific_interpolation_valid": str(scientific_valid).lower(),
        "interpolation_validity_reason": (
            "valid_for_scientific_sensitivity"
            if scientific_valid
            else "area_with_upsampling_is_code_negative_control_only"
        ),
        "metric_reporting_policy": (
            "masked_primary_unmasked_padding_diagnostic"
            if adapter == "aspect_fit_letterbox_valid_mask"
            else "masked_equals_unmasked_full_valid_canvas"
        ),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path, label: str) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def manifest_records(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "sample_id",
            "pair_id",
            "scene_label",
            "frame_index",
            "baseline_cm",
            "baseline_bin_cm",
            "target_rgb_relpath",
        }
        if not required <= set(reader.fieldnames or []):
            raise ValueError("manifest is missing policy metadata")
        rows = list(reader)
    values = [row["sample_id"].strip() for row in rows]
    if (
        len(values) != EXPECTED_SAMPLES
        or len(set(values)) != EXPECTED_SAMPLES
        or any(not value for value in values)
        or len({row["scene_label"].strip() for row in rows}) != 281
    ):
        raise ValueError(
            "manifest must contain exactly 833 unique samples and 281 scenes"
        )
    return {
        row["sample_id"].strip(): {
            "pair_id": row["pair_id"].strip(),
            "scene_label": row["scene_label"].strip(),
            "frame_index": str(int(row["frame_index"])),
            "baseline_cm": str(float(row["baseline_cm"])),
            "baseline_bin_cm": row["baseline_bin_cm"].strip(),
            "target_rgb_relpath": row["target_rgb_relpath"].strip(),
        }
        for row in rows
    }


def validate_failure_csv(path: Path) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != FAILURE_FIELDS:
            raise ValueError("policy failure-ledger schema mismatch")
        if any(True for _ in reader):
            raise ValueError("policy failure ledger is not empty")


def validate_raw_csv(
    path: Path, manifest: dict[str, dict[str, str]]
) -> int:
    samples = set(manifest)
    expected_keys = {
        (method, variant, sample)
        for method in EXPECTED_METHODS
        for variant in EXPECTED_VARIANTS
        for sample in samples
    }
    observed = set()
    target_provenance: dict[str, tuple[str, ...]] = {}
    prediction_provenance: dict[tuple[str, str], tuple[str, ...]] = {}
    method_roots: dict[str, str] = {}
    hash_fields = (
        "prediction_container_sha256",
        "prediction_decoded_rgb_sha256",
        "target_container_sha256",
        "target_decoded_rgb_sha256",
        "prediction_scored_rgb_sha256",
        "target_scored_rgb_sha256",
        "valid_mask_sha256",
    )
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != RAW_FIELDS:
            raise ValueError("policy raw CSV schema mismatch")
        for row_number, row in enumerate(reader, start=2):
            key = (
                row["method"].strip(),
                row["variant"].strip(),
                row["sample_id"].strip(),
            )
            if key not in expected_keys or key in observed:
                raise ValueError(
                    f"unexpected or duplicate policy key at row {row_number}"
                )
            observed.add(key)
            semantic = expected_semantics(key[0], key[1])
            exact_semantic_fields = (
                "protocol",
                "comparison_scope",
                "cross_method_ranking_valid",
                "claim_role",
                "adapter",
                "interpolation",
                "scientific_interpolation_valid",
                "interpolation_validity_reason",
                "metric_reporting_policy",
            )
            if any(
                row[field].strip() != str(semantic[field])
                for field in exact_semantic_fields
            ):
                raise ValueError(f"policy metadata mismatch at row {row_number}")
            integer_semantic_fields = (
                "prediction_native_width",
                "prediction_native_height",
                "target_native_width",
                "target_native_height",
                "working_width",
                "working_height",
                "score_width",
                "score_height",
            )
            if any(
                int(row[field]) != semantic[field]
                for field in integer_semantic_fields
            ):
                raise ValueError(
                    f"policy geometry mismatch at row {row_number}"
                )
            try:
                prediction_transform = json.loads(
                    row["prediction_transform_json"]
                )
                target_transform = json.loads(row["target_transform_json"])
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"malformed transform JSON at row {row_number}"
                ) from error
            if (
                prediction_transform != semantic["prediction_transform"]
                or target_transform != semantic["target_transform"]
            ):
                raise ValueError(
                    f"policy transform mismatch at row {row_number}"
                )
            manifest_row = manifest[key[2]]
            for field in (
                "pair_id",
                "scene_label",
                "frame_index",
                "baseline_bin_cm",
                "target_rgb_relpath",
            ):
                if row[field].strip() != manifest_row[field]:
                    raise ValueError(
                        f"manifest metadata mismatch at row {row_number}"
                    )
            if float(row["baseline_cm"]) != float(
                manifest_row["baseline_cm"]
            ):
                raise ValueError(
                    f"manifest baseline mismatch at row {row_number}"
                )
            if any(
                not re.fullmatch(r"[0-9a-f]{64}", row[field].strip())
                for field in hash_fields
            ):
                raise ValueError(
                    f"invalid provenance hash at row {row_number}"
                )
            if (
                not row["prediction_root"].strip()
                or not row["prediction_relpath"].strip()
            ):
                raise ValueError(
                    f"missing prediction provenance at row {row_number}"
                )
            root = row["prediction_root"].strip()
            if key[0] in method_roots and method_roots[key[0]] != root:
                raise ValueError(
                    f"prediction root changed at row {row_number}"
                )
            method_roots[key[0]] = root
            target_record = (
                row["target_rgb_relpath"].strip(),
                row["target_container_sha256"].strip(),
                row["target_decoded_rgb_sha256"].strip(),
                row["target_native_width"].strip(),
                row["target_native_height"].strip(),
            )
            if (
                key[2] in target_provenance
                and target_provenance[key[2]] != target_record
            ):
                raise ValueError(
                    f"target provenance changed at row {row_number}"
                )
            target_provenance[key[2]] = target_record
            prediction_record = (
                root,
                row["prediction_relpath"].strip(),
                row["prediction_container_sha256"].strip(),
                row["prediction_decoded_rgb_sha256"].strip(),
                row["prediction_native_width"].strip(),
                row["prediction_native_height"].strip(),
            )
            prediction_key = (key[0], key[2])
            if (
                prediction_key in prediction_provenance
                and prediction_provenance[prediction_key]
                != prediction_record
            ):
                raise ValueError(
                    f"prediction provenance changed at row {row_number}"
                )
            prediction_provenance[prediction_key] = prediction_record
            numeric_metrics = {}
            for metric in (
                "psnr_masked",
                "ssim_masked",
                "psnr_unmasked",
                "ssim_unmasked",
            ):
                numeric_metrics[metric] = float(row[metric])
                if not math.isfinite(numeric_metrics[metric]):
                    raise ValueError(
                        f"non-finite policy metric at row {row_number}"
                    )
            if (
                not -1.0 <= numeric_metrics["ssim_masked"] <= 1.0
                or not -1.0 <= numeric_metrics["ssim_unmasked"] <= 1.0
            ):
                raise ValueError(f"invalid SSIM at row {row_number}")
            score_width = int(semantic["score_width"])
            score_height = int(semantic["score_height"])
            valid_pixels = int(row["valid_pixel_count"])
            total_pixels = int(row["total_pixel_count"])
            valid_windows = int(row["valid_ssim_window_count"])
            total_windows = int(row["total_ssim_window_count"])
            valid_fraction = float(row["valid_pixel_fraction"])
            if (
                total_pixels != score_width * score_height
                or not 0 < valid_pixels <= total_pixels
                or valid_fraction != valid_pixels / total_pixels
                or total_windows != (score_width - 6) * (score_height - 6)
                or not 0 < valid_windows <= total_windows
            ):
                raise ValueError(
                    f"valid-mask accounting mismatch at row {row_number}"
                )
            if semantic["adapter"] != "aspect_fit_letterbox_valid_mask" and (
                valid_pixels != total_pixels
                or valid_windows != total_windows
                or numeric_metrics["psnr_masked"]
                != numeric_metrics["psnr_unmasked"]
                or numeric_metrics["ssim_masked"]
                != numeric_metrics["ssim_unmasked"]
            ):
                raise ValueError(
                    f"full-canvas metric mismatch at row {row_number}"
                )
    if observed != expected_keys:
        raise ValueError("policy raw CSV is not the exact Cartesian panel")
    if (
        set(method_roots) != EXPECTED_METHODS
        or set(target_provenance) != samples
        or set(prediction_provenance)
        != {
            (method, sample)
            for method in EXPECTED_METHODS
            for sample in samples
        }
    ):
        raise ValueError("policy raw provenance panel is incomplete")
    return len(observed)


def scalar_matches_csv(text: str, value: object) -> bool:
    if isinstance(value, bool):
        return text == str(value)
    if isinstance(value, int):
        try:
            return int(text) == value
        except ValueError:
            return False
    if isinstance(value, float):
        try:
            parsed = float(text)
        except ValueError:
            return False
        return math.isfinite(parsed) and parsed == value
    return text == str(value)


def bind_cross_csv(
    path: Path, expected_rows: list[dict[str, object]]
) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or []) != EXPECTED_CROSS_FIELDS:
            raise ValueError("policy analysis CSV schema mismatch")
        rows = list(reader)
    if len(rows) != len(expected_rows):
        raise ValueError("policy analysis CSV row-count mismatch")
    for index, (observed, expected) in enumerate(
        zip(rows, expected_rows), start=2
    ):
        if set(expected) != set(EXPECTED_CROSS_FIELDS) or any(
            not scalar_matches_csv(observed[field], expected[field])
            for field in EXPECTED_CROSS_FIELDS
        ):
            raise ValueError(
                f"policy analysis CSV/JSON mismatch at row {index}"
            )


def bind_analysis_markdown(
    path: Path,
    status: str,
    cross_rows: list[dict[str, object]],
    within_count: int,
) -> None:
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
    if path.read_text(encoding="utf-8") != "\n".join(lines) + "\n":
        raise ValueError("policy analysis Markdown/JSON mismatch")


def validate_contrast_rows(
    cross_rows: list[dict[str, object]],
    within_rows: list[dict[str, object]],
) -> None:
    metrics = ("psnr", "ssim")
    margins = {"psnr": 0.5, "ssim": 0.005}
    valid_variants = {
        variant
        for variant in EXPECTED_VARIANTS
        if all(
            expected_semantics(method, variant)[
                "scientific_interpolation_valid"
            ]
            == "true"
            for method in EXPECTED_METHODS
        )
    }
    if set(EXPECTED_VARIANTS) - valid_variants != EXPECTED_EXCLUDED_VARIANTS:
        raise AssertionError("internal scientific-exclusion universe mismatch")
    cross_variants = {
        variant
        for variant in valid_variants
        if expected_semantics("GenStereo", variant)[
            "cross_method_ranking_valid"
        ]
        == "true"
    }
    expected_cross_keys = {
        (metric, variant)
        for metric in metrics
        for variant in cross_variants
    }
    observed_cross_keys = set()
    cross_numeric_fields = (
        "method_a_mean",
        "method_b_mean",
        "gap_mean",
        "gap_ci_low",
        "gap_ci_high",
        "reference_gap_mean",
        "did_vs_reference_mean",
        "did_vs_reference_ci_low",
        "did_vs_reference_ci_high",
        "equivalence_margin",
    )
    for row in cross_rows:
        if set(row) != set(EXPECTED_CROSS_FIELDS):
            raise ValueError("policy cross-method JSON schema mismatch")
        key = (row["metric"], row["variant"])
        if key not in expected_cross_keys or key in observed_cross_keys:
            raise ValueError("policy cross-method key mismatch")
        observed_cross_keys.add(key)
        metric, variant = key
        semantic = expected_semantics("GenStereo", str(variant))
        if (
            row["protocol"] != semantic["protocol"]
            or row["adapter"] != semantic["adapter"]
            or row["interpolation"] != semantic["interpolation"]
            or row["score_width"] != semantic["score_width"]
            or row["score_height"] != semantic["score_height"]
            or row["n_common_scenes"] != 281
            or row["method_a"] != "GenStereo"
            or row["method_b"] != "ZeroStereo"
            or row["equivalence_margin"] != margins[str(metric)]
            or not isinstance(row["point_reversal_vs_reference"], bool)
            or not isinstance(row["did_equivalence_supported"], bool)
        ):
            raise ValueError("policy cross-method semantic mismatch")
        if any(
            not isinstance(row[field], (int, float))
            or isinstance(row[field], bool)
            or not math.isfinite(float(row[field]))
            for field in cross_numeric_fields
        ):
            raise ValueError("policy cross-method numeric mismatch")
        if not (
            float(row["gap_ci_low"])
            <= float(row["gap_mean"])
            <= float(row["gap_ci_high"])
            and float(row["did_vs_reference_ci_low"])
            <= float(row["did_vs_reference_mean"])
            <= float(row["did_vs_reference_ci_high"])
            and row["point_reversal_vs_reference"]
            == (
                float(row["gap_mean"]) * float(row["reference_gap_mean"])
                < 0.0
            )
            and row["did_equivalence_supported"]
            == (
                float(row["did_vs_reference_ci_low"])
                >= -margins[str(metric)]
                and float(row["did_vs_reference_ci_high"])
                <= margins[str(metric)]
            )
        ):
            raise ValueError("policy cross-method interval mismatch")
    if observed_cross_keys != expected_cross_keys:
        raise ValueError("policy cross-method contrast universe mismatch")

    expected_within_keys = {
        (metric, method, variant)
        for metric in metrics
        for method in EXPECTED_METHODS
        for variant in valid_variants
    }
    observed_within_keys = set()
    for row in within_rows:
        if set(row) != EXPECTED_WITHIN_FIELDS:
            raise ValueError("policy within-method JSON schema mismatch")
        key = (row["metric"], row["method"], row["variant"])
        if key not in expected_within_keys or key in observed_within_keys:
            raise ValueError("policy within-method key mismatch")
        observed_within_keys.add(key)
        metric, method, variant = map(str, key)
        semantic = expected_semantics(method, variant)
        for field in (
            "protocol",
            "comparison_scope",
            "claim_role",
            "adapter",
            "interpolation",
            "metric_reporting_policy",
            "score_width",
            "score_height",
        ):
            if row[field] != semantic[field]:
                raise ValueError("policy within-method semantic mismatch")
        expected_cross_valid = (
            semantic["cross_method_ranking_valid"] == "true"
        )
        if (
            row["cross_method_ranking_valid"] is not expected_cross_valid
            or row["n_common_scenes"] != 281
            or row["equivalence_margin"] != margins[metric]
            or not isinstance(row["equivalence_supported"], bool)
        ):
            raise ValueError("policy within-method metadata mismatch")
        values = [
            row["delta_vs_reference_mean"],
            row["delta_vs_reference_ci_low"],
            row["delta_vs_reference_ci_high"],
        ]
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            for value in values
        ):
            raise ValueError("policy within-method numeric mismatch")
        if not (
            float(row["delta_vs_reference_ci_low"])
            <= float(row["delta_vs_reference_mean"])
            <= float(row["delta_vs_reference_ci_high"])
            and row["equivalence_supported"]
            == (
                float(row["delta_vs_reference_ci_low"])
                >= -margins[metric]
                and float(row["delta_vs_reference_ci_high"])
                <= margins[metric]
            )
        ):
            raise ValueError("policy within-method interval mismatch")
    if observed_within_keys != expected_within_keys:
        raise ValueError("policy within-method contrast universe mismatch")


def write_exclusive(path: Path, value: dict[str, object]) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--scorer-summary", type=Path, required=True)
    parser.add_argument("--analysis-json", type=Path, required=True)
    parser.add_argument("--analysis-csv", type=Path, required=True)
    parser.add_argument("--analysis-md", type=Path, required=True)
    parser.add_argument("--execution-contract", type=Path, required=True)
    parser.add_argument("--expected-execution-contract-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    artifacts = [
        args.manifest,
        args.raw_csv,
        args.failure_csv,
        args.scorer_summary,
        args.analysis_json,
        args.analysis_csv,
        args.analysis_md,
    ]
    for path in [*artifacts, args.execution_contract]:
        if not path.is_file():
            raise FileNotFoundError(path)
    contract_hash = sha256_file(args.execution_contract)
    if contract_hash != args.expected_execution_contract_sha256.lower():
        raise ValueError("execution-contract SHA-256 mismatch")

    manifest_hash = sha256_file(args.manifest)
    manifest = manifest_records(args.manifest)
    raw_count = validate_raw_csv(args.raw_csv, manifest)
    validate_failure_csv(args.failure_csv)
    failure_count = 0
    raw_hash = sha256_file(args.raw_csv)
    failure_hash = sha256_file(args.failure_csv)

    summary = load_object(args.scorer_summary, "scorer summary")
    if (
        summary.get("schema_version")
        != "stereogenbench-resolution-policy-matrix-v1"
        or summary.get("status") != "complete"
        or set(summary.get("methods", [])) != EXPECTED_METHODS
        or summary.get("manifest_sha256") != manifest_hash
        or summary.get("expected_sample_count") != EXPECTED_SAMPLES
        or summary.get("expected_row_count") != EXPECTED_ROWS
        or summary.get("successful_row_count") != EXPECTED_ROWS
        or summary.get("failure_count") != 0
        or summary.get("cell_accounting_complete") is not True
        or summary.get("matrix_definition", {}).get(
            "policy_cells_per_method"
        )
        != EXPECTED_VARIANTS_PER_METHOD
        or summary.get("output_csv_sha256") != raw_hash
        or summary.get("failure_csv_sha256") != failure_hash
    ):
        raise ValueError("scorer summary is not a complete frozen matrix")
    cells = summary.get("cell_accounting")
    if not isinstance(cells, list) or len(cells) != (
        len(EXPECTED_METHODS) * EXPECTED_VARIANTS_PER_METHOD
    ):
        raise ValueError("unexpected policy cell-accounting length")
    observed_cells = set()
    for cell in cells:
        key = (
            cell.get("method") if isinstance(cell, dict) else None,
            cell.get("variant") if isinstance(cell, dict) else None,
        )
        if (
            not isinstance(cell, dict)
            or key[0] not in EXPECTED_METHODS
            or key[1] not in EXPECTED_VARIANTS
            or key in observed_cells
            or cell.get("expected") != EXPECTED_SAMPLES
            or cell.get("success") != EXPECTED_SAMPLES
            or cell.get("failure") != 0
            or cell.get("accounting_complete") is not True
        ):
            raise ValueError("incomplete policy cell")
        observed_cells.add(key)
    if observed_cells != {
        (method, variant)
        for method in EXPECTED_METHODS
        for variant in EXPECTED_VARIANTS
    }:
        raise ValueError("policy summary cell universe mismatch")

    analysis = load_object(args.analysis_json, "policy analysis")
    accounting = analysis.get("accounting", {})
    bootstrap = analysis.get("bootstrap", {})
    if (
        analysis.get("schema_version")
        != "stereogenbench-resolution-policy-analysis-v1"
        or analysis.get("status") != "COMPLETE_DIAGNOSTIC"
        or analysis.get("reference_variant") != REFERENCE_VARIANT
        or analysis.get("methods") != ["GenStereo", "ZeroStereo"]
        or analysis.get("metrics") != ["psnr", "ssim"]
        or bootstrap.get("unit") != "scene"
        or bootstrap.get("iterations") != 5000
        or bootstrap.get("seed") != 20260728
        or bootstrap.get("confidence_level") != 0.95
        or bootstrap.get("multiplicity")
        != (
            "none; diagnostic intervals only. Confirmatory scorer-grid "
            "contrasts use the frozen decision validator."
        )
        or accounting.get("expected_rows") != EXPECTED_ROWS
        or accounting.get("successful_rows") != EXPECTED_ROWS
        or accounting.get("failure_rows") != 0
        or accounting.get("variant_count")
        != EXPECTED_VARIANTS_PER_METHOD
        or accounting.get("scientifically_excluded_variant_count") != 7
        or accounting.get("cross_method_contrast_count") != 86
        or accounting.get("within_method_contrast_count") != 260
        or analysis.get("provenance", {}).get("input_csv_sha256")
        != raw_hash
        or analysis.get("provenance", {}).get("summary_json_sha256")
        != sha256_file(args.scorer_summary)
        or analysis.get("provenance", {}).get("failure_csv_sha256")
        != failure_hash
    ):
        raise ValueError("policy analysis is incomplete or unbound")
    excluded = analysis.get("scientifically_excluded_variants")
    if (
        not isinstance(excluded, list)
        or {
            item.get("variant")
            for item in excluded
            if isinstance(item, dict)
        }
        != EXPECTED_EXCLUDED_VARIANTS
        or any(
            not isinstance(item, dict)
            or set(item) != {"variant", "reasons"}
            or item.get("reasons")
            != ["area_with_upsampling_is_code_negative_control_only"]
            for item in excluded
        )
    ):
        raise ValueError("policy analysis exclusion universe mismatch")
    cross_rows = analysis.get("cross_method")
    within_rows = analysis.get("within_method")
    if not isinstance(cross_rows, list) or not isinstance(within_rows, list):
        raise ValueError("policy analysis contrast lists are missing")
    if not all(isinstance(row, dict) for row in [*cross_rows, *within_rows]):
        raise ValueError("policy analysis contains non-object contrasts")
    validate_contrast_rows(cross_rows, within_rows)
    bind_cross_csv(args.analysis_csv, cross_rows)
    bind_analysis_markdown(
        args.analysis_md,
        "COMPLETE_DIAGNOSTIC",
        cross_rows,
        len(within_rows),
    )

    completion = {
        "schema_version": "stereogenbench-resolution-policy-completion-v1",
        "status": "COMPLETE_DIAGNOSTIC",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-RES-POLICY-01",
        "scientific_scope": (
            "fixed-prediction scoring-policy sensitivity with diagnostic "
            "intervals; scorer-grid decisions are the confirmatory ones"
        ),
        "methods": sorted(EXPECTED_METHODS),
        "samples": EXPECTED_SAMPLES,
        "variants_per_method": EXPECTED_VARIANTS_PER_METHOD,
        "successful_rows": EXPECTED_ROWS,
        "failure_rows": 0,
        "execution_contract": {
            "path": str(args.execution_contract.resolve()),
            "sha256": contract_hash,
        },
        "artifacts": [
            {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for path in artifacts
        ],
    }
    write_exclusive(args.output, completion)
    print(json.dumps(completion, sort_keys=True))


if __name__ == "__main__":
    main()
