#!/usr/bin/env python3
"""Score frozen predictions under a bounded resolution-policy matrix.

This tool is intentionally independent from the production evaluator and from
``score_resolution_scorer_grid.py``.  It never runs a model and never modifies
its manifest, path map, collection summary, dataset, or prediction roots.

The matrix separates four scientifically different questions:

* ``direct_common``: map prediction and exact native GT independently to a
  shared 416x240, 624x360, or 832x480 grid.
* ``prediction_native``: keep each prediction byte decode at its native grid
  and map GT to that grid.  These cells are strictly within-method diagnostics;
  cross-method ranking is forbidden because the score grids may differ.
* ``gt_native_1280``: keep the exact 1280x1280 GT decode unchanged and map the
  prediction directly to that shared grid.
* ``gt_via_working_to_832``: map GT through an explicitly supplied,
  method-specific working size and then to 832x480, while mapping the frozen
  prediction directly to 832x480.  This is a method-conditioned diagnostic;
  cross-method ranking is forbidden.

Every protocol is crossed with stretch, center-crop-to-target-aspect, and
aspect-fit letterbox adapters, and with bicubic, area, bilinear, and Lanczos
interpolation.  Letterbox rows contain both masked and unmasked scores, but
only the masked scores exclude padding and are scientifically valid.  The
summary encodes that restriction and does not compute a cross-method ranking.

Inputs are hash-bound using the same manifest/path-map/collection validators as
the frozen Stage-A scorer.  Outputs default to create-only behavior.  Runtime
failures are exhaustively assigned to their expected method/variant/sample cell
before the command exits non-zero.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from dataset_path_map import load_path_map, resolve_mapped_path
from score_frame_predictions import (
    METRIC_CONTRACT_VERSION,
    decode_rgb_frame,
    load_manifest,
    load_prediction,
    prediction_path_for_row,
    sha256_file,
)
from score_resolution_scorer_grid import (
    _checked_sha,
    _load_collection_hashes,
    _parse_method_roots,
)


SCHEMA_VERSION = "stereogenbench-resolution-policy-matrix-v1"
SCORER_VERSION = "1.1.0"
COMMON_GRIDS: tuple[tuple[str, int, int], ...] = (
    ("416x240", 416, 240),
    ("624x360", 624, 360),
    ("832x480", 832, 480),
)
GT_NATIVE_WIDTH = 1280
GT_NATIVE_HEIGHT = 1280
CANONICAL_WIDTH = 832
CANONICAL_HEIGHT = 480
ADAPTERS: tuple[str, ...] = (
    "stretch",
    "center_crop_to_target_aspect",
    "aspect_fit_letterbox_valid_mask",
)
INTERPOLATIONS: tuple[str, ...] = (
    "bicubic",
    "area",
    "bilinear",
    "lanczos",
)
CV_INTERPOLATIONS = {
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "bilinear": cv2.INTER_LINEAR,
    "lanczos": cv2.INTER_LANCZOS4,
}
INTERPOLATION_SUPPORT_RADIUS = {
    "area": 1,
    "bilinear": 1,
    "bicubic": 2,
    "lanczos": 4,
}

OUTPUT_FIELDS = [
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
]
FAILURE_FIELDS = [
    "method",
    "variant",
    "protocol",
    "sample_id",
    "stage",
    "error_type",
    "error",
]


@dataclass(frozen=True)
class PolicySpec:
    """One method-independent matrix cell definition."""

    protocol: str
    adapter: str
    interpolation: str
    grid_name: str | None = None
    score_width: int | None = None
    score_height: int | None = None

    @property
    def variant(self) -> str:
        grid = f"__{self.grid_name}" if self.grid_name else ""
        return (
            f"{self.protocol}{grid}__{self.adapter}__{self.interpolation}"
        )

    @property
    def cross_method_ranking_valid(self) -> bool:
        return self.protocol in {"direct_common", "gt_native_1280"}

    @property
    def comparison_scope(self) -> str:
        if self.protocol == "direct_common":
            return "cross_method_scorer_policy_sensitivity"
        if self.protocol == "gt_native_1280":
            return "cross_method_shared_gt_grid_sensitivity"
        if self.protocol == "prediction_native":
            return "within_method_only"
        return "method_conditioned_diagnostic_only"

    @property
    def claim_role(self) -> str:
        if (
            self.protocol == "direct_common"
            and self.grid_name == "832x480"
            and self.adapter == "stretch"
            and self.interpolation == "bicubic"
        ):
            return "canonical_reference_reproduction"
        return "sensitivity_or_diagnostic"


@dataclass(frozen=True)
class LoadedArtifact:
    """One immutable decoded artifact plus its two provenance hashes."""

    image: np.ndarray
    container_sha256: str
    decoded_rgb_sha256: str


def decoded_rgb_sha256(image: np.ndarray) -> str:
    """Hash exact row-major RGB24 bytes; shape is recorded separately."""

    _validate_rgb(image, "decoded RGB")
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def mask_sha256(mask: np.ndarray) -> str:
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Mask must be a two-dimensional bool array")
    return hashlib.sha256(
        np.ascontiguousarray(mask.astype(np.uint8)).tobytes()
    ).hexdigest()


def _validate_rgb(image: np.ndarray, label: str) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.shape[0] < 1
        or image.shape[1] < 1
    ):
        shape = getattr(image, "shape", None)
        dtype = getattr(image, "dtype", None)
        raise ValueError(
            f"{label} must be a nonempty HxWx3 uint8 array, "
            f"got shape={shape}, dtype={dtype}"
        )


def _compact_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _transform_has_upsampling(metadata: dict[str, Any]) -> bool:
    """Return whether any resize step reconstructs onto a larger axis."""

    steps = metadata.get("steps")
    if isinstance(steps, list):
        return any(
            _transform_has_upsampling(step)
            for step in steps
            if isinstance(step, dict)
        )
    operation = metadata.get("operation")
    if operation == "identity":
        return False
    scales = [
        metadata.get("scale_x"),
        metadata.get("scale_y"),
        metadata.get("uniform_scale"),
    ]
    return any(
        isinstance(value, (int, float)) and float(value) > 1.0 + 1e-12
        for value in scales
    )


def build_policy_specs() -> tuple[PolicySpec, ...]:
    """Return the frozen 72-cell per-method matrix."""

    specs: list[PolicySpec] = []
    for grid_name, width, height in COMMON_GRIDS:
        for adapter in ADAPTERS:
            for interpolation in INTERPOLATIONS:
                specs.append(
                    PolicySpec(
                        protocol="direct_common",
                        adapter=adapter,
                        interpolation=interpolation,
                        grid_name=grid_name,
                        score_width=width,
                        score_height=height,
                    )
                )
    for protocol in (
        "prediction_native",
        "gt_native_1280",
        "gt_via_working_to_832",
    ):
        for adapter in ADAPTERS:
            for interpolation in INTERPOLATIONS:
                specs.append(
                    PolicySpec(
                        protocol=protocol,
                        adapter=adapter,
                        interpolation=interpolation,
                    )
                )
    variants = [spec.variant for spec in specs]
    if len(specs) != 72 or len(set(variants)) != len(variants):
        raise AssertionError("Internal policy matrix is not the frozen 72 cells")
    return tuple(specs)


POLICY_SPECS = build_policy_specs()


def _parse_size(text: str, label: str) -> tuple[int, int]:
    normalized = text.strip().lower()
    width_text, separator, height_text = normalized.partition("x")
    if not separator:
        raise ValueError(f"{label} must be formatted WIDTHxHEIGHT")
    try:
        width = int(width_text)
        height = int(height_text)
    except ValueError as error:
        raise ValueError(f"{label} must contain integer dimensions") from error
    if width < 1 or height < 1:
        raise ValueError(f"{label} dimensions must be positive")
    return width, height


def parse_method_working_sizes(
    values: Iterable[str], methods: list[str]
) -> dict[str, tuple[int, int]]:
    """Parse an exact METHOD=WIDTHxHEIGHT map with no defaults."""

    result: dict[str, tuple[int, int]] = {}
    for value in values:
        method, separator, size_text = value.partition("=")
        method = method.strip()
        if not separator or not method or not size_text.strip():
            raise ValueError(
                "--method-working-size must be formatted METHOD=WIDTHxHEIGHT"
            )
        if method in result:
            raise ValueError(f"Duplicate method working size: {method}")
        result[method] = _parse_size(
            size_text, f"working size for method {method}"
        )
    expected = set(methods)
    observed = set(result)
    if observed != expected:
        raise ValueError(
            "Method working-size map must exactly match prediction methods: "
            f"missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)}"
        )
    return result


def _resize_mask_conservatively(
    mask: np.ndarray,
    width: int,
    height: int,
    interpolation: str,
) -> np.ndarray:
    """Propagate an existing validity mask without admitting padded support."""

    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Source mask must be a two-dimensional bool array")
    if mask.shape == (height, width):
        return mask.copy()
    nearest = cv2.resize(
        mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    # The source mask is only nontrivial for a chained letterbox diagnostic.
    # Eroding by the interpolation support radius conservatively removes pixels
    # whose reconstructed value can depend on an invalid padded neighbor.
    radius = INTERPOLATION_SUPPORT_RADIUS[interpolation]
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    return cv2.erode(
        nearest.astype(np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def transform_rgb(
    image: np.ndarray,
    width: int,
    height: int,
    *,
    adapter: str,
    interpolation: str,
    source_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply one frozen geometry adapter and return image, valid mask, metadata."""

    _validate_rgb(image, "transform input")
    if width < 1 or height < 1:
        raise ValueError("Transform dimensions must be positive")
    if adapter not in ADAPTERS:
        raise ValueError(f"Unsupported adapter: {adapter}")
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"Unsupported interpolation: {interpolation}")
    if source_mask is None:
        source_mask = np.ones(image.shape[:2], dtype=bool)
    elif source_mask.shape != image.shape[:2] or source_mask.dtype != np.bool_:
        raise ValueError("Source mask shape/dtype does not match transform input")

    source_height, source_width = image.shape[:2]
    common = {
        "adapter": adapter,
        "interpolation": interpolation,
        "source_width": source_width,
        "source_height": source_height,
        "target_width": width,
        "target_height": height,
    }
    if (source_height, source_width) == (height, width):
        return (
            image.copy(),
            source_mask.copy(),
            {**common, "operation": "identity"},
        )

    cv_interpolation = CV_INTERPOLATIONS[interpolation]
    if adapter == "stretch":
        output = cv2.resize(
            image, (width, height), interpolation=cv_interpolation
        )
        output_mask = (
            np.ones((height, width), dtype=bool)
            if bool(np.all(source_mask))
            else _resize_mask_conservatively(
                source_mask, width, height, interpolation
            )
        )
        metadata = {
            **common,
            "operation": "anisotropic_resize",
            "scale_x": width / source_width,
            "scale_y": height / source_height,
        }
    elif adapter == "center_crop_to_target_aspect":
        source_aspect = source_width / source_height
        target_aspect = width / height
        if source_aspect > target_aspect:
            crop_height = source_height
            crop_width = max(
                1, min(source_width, int(math.floor(source_height * target_aspect)))
            )
        else:
            crop_width = source_width
            crop_height = max(
                1, min(source_height, int(math.floor(source_width / target_aspect)))
            )
        left = (source_width - crop_width) // 2
        top = (source_height - crop_height) // 2
        cropped = image[top : top + crop_height, left : left + crop_width]
        cropped_mask = source_mask[
            top : top + crop_height, left : left + crop_width
        ]
        output = cv2.resize(
            cropped, (width, height), interpolation=cv_interpolation
        )
        output_mask = (
            np.ones((height, width), dtype=bool)
            if bool(np.all(cropped_mask))
            else _resize_mask_conservatively(
                cropped_mask, width, height, interpolation
            )
        )
        metadata = {
            **common,
            "operation": "integer_center_crop_then_resize",
            "crop_left": left,
            "crop_top": top,
            "crop_width": crop_width,
            "crop_height": crop_height,
            "scale_x": width / crop_width,
            "scale_y": height / crop_height,
        }
    else:
        scale = min(width / source_width, height / source_height)
        resized_width = max(1, min(width, int(round(source_width * scale))))
        resized_height = max(1, min(height, int(round(source_height * scale))))
        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv_interpolation,
        )
        resized_mask = (
            np.ones((resized_height, resized_width), dtype=bool)
            if bool(np.all(source_mask))
            else _resize_mask_conservatively(
                source_mask, resized_width, resized_height, interpolation
            )
        )
        left = (width - resized_width) // 2
        top = (height - resized_height) // 2
        output = np.zeros((height, width, 3), dtype=np.uint8)
        output[
            top : top + resized_height,
            left : left + resized_width,
        ] = resized
        output_mask = np.zeros((height, width), dtype=bool)
        output_mask[
            top : top + resized_height,
            left : left + resized_width,
        ] = resized_mask
        metadata = {
            **common,
            "operation": "aspect_fit_resize_then_zero_letterbox",
            "uniform_scale": scale,
            "resized_width": resized_width,
            "resized_height": resized_height,
            "pad_left": left,
            "pad_right": width - resized_width - left,
            "pad_top": top,
            "pad_bottom": height - resized_height - top,
            "mask_semantics": "true only for nonpadding source support",
        }

    _validate_rgb(output, "transform output")
    if output.shape[:2] != (height, width):
        raise AssertionError("Transform output shape violates requested grid")
    if output_mask.shape != (height, width) or output_mask.dtype != np.bool_:
        raise AssertionError("Transform validity mask has an invalid contract")
    return output, output_mask, metadata


def _valid_box_mean(array: np.ndarray, window: int) -> np.ndarray:
    integral = np.pad(
        np.cumsum(np.cumsum(array, axis=0), axis=1),
        ((1, 0), (1, 0), (0, 0)),
        mode="constant",
    )
    sums = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    return sums / float(window * window)


def _valid_mask_windows(mask: np.ndarray, window: int = 7) -> np.ndarray:
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Metric mask must be a two-dimensional bool array")
    if window > min(mask.shape):
        raise ValueError(f"SSIM window {window} does not fit mask {mask.shape}")
    integral = np.pad(
        np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1),
        ((1, 0), (1, 0)),
        mode="constant",
    )
    counts = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    return counts == window * window


def psnr_uint8_masked(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> float:
    _validate_score_inputs(prediction, target, mask)
    selected = mask[:, :, None]
    selected = np.broadcast_to(selected, prediction.shape)
    if not bool(np.any(selected)):
        raise ValueError("Masked PSNR has no valid pixels")
    difference = (
        prediction.astype(np.float32) - target.astype(np.float32)
    )
    mse = float(np.mean((difference * difference)[selected]))
    if mse <= 0.0:
        return float("inf")
    return 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)


def ssim_uint8_masked(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    window: int = 7,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """Mean RGB SSIM over only windows whose complete support is valid."""

    _validate_score_inputs(prediction, target, mask)
    score = _ssim_map_uint8(
        prediction,
        target,
        window=window,
        k1=k1,
        k2=k2,
    )
    valid_windows = _valid_mask_windows(mask, window)
    if not bool(np.any(valid_windows)):
        raise ValueError("Masked SSIM has no fully valid 7x7 windows")
    return float(np.mean(score[valid_windows, :]))


def _ssim_map_uint8(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    window: int = 7,
    k1: float = 0.01,
    k2: float = 0.03,
) -> np.ndarray:
    """Return the valid-window RGB SSIM map used by both score views."""

    _validate_rgb(prediction, "prediction")
    _validate_rgb(target, "target")
    if prediction.shape != target.shape:
        raise ValueError(
            f"Scoring shape mismatch: {prediction.shape} != {target.shape}"
        )
    if window > min(prediction.shape[:2]):
        raise ValueError(
            f"SSIM window {window} does not fit image {prediction.shape}"
        )
    x = prediction.astype(np.float64)
    y = target.astype(np.float64)
    ux = _valid_box_mean(x, window)
    uy = _valid_box_mean(y, window)
    uxx = _valid_box_mean(x * x, window)
    uyy = _valid_box_mean(y * y, window)
    uxy = _valid_box_mean(x * y, window)
    n = float(window * window)
    covariance_norm = n / (n - 1.0)
    vx = covariance_norm * (uxx - ux * ux)
    vy = covariance_norm * (uyy - uy * uy)
    vxy = covariance_norm * (uxy - ux * uy)
    c1 = (k1 * 255.0) ** 2
    c2 = (k2 * 255.0) ** 2
    score = ((2.0 * ux * uy + c1) * (2.0 * vxy + c2)) / (
        (ux * ux + uy * uy + c1) * (vx + vy + c2)
    )
    return score


def _validate_score_inputs(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> None:
    _validate_rgb(prediction, "prediction")
    _validate_rgb(target, "target")
    if prediction.shape != target.shape:
        raise ValueError(
            f"Scoring shape mismatch: {prediction.shape} != {target.shape}"
        )
    if mask.shape != prediction.shape[:2] or mask.dtype != np.bool_:
        raise ValueError("Scoring mask shape/dtype does not match images")


def score_masked_and_unmasked(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> dict[str, float | int]:
    """Return padding-excluding and full-canvas PSNR/SSIM."""

    _validate_score_inputs(prediction, target, mask)
    valid_windows = _valid_mask_windows(mask)
    if not bool(np.any(mask)):
        raise ValueError("Masked PSNR has no valid pixels")
    if not bool(np.any(valid_windows)):
        raise ValueError("Masked SSIM has no fully valid 7x7 windows")
    difference = prediction.astype(np.float32) - target.astype(np.float32)
    squared = difference * difference
    masked_mse = float(np.mean(squared[mask, :]))
    unmasked_mse = float(np.mean(squared))
    psnr_masked = (
        float("inf")
        if masked_mse <= 0.0
        else 20.0 * math.log10(255.0) - 10.0 * math.log10(masked_mse)
    )
    psnr_unmasked = (
        float("inf")
        if unmasked_mse <= 0.0
        else 20.0 * math.log10(255.0) - 10.0 * math.log10(unmasked_mse)
    )
    ssim_map = _ssim_map_uint8(prediction, target)
    return {
        "psnr_masked": psnr_masked,
        "ssim_masked": float(np.mean(ssim_map[valid_windows, :])),
        "psnr_unmasked": psnr_unmasked,
        "ssim_unmasked": float(np.mean(ssim_map)),
        "valid_pixel_count": int(np.count_nonzero(mask)),
        "total_pixel_count": int(mask.size),
        "valid_ssim_window_count": int(np.count_nonzero(valid_windows)),
        "total_ssim_window_count": int(ssim_map.shape[0] * ssim_map.shape[1]),
    }


def _transform_pair_for_spec(
    prediction: np.ndarray,
    target: np.ndarray,
    spec: PolicySpec,
    working_size: tuple[int, int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    dict[str, Any],
    int,
    int,
]:
    """Materialize a policy cell without mutating either native decode."""

    adapter = spec.adapter
    interpolation = spec.interpolation
    working_width, working_height = working_size
    if spec.protocol == "direct_common":
        if spec.score_width is None or spec.score_height is None:
            raise AssertionError("Direct-common spec is missing its grid")
        score_width, score_height = spec.score_width, spec.score_height
        pred, pred_mask, pred_meta = transform_rgb(
            prediction,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
        )
        gt, gt_mask, gt_meta = transform_rgb(
            target,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
        )
    elif spec.protocol == "prediction_native":
        score_height, score_width = prediction.shape[:2]
        pred, pred_mask, pred_meta = transform_rgb(
            prediction,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
        )
        gt, gt_mask, gt_meta = transform_rgb(
            target,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
        )
    elif spec.protocol == "gt_native_1280":
        if target.shape[:2] != (GT_NATIVE_HEIGHT, GT_NATIVE_WIDTH):
            raise ValueError(
                "gt_native_1280 requires exact decoded GT shape "
                f"{GT_NATIVE_WIDTH}x{GT_NATIVE_HEIGHT}, got "
                f"{target.shape[1]}x{target.shape[0]}"
            )
        score_width, score_height = GT_NATIVE_WIDTH, GT_NATIVE_HEIGHT
        pred, pred_mask, pred_meta = transform_rgb(
            prediction,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
        )
        gt, gt_mask, gt_meta = transform_rgb(
            target,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
        )
    elif spec.protocol == "gt_via_working_to_832":
        score_width, score_height = CANONICAL_WIDTH, CANONICAL_HEIGHT
        pred, pred_mask, pred_meta = transform_rgb(
            prediction,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
        )
        intermediate, intermediate_mask, first_meta = transform_rgb(
            target,
            working_width,
            working_height,
            adapter=adapter,
            interpolation=interpolation,
        )
        gt, gt_mask, second_meta = transform_rgb(
            intermediate,
            score_width,
            score_height,
            adapter=adapter,
            interpolation=interpolation,
            source_mask=intermediate_mask,
        )
        gt_meta = {
            "operation": "method_conditioned_two_stage_gt_chain",
            "steps": [first_meta, second_meta],
        }
    else:
        raise AssertionError(f"Unknown protocol: {spec.protocol}")
    valid_mask = pred_mask & gt_mask
    return (
        pred,
        gt,
        valid_mask,
        pred_meta,
        gt_meta,
        score_width,
        score_height,
    )


def score_policy_cell(
    prediction_artifact: LoadedArtifact,
    target_artifact: LoadedArtifact,
    spec: PolicySpec,
    working_size: tuple[int, int],
) -> dict[str, Any]:
    """Pure scoring helper used by the runner and unit tests."""

    (
        prediction,
        target,
        valid_mask,
        prediction_transform,
        target_transform,
        score_width,
        score_height,
    ) = _transform_pair_for_spec(
        prediction_artifact.image,
        target_artifact.image,
        spec,
        working_size,
    )
    scores = score_masked_and_unmasked(prediction, target, valid_mask)
    has_upsampling = _transform_has_upsampling(
        prediction_transform
    ) or _transform_has_upsampling(target_transform)
    interpolation_valid = not (
        spec.interpolation == "area" and has_upsampling
    )
    total_pixels = int(scores["total_pixel_count"])
    valid_pixels = int(scores["valid_pixel_count"])
    return {
        "prediction_container_sha256": (
            prediction_artifact.container_sha256
        ),
        "prediction_decoded_rgb_sha256": (
            prediction_artifact.decoded_rgb_sha256
        ),
        "target_container_sha256": target_artifact.container_sha256,
        "target_decoded_rgb_sha256": target_artifact.decoded_rgb_sha256,
        "score_width": score_width,
        "score_height": score_height,
        "prediction_transform_json": _compact_json(prediction_transform),
        "target_transform_json": _compact_json(target_transform),
        "scientific_interpolation_valid": str(
            interpolation_valid
        ).lower(),
        "interpolation_validity_reason": (
            "valid_for_scientific_sensitivity"
            if interpolation_valid
            else "area_with_upsampling_is_code_negative_control_only"
        ),
        "prediction_scored_rgb_sha256": decoded_rgb_sha256(prediction),
        "target_scored_rgb_sha256": decoded_rgb_sha256(target),
        "valid_mask_sha256": mask_sha256(valid_mask),
        "valid_pixel_fraction": valid_pixels / total_pixels,
        "metric_reporting_policy": (
            "masked_primary_unmasked_padding_diagnostic"
            if spec.adapter == "aspect_fit_letterbox_valid_mask"
            else "masked_equals_unmasked_full_valid_canvas"
        ),
        **scores,
    }


def _resolved_output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    return tuple(
        path.expanduser().resolve()
        for path in (args.output_csv, args.failure_csv, args.summary_json)
    )  # type: ignore[return-value]


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def guard_output_paths(
    output_paths: tuple[Path, Path, Path],
    *,
    protected_files: Iterable[Path],
    protected_roots: Iterable[Path],
    overwrite: bool,
) -> None:
    """Fail before processing if output isolation/create-only is violated."""

    if len(set(output_paths)) != len(output_paths):
        raise ValueError("Output CSV, failure CSV, and summary JSON must differ")
    protected_file_set = {
        path.expanduser().resolve() for path in protected_files
    }
    protected_root_set = {
        path.expanduser().resolve() for path in protected_roots
    }
    for output in output_paths:
        if output in protected_file_set:
            raise ValueError(f"Output path aliases a read-only input: {output}")
        for root in protected_root_set:
            if _is_within(output, root):
                raise ValueError(
                    f"Output path is inside a read-only input root: {output}"
                )
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing policy-matrix output(s): "
            + ", ".join(str(path) for path in existing)
        )
    for path in existing:
        if not path.is_file():
            raise ValueError(f"Existing output path is not a file: {path}")
    stale_temporaries = [
        _temp_path(path) for path in output_paths if _temp_path(path).exists()
    ]
    if stale_temporaries:
        raise FileExistsError(
            "Stale temporary policy-matrix output(s) require inspection: "
            + ", ".join(str(path) for path in stale_temporaries)
        )


def _temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.policy-matrix.tmp")


def _open_atomic_csv(
    path: Path, fieldnames: list[str]
) -> tuple[Path, Any, csv.DictWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temp_path(path)
    if temporary.exists():
        raise FileExistsError(
            f"Stale temporary output exists; inspect before retry: {temporary}"
        )
    stream = temporary.open("x", encoding="utf-8", newline="")
    writer = csv.DictWriter(
        stream, fieldnames=fieldnames, extrasaction="ignore"
    )
    writer.writeheader()
    return temporary, stream, writer


def _write_summary_atomic(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temp_path(path)
    if temporary.exists():
        raise FileExistsError(
            f"Stale temporary output exists; inspect before retry: {temporary}"
        )
    temporary.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _failure_record(
    *,
    method: str,
    spec: PolicySpec,
    sample_id: str,
    stage: str,
    error: Exception,
) -> dict[str, str]:
    return {
        "method": method,
        "variant": spec.variant,
        "protocol": spec.protocol,
        "sample_id": sample_id,
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest = args.manifest.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    path_map_path = args.dataset_path_map.expanduser().resolve()
    collection_path = args.collection_summary.expanduser().resolve()
    methods_and_roots = _parse_method_roots(args.method_prediction_root)
    methods = [method for method, _root in methods_and_roots]
    roots = dict(methods_and_roots)
    working_sizes = parse_method_working_sizes(
        args.method_working_size, methods
    )
    output_path, failure_path, summary_path = _resolved_output_paths(args)
    guard_output_paths(
        (output_path, failure_path, summary_path),
        protected_files=(manifest, path_map_path, collection_path),
        protected_roots=(dataset_root, *roots.values()),
        overwrite=args.overwrite,
    )

    # Hash/config validation completes before any official or temporary output
    # is created.  This preserves fail-closed behavior for invalid contracts.
    manifest_sha = _checked_sha(
        manifest, args.expected_manifest_sha256, "manifest"
    )
    path_map, path_map_sha = load_path_map(
        path_map_path,
        expected_sha256=args.expected_dataset_path_map_sha256,
        expected_manifest_sha256=manifest_sha,
        raw_dataset_root=dataset_root,
    )
    manifest_rows = load_manifest(manifest)
    expected_ids = {row["sample_id"].strip() for row in manifest_rows}
    expected_prediction_hashes, collection_sha = _load_collection_hashes(
        collection_path,
        expected_sha256=args.expected_collection_summary_sha256,
        manifest_sha256=manifest_sha,
        methods=methods,
        expected_sample_ids=expected_ids,
    )

    output_temp, output_stream, output_writer = _open_atomic_csv(
        output_path, OUTPUT_FIELDS
    )
    failure_temp, failure_stream, failure_writer = _open_atomic_csv(
        failure_path, FAILURE_FIELDS
    )
    successes: Counter[tuple[str, str]] = Counter()
    failures: Counter[tuple[str, str]] = Counter()
    stage_failures: Counter[str] = Counter()
    target_container_hash_cache: dict[Path, str] = {}
    target_decoded_hash_cache: dict[tuple[Path, int], str] = {}
    prediction_container_hash_cache: dict[Path, str] = {}
    prediction_decoded_hash_cache: dict[Path, str] = {}
    prediction_shapes: dict[str, set[str]] = {
        method: set() for method in methods
    }
    target_shapes: set[str] = set()
    successful_row_count = 0
    failure_count = 0

    try:
        for manifest_row in manifest_rows:
            sample_id = manifest_row["sample_id"].strip()
            frame_index = int(manifest_row["frame_index"])
            target_artifact: LoadedArtifact | None = None
            try:
                target_path = resolve_mapped_path(
                    dataset_root,
                    path_map,
                    manifest_row["target_rgb_relpath"],
                )
                target_container_sha = target_container_hash_cache.get(
                    target_path
                )
                if target_container_sha is None:
                    target_container_sha = sha256_file(target_path)
                    target_container_hash_cache[target_path] = (
                        target_container_sha
                    )
                target_native = decode_rgb_frame(
                    str(target_path), frame_index
                )
                _validate_rgb(target_native, "decoded target")
                target_cache_key = (target_path, frame_index)
                target_decoded_sha = target_decoded_hash_cache.get(
                    target_cache_key
                )
                if target_decoded_sha is None:
                    target_decoded_sha = decoded_rgb_sha256(target_native)
                    target_decoded_hash_cache[target_cache_key] = (
                        target_decoded_sha
                    )
                target_artifact = LoadedArtifact(
                    image=target_native,
                    container_sha256=target_container_sha,
                    decoded_rgb_sha256=target_decoded_sha,
                )
                target_shapes.add(
                    f"{target_native.shape[1]}x{target_native.shape[0]}"
                )
            except Exception as error:  # noqa: BLE001 - ledger is exhaustive
                for method in methods:
                    for spec in POLICY_SPECS:
                        failure_writer.writerow(
                            _failure_record(
                                method=method,
                                spec=spec,
                                sample_id=sample_id,
                                stage="load_target",
                                error=error,
                            )
                        )
                        failures[(method, spec.variant)] += 1
                        stage_failures["load_target"] += 1
                        failure_count += 1
                continue

            for method in methods:
                prediction_root = roots[method]
                prediction_artifact: LoadedArtifact | None = None
                try:
                    prediction_path = prediction_path_for_row(
                        prediction_root,
                        args.prediction_template,
                        manifest_row,
                    )
                    prediction_container_sha = (
                        prediction_container_hash_cache.get(prediction_path)
                    )
                    if prediction_container_sha is None:
                        prediction_container_sha = sha256_file(
                            prediction_path
                        )
                        prediction_container_hash_cache[prediction_path] = (
                            prediction_container_sha
                        )
                    if (
                        prediction_container_sha
                        != expected_prediction_hashes[(method, sample_id)]
                    ):
                        raise ValueError(
                            "Prediction SHA-256 differs from the frozen "
                            f"collection summary for {method}/{sample_id}"
                        )
                    prediction_native = load_prediction(prediction_path)
                    _validate_rgb(
                        prediction_native, "decoded prediction"
                    )
                    prediction_decoded_sha = (
                        prediction_decoded_hash_cache.get(prediction_path)
                    )
                    if prediction_decoded_sha is None:
                        prediction_decoded_sha = decoded_rgb_sha256(
                            prediction_native
                        )
                        prediction_decoded_hash_cache[prediction_path] = (
                            prediction_decoded_sha
                        )
                    prediction_artifact = LoadedArtifact(
                        image=prediction_native,
                        container_sha256=prediction_container_sha,
                        decoded_rgb_sha256=prediction_decoded_sha,
                    )
                    prediction_relpath = prediction_path.relative_to(
                        prediction_root
                    ).as_posix()
                    prediction_shapes[method].add(
                        f"{prediction_native.shape[1]}x"
                        f"{prediction_native.shape[0]}"
                    )
                except Exception as error:  # noqa: BLE001 - ledger is exhaustive
                    for spec in POLICY_SPECS:
                        failure_writer.writerow(
                            _failure_record(
                                method=method,
                                spec=spec,
                                sample_id=sample_id,
                                stage="load_prediction",
                                error=error,
                            )
                        )
                        failures[(method, spec.variant)] += 1
                        stage_failures["load_prediction"] += 1
                        failure_count += 1
                    continue

                for spec in POLICY_SPECS:
                    try:
                        values = score_policy_cell(
                            prediction_artifact,
                            target_artifact,
                            spec,
                            working_sizes[method],
                        )
                        output_writer.writerow(
                            {
                                "method": method,
                                "variant": spec.variant,
                                "protocol": spec.protocol,
                                "comparison_scope": spec.comparison_scope,
                                "cross_method_ranking_valid": str(
                                    spec.cross_method_ranking_valid
                                ).lower(),
                                "claim_role": spec.claim_role,
                                "adapter": spec.adapter,
                                "interpolation": spec.interpolation,
                                "sample_id": sample_id,
                                "pair_id": manifest_row[
                                    "pair_id"
                                ].strip(),
                                "scene_label": manifest_row[
                                    "scene_label"
                                ].strip(),
                                "frame_index": frame_index,
                                "baseline_cm": float(
                                    manifest_row["baseline_cm"]
                                ),
                                "baseline_bin_cm": manifest_row[
                                    "baseline_bin_cm"
                                ].strip(),
                                "prediction_root": str(prediction_root),
                                "prediction_relpath": prediction_relpath,
                                "prediction_native_width": (
                                    prediction_artifact.image.shape[1]
                                ),
                                "prediction_native_height": (
                                    prediction_artifact.image.shape[0]
                                ),
                                "target_rgb_relpath": manifest_row[
                                    "target_rgb_relpath"
                                ].strip(),
                                "target_native_width": (
                                    target_artifact.image.shape[1]
                                ),
                                "target_native_height": (
                                    target_artifact.image.shape[0]
                                ),
                                "working_width": working_sizes[method][0],
                                "working_height": working_sizes[method][1],
                                **values,
                            }
                        )
                        successes[(method, spec.variant)] += 1
                        successful_row_count += 1
                    except Exception as error:  # noqa: BLE001 - cell ledger
                        failure_writer.writerow(
                            _failure_record(
                                method=method,
                                spec=spec,
                                sample_id=sample_id,
                                stage="transform_or_score",
                                error=error,
                            )
                        )
                        failures[(method, spec.variant)] += 1
                        stage_failures["transform_or_score"] += 1
                        failure_count += 1
    finally:
        output_stream.close()
        failure_stream.close()

    # Official evidence appears only after the exhaustive pass has completed.
    os.replace(output_temp, output_path)
    os.replace(failure_temp, failure_path)

    expected_per_cell = len(manifest_rows)
    cell_accounting = []
    accounting_complete = True
    for method in methods:
        for spec in POLICY_SPECS:
            success = successes[(method, spec.variant)]
            failure = failures[(method, spec.variant)]
            complete = success + failure == expected_per_cell
            accounting_complete = accounting_complete and complete
            cell_accounting.append(
                {
                    "method": method,
                    "variant": spec.variant,
                    "protocol": spec.protocol,
                    "cross_method_ranking_valid": (
                        spec.cross_method_ranking_valid
                    ),
                    "expected": expected_per_cell,
                    "success": success,
                    "failure": failure,
                    "accounting_complete": complete,
                }
            )

    expected_row_count = (
        len(manifest_rows) * len(methods) * len(POLICY_SPECS)
    )
    if successful_row_count + failure_count != expected_row_count:
        raise RuntimeError(
            "Internal accounting error after evidence commit: "
            f"{successful_row_count}+{failure_count}!={expected_row_count}"
        )
    if not accounting_complete:
        raise RuntimeError(
            "Internal per-cell accounting error after evidence commit"
        )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "scorer": {
            "name": Path(__file__).name,
            "version": SCORER_VERSION,
            "source_sha256": sha256_file(Path(__file__).resolve()),
        },
        "status": "complete" if not failure_count else "partial",
        "scientific_decision": "NOT_EVALUATED",
        "ranking_output_produced": False,
        "matrix_definition": {
            "protocols": {
                "direct_common": {
                    "definition": (
                        "prediction and exact native GT independently mapped "
                        "to one shared scorer grid"
                    ),
                    "grids": [
                        {"name": name, "width": width, "height": height}
                        for name, width, height in COMMON_GRIDS
                    ],
                    "cross_method_ranking_valid_within_same_policy_cell": True,
                },
                "prediction_native": {
                    "definition": (
                        "prediction decode unchanged; exact native GT mapped "
                        "to each prediction's own native grid"
                    ),
                    "cross_method_ranking": "FORBIDDEN",
                    "reason": "score grids can differ by method",
                },
                "gt_native_1280": {
                    "definition": (
                        "exact 1280x1280 GT decode unchanged; prediction "
                        "directly mapped to the shared GT-native grid"
                    ),
                    "cross_method_ranking_valid_within_same_policy_cell": True,
                },
                "gt_via_working_to_832": {
                    "definition": (
                        "GT mapped through explicit method working size and "
                        "then to 832x480; prediction directly mapped to 832x480"
                    ),
                    "cross_method_ranking": "FORBIDDEN",
                    "reason": "GT transform is method-conditioned",
                },
            },
            "adapters": list(ADAPTERS),
            "interpolations": list(INTERPOLATIONS),
            "interpolation_direction_policy": {
                "area_downsampling": "scientifically valid sensitivity",
                "area_with_any_upsampling": (
                    "executed and retained as a code negative control, but "
                    "excluded from scientific contrasts"
                ),
            },
            "policy_cells_per_method": len(POLICY_SPECS),
            "canonical_reference_cell": (
                "direct_common__832x480__stretch__bicubic"
            ),
        },
        "metric_semantics": {
            "metrics": ["psnr", "ssim"],
            "metric_contract_version": METRIC_CONTRACT_VERSION,
            "decoded_rgb_sha256_contract": (
                "SHA-256 of exact contiguous row-major RGB24 bytes; native "
                "width and height are separate columns"
            ),
            "masked_columns": ["psnr_masked", "ssim_masked"],
            "unmasked_columns": ["psnr_unmasked", "ssim_unmasked"],
            "letterbox_valid_result": "masked columns only",
            "letterbox_unmasked_result": (
                "padding diagnostic only; invalid for scientific comparison"
            ),
            "masked_ssim": (
                "mean RGB 7x7 uniform-window SSIM over windows whose complete "
                "support is inside the pairwise valid mask"
            ),
        },
        "hard_claim_boundaries": [
            "No aggregate ranking is produced by this scoring tool.",
            (
                "prediction_native cells must never be used for a fair "
                "cross-method ranking."
            ),
            (
                "gt_via_working_to_832 cells must never be used for a fair "
                "cross-method ranking because GT differs by method."
            ),
            (
                "For aspect-fit letterbox, only masked PSNR/SSIM are valid; "
                "unmasked values are padding diagnostics."
            ),
            (
                "Different adapter or interpolation cells answer scorer-policy "
                "sensitivity questions and must not be pooled."
            ),
            (
                "Any AREA cell containing an upsampling step is a code "
                "negative control and is excluded from scientific contrasts."
            ),
        ],
        "manifest": str(manifest),
        "manifest_sha256": manifest_sha,
        "dataset_root": str(dataset_root),
        "dataset_path_map": str(path_map_path),
        "dataset_path_map_sha256": path_map_sha,
        "collection_summary": str(collection_path),
        "collection_summary_sha256": collection_sha,
        "methods": methods,
        "prediction_roots": {
            method: str(roots[method]) for method in methods
        },
        "method_working_sizes": {
            method: {
                "width": working_sizes[method][0],
                "height": working_sizes[method][1],
            }
            for method in methods
        },
        "prediction_template": args.prediction_template,
        "expected_sample_count": len(manifest_rows),
        "expected_row_count": expected_row_count,
        "successful_row_count": successful_row_count,
        "failure_count": failure_count,
        "failure_count_by_stage": dict(sorted(stage_failures.items())),
        "cell_accounting_complete": accounting_complete,
        "cell_accounting": cell_accounting,
        "native_prediction_shapes": {
            method: sorted(shapes)
            for method, shapes in prediction_shapes.items()
        },
        "native_target_shapes": sorted(target_shapes),
        "hash_cache_accounting": {
            "target_container_files_hashed": len(
                target_container_hash_cache
            ),
            "target_decoded_frames_hashed": len(
                target_decoded_hash_cache
            ),
            "prediction_container_files_hashed": len(
                prediction_container_hash_cache
            ),
            "prediction_decoded_images_hashed": len(
                prediction_decoded_hash_cache
            ),
            "policy_rows_reuse_frozen_source_hashes": True,
        },
        "output_csv": str(output_path),
        "output_csv_sha256": sha256_file(output_path),
        "failure_csv": str(failure_path),
        "failure_csv_sha256": sha256_file(failure_path),
    }
    _write_summary_atomic(summary_path, summary)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    if failure_count:
        raise RuntimeError(
            f"{failure_count} policy cells failed; see {failure_path}"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-path-map", type=Path, required=True)
    parser.add_argument(
        "--expected-dataset-path-map-sha256", required=True
    )
    parser.add_argument("--collection-summary", type=Path, required=True)
    parser.add_argument(
        "--expected-collection-summary-sha256", required=True
    )
    parser.add_argument(
        "--method-prediction-root",
        action="append",
        required=True,
        metavar="METHOD=PATH",
    )
    parser.add_argument(
        "--method-working-size",
        action="append",
        required=True,
        metavar="METHOD=WIDTHxHEIGHT",
        help=(
            "Exact method-to-working-size map used only by the "
            "GT-via-working-size diagnostic; one entry per method."
        ),
    )
    parser.add_argument("--prediction-template", default="{sample_id}.png")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly permit replacement of the three output files.",
    )
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
