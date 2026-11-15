#!/usr/bin/env python3
"""Pure, CPU-only metric contracts used by the StereoGenBench evaluator.

This module intentionally has no model-weight or GPU dependency.  Keeping the
small reference implementations here makes the exact score semantics testable
without importing DeDoDe, LPIPS, or FoundationStereo.
"""

from __future__ import annotations

import math
from collections.abc import Set
from pathlib import Path
from typing import Any

import numpy as np


METRIC_CONTRACT_VERSION = "stereogenbench-eval-v2.1"
EMATCH_DEFAULT_SCORE = "containment"
EMATCH_CONTAINMENT_DEFINITION = (
    "100 * (1 - |M_gt intersect M_pred| / min(|M_gt|, |M_pred|))"
)
EMATCH_EMPTY_SET_SEMANTICS = (
    "both sets empty -> undefined (None); exactly one set empty -> 100"
)


def requires_gt_disparity(
    metrics: set[str] | list[str] | tuple[str, ...],
) -> bool:
    """Return whether the requested metric set needs a prepared disparity NPZ."""
    return "sd_gt" in set(metrics)


def resolve_dataset_path(
    value: str,
    dataset_root: Path | None,
    field: str,
) -> Path:
    """Resolve an absolute or DATASET_ROOT-relative manifest path safely."""
    if not value or not value.strip():
        raise ValueError(f"manifest field {field!r} is empty")
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if dataset_root is None:
        raise ValueError(
            f"manifest field {field!r} is relative ({value!r}); pass "
            "--dataset-root or set STEREOGENBENCH_DATASET_ROOT"
        )
    root = dataset_root.expanduser().resolve()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"manifest field {field!r} escapes DATASET_ROOT: {value!r}"
        ) from exc
    return resolved


def psnr_uint8(pred: np.ndarray, target: np.ndarray) -> float:
    """Return RGB PSNR with an 8-bit data range."""
    if pred.shape != target.shape:
        raise ValueError(f"PSNR shape mismatch: {pred.shape} != {target.shape}")
    diff = pred.astype(np.float32) - target.astype(np.float32)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    return 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)


def aggregate_psnr(
    values: list[float | None] | tuple[float | None, ...],
) -> dict[str, float | int | bool | str | None]:
    """Aggregate frame PSNR without silently discarding perfect frames.

    A perfect frame has positive-infinite PSNR.  If any participating frame is
    perfect, the arithmetic aggregate is also positive infinity.  Strict JSON
    has no numeric infinity, so ``psnr`` is ``None`` in that case and the
    authoritative representation is ``psnr_is_infinite=True`` plus explicit
    finite/infinite frame counts.
    """
    finite: list[float] = []
    infinite_count = 0
    invalid_count = 0
    for value in values:
        if value is None:
            invalid_count += 1
            continue
        number = float(value)
        if math.isinf(number) and number > 0:
            infinite_count += 1
        elif math.isfinite(number):
            finite.append(number)
        else:
            invalid_count += 1

    finite_count = len(finite)
    valid_count = finite_count + infinite_count
    if infinite_count:
        aggregate: float | None = None
        is_infinite: bool | None = True
    elif finite_count:
        aggregate = float(np.mean(np.asarray(finite, dtype=np.float64)))
        is_infinite = False
    else:
        aggregate = None
        is_infinite = None

    return {
        "psnr": aggregate,
        "psnr_is_infinite": is_infinite,
        "psnr_infinite_frame_count": infinite_count,
        "psnr_finite_frame_count": finite_count,
        "psnr_valid_frame_count": valid_count,
        "psnr_invalid_frame_count": invalid_count,
        "psnr_aggregation_policy": (
            "positive-infinity-if-any-participating-frame-is-perfect; "
            "strict-JSON numeric psnr is null exactly when the aggregate is "
            "infinite or unavailable; consult psnr_is_infinite and counts"
        ),
    }


def psnr_record_complete(record: dict[str, Any]) -> bool:
    """Return whether a record contains a completed finite or infinite PSNR."""
    if record.get("psnr_is_infinite") is True:
        try:
            return int(record.get("psnr_infinite_frame_count") or 0) > 0
        except (TypeError, ValueError):
            return False
    value = record.get("psnr")
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _valid_box_mean(array: np.ndarray, window: int) -> np.ndarray:
    """Compute valid-window means over the first two axes using integral sums."""
    if array.ndim != 3:
        raise ValueError(f"expected H,W,C array, got {array.shape}")
    height, width, _ = array.shape
    if window < 1 or window > min(height, width):
        raise ValueError(
            f"SSIM window {window} does not fit image shape {array.shape}"
        )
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


def ssim_uint8(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    window: int = 7,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """Return mean RGB SSIM using the standard 7x7 uniform-window contract.

    This matches the mathematical settings used by ``skimage`` for
    ``structural_similarity(..., channel_axis=2, data_range=255)``:
    uniform 7x7 windows and sample covariance.  Computing only valid windows is
    equivalent to cropping the three-pixel boundary from the full SSIM map.
    """
    if pred.shape != target.shape:
        raise ValueError(f"SSIM shape mismatch: {pred.shape} != {target.shape}")
    if pred.ndim != 3 or pred.shape[2] not in (1, 3, 4):
        raise ValueError(f"expected H,W,C image, got {pred.shape}")

    x = pred.astype(np.float64)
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
    numerator = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    denominator = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    score = numerator / denominator
    return float(np.mean(score))


def ematch_set_error(
    m_gt: Set[int],
    m_pred: Set[int],
    *,
    score: str = EMATCH_DEFAULT_SCORE,
) -> dict[str, Any]:
    """Score the source-keypoint index sets used by EMatch.

    Submitted StereoGenBench tables used ``containment``.  Jaccard remains
    available as an explicitly selected sensitivity score.
    """
    n_gt = len(m_gt)
    n_pred = len(m_pred)
    inter = len(m_gt.intersection(m_pred))
    union = len(m_gt.union(m_pred))

    common: dict[str, Any] = {
        "m_inter": inter,
        "m_union": union,
        "e_match_score": score,
    }
    if union == 0:
        return {
            **common,
            "e_match": None,
            "e_match_denominator": 0,
            "e_match_empty_set_case": "both_empty",
        }

    if score == "jaccard":
        denominator = union
        similarity = inter / denominator
    elif score == "dice":
        denominator = n_gt + n_pred
        similarity = 2.0 * inter / denominator
    elif score == "containment":
        denominator = min(n_gt, n_pred)
        similarity = inter / denominator if denominator else 0.0
    elif score == "gt_recall":
        denominator = n_gt
        similarity = inter / denominator if denominator else 0.0
    elif score == "pred_precision":
        denominator = n_pred
        similarity = inter / denominator if denominator else 0.0
    else:
        raise ValueError(f"unsupported EMatch score mode: {score}")

    value = min(100.0, max(0.0, float((1.0 - similarity) * 100.0)))
    return {
        **common,
        "e_match": value,
        "e_match_denominator": denominator,
        "e_match_empty_set_case": (
            "one_empty" if (n_gt == 0 or n_pred == 0) else "neither_empty"
        ),
    }
