from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


DEPTH_ARCHIVE_VERSION = 1
LEGACY_DEPTH_UNIT = "cm"
TARGET_DEPTH_UNIT = "m"
UINT16_MAX = int(np.iinfo(np.uint16).max)

DEPTH_UNIT_KEY = "depth_unit"
DEPTH_METERS_PER_UNIT_KEY = "depth_meters_per_unit"
DEPTH_SOURCE_UNIT_KEY = "depth_source_unit"
DEPTH_STORAGE_DTYPE_KEY = "depth_storage_dtype"
DEPTH_ARCHIVE_VERSION_KEY = "depth_archive_version"
DEPTH_INVALID_VALUE_COUNT_KEY = "depth_invalid_value_count"
DEPTH_CLIPPED_VALUE_COUNT_KEY = "depth_clipped_value_count"


def _payload_scalar(payload, key: str, default=None):
    if key not in payload.files:
        return default

    value = payload[key]
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return value.item()
        if value.size == 1:
            return value.reshape(()).item()
    return value


def read_depth_archive_metadata(payload) -> Dict[str, object]:
    depth = payload["depth"]
    stored_unit = str(_payload_scalar(payload, DEPTH_UNIT_KEY, "") or "").strip().lower()
    if not stored_unit:
        return {
            "storage_unit": LEGACY_DEPTH_UNIT,
            "meters_per_unit": 0.01,
            "storage_dtype": str(depth.dtype),
            "archive_version": 0,
            "is_legacy": True,
            "invalid_value_count": 0,
            "clipped_value_count": 0,
        }

    meters_per_unit = float(_payload_scalar(payload, DEPTH_METERS_PER_UNIT_KEY, 1.0))
    return {
        "storage_unit": stored_unit,
        "meters_per_unit": meters_per_unit,
        "storage_dtype": str(depth.dtype),
        "archive_version": int(_payload_scalar(payload, DEPTH_ARCHIVE_VERSION_KEY, DEPTH_ARCHIVE_VERSION)),
        "is_legacy": False,
        "source_unit": str(_payload_scalar(payload, DEPTH_SOURCE_UNIT_KEY, "") or "").strip().lower(),
        "invalid_value_count": int(_payload_scalar(payload, DEPTH_INVALID_VALUE_COUNT_KEY, 0)),
        "clipped_value_count": int(_payload_scalar(payload, DEPTH_CLIPPED_VALUE_COUNT_KEY, 0)),
    }


def decode_depth_payload(payload, output_unit: str = LEGACY_DEPTH_UNIT) -> Tuple[np.ndarray, Dict[str, object]]:
    metadata = read_depth_archive_metadata(payload)
    output_unit = str(output_unit or LEGACY_DEPTH_UNIT).strip().lower()
    if output_unit not in (LEGACY_DEPTH_UNIT, TARGET_DEPTH_UNIT):
        raise ValueError(f"Unsupported depth output unit: {output_unit}")

    depth = payload["depth"]
    if metadata["is_legacy"]:
        depth_cm = depth.astype(np.float32, copy=False)
    else:
        storage_unit = str(metadata["storage_unit"])
        if storage_unit == TARGET_DEPTH_UNIT:
            depth_m = depth.astype(np.float32, copy=False) * float(metadata["meters_per_unit"])
            depth_cm = depth_m * 100.0
        elif storage_unit == LEGACY_DEPTH_UNIT:
            depth_cm = depth.astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unsupported stored depth unit: {storage_unit}")

    if output_unit == TARGET_DEPTH_UNIT:
        return depth_cm / 100.0, metadata
    return depth_cm, metadata


def load_depth_archive(depth_path: Path, output_unit: str = LEGACY_DEPTH_UNIT) -> Tuple[np.ndarray, Dict[str, object]]:
    with np.load(depth_path, allow_pickle=False) as payload:
        depth, metadata = decode_depth_payload(payload, output_unit=output_unit)
    return depth, metadata


def build_uint16_meter_archive(
    depth_cm: np.ndarray,
    *,
    frame_numbers: Optional[np.ndarray] = None,
    meters_per_unit: float = 0.1,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    if meters_per_unit <= 0.0:
        raise ValueError("meters_per_unit must be positive")

    depth_cm = np.asarray(depth_cm, dtype=np.float32)
    depth_m = depth_cm / 100.0
    invalid_mask = ~np.isfinite(depth_m)
    if np.any(invalid_mask):
        depth_m = depth_m.copy()
        depth_m[invalid_mask] = 0.0

    quantized_units = np.rint(depth_m / float(meters_per_unit))
    clipped_mask = (quantized_units < 0.0) | (quantized_units > float(UINT16_MAX))
    quantized_units = np.clip(quantized_units, 0.0, float(UINT16_MAX))
    encoded_depth = quantized_units.astype(np.uint16)

    archive_payload: Dict[str, np.ndarray] = {
        "depth": encoded_depth,
        DEPTH_UNIT_KEY: np.asarray(TARGET_DEPTH_UNIT),
        DEPTH_METERS_PER_UNIT_KEY: np.asarray(float(meters_per_unit), dtype=np.float32),
        DEPTH_SOURCE_UNIT_KEY: np.asarray(LEGACY_DEPTH_UNIT),
        DEPTH_STORAGE_DTYPE_KEY: np.asarray("uint16"),
        DEPTH_ARCHIVE_VERSION_KEY: np.asarray(DEPTH_ARCHIVE_VERSION, dtype=np.int32),
        DEPTH_INVALID_VALUE_COUNT_KEY: np.asarray(int(np.count_nonzero(invalid_mask)), dtype=np.int64),
        DEPTH_CLIPPED_VALUE_COUNT_KEY: np.asarray(int(np.count_nonzero(clipped_mask)), dtype=np.int64),
    }
    if frame_numbers is not None:
        archive_payload["frame_numbers"] = np.asarray(frame_numbers, dtype=np.int32)

    restored_depth_cm = encoded_depth.astype(np.float32) * (float(meters_per_unit) * 100.0)
    absolute_error_cm = np.abs(restored_depth_cm - np.nan_to_num(depth_cm, nan=0.0, posinf=0.0, neginf=0.0))
    conversion_stats = {
        "meters_per_unit": float(meters_per_unit),
        "invalid_value_count": int(np.count_nonzero(invalid_mask)),
        "clipped_value_count": int(np.count_nonzero(clipped_mask)),
        "max_source_depth_m": float(np.nanmax(depth_m)) if depth_m.size else 0.0,
        "mean_absolute_error_cm": float(np.mean(absolute_error_cm)) if absolute_error_cm.size else 0.0,
        "max_absolute_error_cm": float(np.max(absolute_error_cm)) if absolute_error_cm.size else 0.0,
    }
    return archive_payload, conversion_stats
