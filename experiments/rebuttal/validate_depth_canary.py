"""Fail-closed CPU validator for ``EXP-DEPTH-CANARY-01``.

The validator does not run Unreal Engine and does not infer renderer semantics
from released scenes.  It consumes a pre-frozen analytic-fixture design, the
fixture expectations, and renderer observations produced elsewhere.  It then
checks source hashes, the canonical log-depth codec, fixture completeness,
boundary semantics, and optical-axis versus ray-range agreement.

Hash, schema, or structural mismatches raise ``ValueError`` and produce no
output.  Missing observations, invalid pixels in normal fixtures, codec
contract failures, insufficient coverage, or failed boundary fixtures yield a
``PARTIAL`` result.  With complete valid evidence, a convention is supported
only when it passes every required normal fixture and the competing convention
fails at least one predeclared discriminative fixture.  Otherwise the result is
``INCONCLUSIVE``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from analysis_core import file_sha256, percentile


SCHEMA_VERSION = "stereogenbench-depth-canary-decision-v1"
CONFIG_SCHEMA_VERSION = "stereogenbench-depth-canary-config-v1"
VALIDATOR_VERSION = "1.0.0"
EXPERIMENT_ID = "EXP-DEPTH-CANARY-01"

DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 5000.0
DEPTH_RATIO = DEPTH_MAX_M / DEPTH_MIN_M
INVALID_CODE = 0
LOWER_CODE = 1
UPPER_CODE = 65535
VALID_LEVELS = 65534

NORMAL_FIXTURE_TYPES = {"fronto_parallel", "slanted", "off_axis"}
FIXTURE_TYPES = NORMAL_FIXTURE_TYPES | {"boundary"}
BOUNDARY_LABELS = {"none", "invalid", "lower", "upper"}

MANIFEST_COLUMNS = {
    "fixture_id",
    "sample_id",
    "fixture_type",
    "expected_valid",
    "expected_boundary",
    "plane_distance_m",
    "plane_slant_deg",
    "fov_deg",
    "baseline_m",
    "fx_px",
    "fy_px",
    "cx_px",
    "cy_px",
    "camera_pose_id",
    "pixel_x",
    "pixel_y",
    "expected_optical_axis_m",
    "expected_ray_range_m",
    "expected_optical_axis_code",
    "expected_ray_range_code",
    "expected_optical_axis_projection_x_px",
    "expected_optical_axis_projection_y_px",
    "expected_ray_range_projection_x_px",
    "expected_ray_range_projection_y_px",
}

OBSERVATION_COLUMNS = {
    "fixture_id",
    "sample_id",
    "raw_depth_m",
    "encoded_code",
    "decoded_depth_m",
    "observed_valid",
    "observed_boundary",
    "observed_projection_x_px",
    "observed_projection_y_px",
}

CONFIG_KEYS = {
    "schema_version",
    "experiment_id",
    "renderer_provenance",
    "fixture_manifest_sha256",
    "required_normal_fixture_ids",
    "discriminative_fixture_ids",
    "required_boundary_fixture_ids",
    "minimum_fixture_coverage",
    "tolerances",
    "codec",
}

RENDERER_PROVENANCE_KEYS = {
    "unreal_version",
    "generation_build_sha256",
    "scene_sha256",
    "material_sha256",
    "render_command_sha256",
}

TOLERANCE_KEYS = {
    "code_units",
    "metres",
    "projection_residual_px",
}

CODEC_KEYS = {
    "encoding",
    "invalid_code",
    "min_depth_m",
    "max_depth_m",
    "valid_levels",
    "rounding",
}

SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def _require_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _require_list(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _require_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _require_number(
    value: object,
    label: str,
    *,
    minimum: float | None = None,
    positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    if positive and result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _require_int(
    value: object,
    label: str,
    *,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return value


def _require_sha256(value: object, label: str) -> str:
    text = _require_string(value, label)
    if not SHA256_PATTERN.fullmatch(text):
        raise ValueError(f"{label} must be a 64-character SHA-256 hex digest")
    return text.lower()


def _require_exact_keys(
    value: dict[str, Any],
    expected: set[str],
    label: str,
) -> None:
    actual = set(value)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise ValueError(
            f"{label} schema mismatch: missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )


def _require_unique_strings(value: object, label: str) -> list[str]:
    items = _require_list(value, label)
    result = [
        _require_string(item, f"{label}[{index}]")
        for index, item in enumerate(items)
    ]
    if not result:
        raise ValueError(f"{label} must not be empty")
    if len(result) != len(set(result)):
        raise ValueError(f"{label} must contain unique values")
    return result


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read valid JSON from {path}") from error
    return _require_mapping(decoded, label)


def _parse_bool(text: str, label: str) -> bool:
    normalized = text.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{label} must be exactly true or false")


def _parse_optional_number(text: str, label: str) -> float | None:
    normalized = text.strip()
    if not normalized:
        return None
    try:
        value = float(normalized)
    except ValueError as error:
        raise ValueError(f"{label} must be numeric or empty") from error
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite when present")
    return value


def _parse_required_number(text: str, label: str) -> float:
    value = _parse_optional_number(text, label)
    if value is None:
        raise ValueError(f"{label} must not be empty")
    return value


def _parse_required_int(
    text: str,
    label: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    normalized = text.strip()
    try:
        value = int(normalized)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer") from error
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be <= {maximum}")
    return value


def _encode_depth_m(depth_m: float | None) -> int:
    if depth_m is None or not math.isfinite(depth_m) or depth_m < 0.0:
        return INVALID_CODE
    clipped = min(max(depth_m, DEPTH_MIN_M), DEPTH_MAX_M)
    normalized = math.log(clipped / DEPTH_MIN_M) / math.log(DEPTH_RATIO)
    code = round(normalized * VALID_LEVELS) + 1
    return min(max(int(code), LOWER_CODE), UPPER_CODE)


def _decode_depth_code(code: int) -> float | None:
    if code == INVALID_CODE:
        return None
    exponent = (code - 1.0) / VALID_LEVELS
    if code == UPPER_CODE:
        return DEPTH_MAX_M
    return DEPTH_MIN_M * (DEPTH_RATIO**exponent)


def _code_semantics(code: int) -> tuple[bool, str]:
    if code == INVALID_CODE:
        return False, "invalid"
    if code == LOWER_CODE:
        return True, "lower"
    if code == UPPER_CODE:
        return True, "upper"
    return True, "none"


def _load_config(path: Path) -> dict[str, Any]:
    config = _load_json_object(path, "config root")
    _require_exact_keys(config, CONFIG_KEYS, "config")
    if config["schema_version"] != CONFIG_SCHEMA_VERSION:
        raise ValueError(
            "config schema_version mismatch: "
            f"expected {CONFIG_SCHEMA_VERSION!r}"
        )
    if config["experiment_id"] != EXPERIMENT_ID:
        raise ValueError(f"config experiment_id must be {EXPERIMENT_ID!r}")

    renderer_provenance = _require_mapping(
        config["renderer_provenance"],
        "renderer_provenance",
    )
    _require_exact_keys(
        renderer_provenance,
        RENDERER_PROVENANCE_KEYS,
        "renderer_provenance",
    )
    validated_renderer_provenance = {
        "unreal_version": _require_string(
            renderer_provenance["unreal_version"],
            "renderer_provenance.unreal_version",
        ),
        "generation_build_sha256": _require_sha256(
            renderer_provenance["generation_build_sha256"],
            "renderer_provenance.generation_build_sha256",
        ),
        "scene_sha256": _require_sha256(
            renderer_provenance["scene_sha256"],
            "renderer_provenance.scene_sha256",
        ),
        "material_sha256": _require_sha256(
            renderer_provenance["material_sha256"],
            "renderer_provenance.material_sha256",
        ),
        "render_command_sha256": _require_sha256(
            renderer_provenance["render_command_sha256"],
            "renderer_provenance.render_command_sha256",
        ),
    }

    normal_ids = _require_unique_strings(
        config["required_normal_fixture_ids"],
        "required_normal_fixture_ids",
    )
    discriminative_ids = _require_unique_strings(
        config["discriminative_fixture_ids"],
        "discriminative_fixture_ids",
    )
    boundary_ids = _require_unique_strings(
        config["required_boundary_fixture_ids"],
        "required_boundary_fixture_ids",
    )
    if not set(discriminative_ids) <= set(normal_ids):
        raise ValueError(
            "discriminative_fixture_ids must be a subset of "
            "required_normal_fixture_ids"
        )
    if set(normal_ids) & set(boundary_ids):
        raise ValueError("normal and boundary fixture IDs must be disjoint")

    coverage = _require_number(
        config["minimum_fixture_coverage"],
        "minimum_fixture_coverage",
        positive=True,
    )
    if coverage > 1.0:
        raise ValueError("minimum_fixture_coverage must be <= 1")

    tolerances = _require_mapping(config["tolerances"], "tolerances")
    _require_exact_keys(tolerances, TOLERANCE_KEYS, "tolerances")
    code_units = _require_int(
        tolerances["code_units"],
        "tolerances.code_units",
        minimum=0,
    )
    metres = _require_number(
        tolerances["metres"],
        "tolerances.metres",
        positive=True,
    )
    projection = _require_number(
        tolerances["projection_residual_px"],
        "tolerances.projection_residual_px",
        positive=True,
    )

    codec = _require_mapping(config["codec"], "codec")
    _require_exact_keys(codec, CODEC_KEYS, "codec")
    expected_codec: dict[str, object] = {
        "encoding": "log",
        "invalid_code": INVALID_CODE,
        "min_depth_m": DEPTH_MIN_M,
        "max_depth_m": DEPTH_MAX_M,
        "valid_levels": VALID_LEVELS,
        "rounding": "nearest_even",
    }
    if codec != expected_codec:
        raise ValueError(
            "codec config does not match the canonical released log-depth "
            f"contract: expected {expected_codec}"
        )

    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "renderer_provenance": validated_renderer_provenance,
        "fixture_manifest_sha256": _require_sha256(
            config["fixture_manifest_sha256"],
            "fixture_manifest_sha256",
        ),
        "required_normal_fixture_ids": normal_ids,
        "discriminative_fixture_ids": discriminative_ids,
        "required_boundary_fixture_ids": boundary_ids,
        "minimum_fixture_coverage": coverage,
        "tolerances": {
            "code_units": code_units,
            "metres": metres,
            "projection_residual_px": projection,
        },
        "codec": expected_codec,
    }


def _read_csv_rows(path: Path, expected_columns: set[str], label: str) -> list[dict[str, str]]:
    try:
        stream = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as error:
        raise ValueError(f"Could not read {label}: {path}") from error
    with stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        if columns != expected_columns:
            raise ValueError(
                f"{label} schema mismatch: "
                f"missing={sorted(expected_columns - columns)}, "
                f"extra={sorted(columns - expected_columns)}"
            )
        return [dict(row) for row in reader]


def _load_manifest(
    path: Path,
    config: dict[str, Any],
) -> tuple[dict[str, dict[str, object]], dict[str, list[str]]]:
    raw_rows = _read_csv_rows(path, MANIFEST_COLUMNS, "fixture manifest")
    if not raw_rows:
        raise ValueError("fixture manifest contains no rows")

    rows: dict[str, dict[str, object]] = {}
    fixture_samples: dict[str, list[str]] = defaultdict(list)
    fixture_types: dict[str, str] = {}
    fixture_metadata: dict[str, tuple[object, ...]] = {}

    for row_number, row in enumerate(raw_rows, start=2):
        fixture_id = row["fixture_id"].strip()
        sample_id = row["sample_id"].strip()
        fixture_type = row["fixture_type"].strip()
        camera_pose_id = row["camera_pose_id"].strip()
        if not fixture_id or not sample_id or not camera_pose_id:
            raise ValueError(
                f"Empty fixture_id/sample_id/camera_pose_id in manifest row {row_number}"
            )
        if sample_id in rows:
            raise ValueError(f"Duplicate sample_id in fixture manifest: {sample_id}")
        if fixture_type not in FIXTURE_TYPES:
            raise ValueError(
                f"Unknown fixture_type in manifest row {row_number}: "
                f"{fixture_type!r}"
            )
        prior_type = fixture_types.setdefault(fixture_id, fixture_type)
        if prior_type != fixture_type:
            raise ValueError(
                f"Fixture {fixture_id!r} has inconsistent fixture_type values"
            )

        expected_valid = _parse_bool(
            row["expected_valid"],
            f"manifest row {row_number} expected_valid",
        )
        expected_boundary = row["expected_boundary"].strip()
        if expected_boundary not in BOUNDARY_LABELS:
            raise ValueError(
                f"Unknown expected_boundary in manifest row {row_number}"
            )

        parsed: dict[str, object] = {
            "fixture_id": fixture_id,
            "sample_id": sample_id,
            "fixture_type": fixture_type,
            "expected_valid": expected_valid,
            "expected_boundary": expected_boundary,
            "plane_distance_m": _parse_optional_number(
                row["plane_distance_m"],
                f"manifest row {row_number} plane_distance_m",
            ),
            "plane_slant_deg": _parse_optional_number(
                row["plane_slant_deg"],
                f"manifest row {row_number} plane_slant_deg",
            ),
            "fov_deg": _parse_optional_number(
                row["fov_deg"],
                f"manifest row {row_number} fov_deg",
            ),
            "baseline_m": _parse_optional_number(
                row["baseline_m"],
                f"manifest row {row_number} baseline_m",
            ),
            "fx_px": _parse_optional_number(
                row["fx_px"],
                f"manifest row {row_number} fx_px",
            ),
            "fy_px": _parse_optional_number(
                row["fy_px"],
                f"manifest row {row_number} fy_px",
            ),
            "cx_px": _parse_optional_number(
                row["cx_px"],
                f"manifest row {row_number} cx_px",
            ),
            "cy_px": _parse_optional_number(
                row["cy_px"],
                f"manifest row {row_number} cy_px",
            ),
            "camera_pose_id": camera_pose_id,
            "pixel_x": _parse_required_int(
                row["pixel_x"],
                f"manifest row {row_number} pixel_x",
                minimum=0,
            ),
            "pixel_y": _parse_required_int(
                row["pixel_y"],
                f"manifest row {row_number} pixel_y",
                minimum=0,
            ),
            "expected_optical_axis_m": _parse_optional_number(
                row["expected_optical_axis_m"],
                f"manifest row {row_number} expected_optical_axis_m",
            ),
            "expected_ray_range_m": _parse_optional_number(
                row["expected_ray_range_m"],
                f"manifest row {row_number} expected_ray_range_m",
            ),
            "expected_optical_axis_code": _parse_required_int(
                row["expected_optical_axis_code"],
                f"manifest row {row_number} expected_optical_axis_code",
                minimum=0,
                maximum=UPPER_CODE,
            ),
            "expected_ray_range_code": _parse_required_int(
                row["expected_ray_range_code"],
                f"manifest row {row_number} expected_ray_range_code",
                minimum=0,
                maximum=UPPER_CODE,
            ),
            "expected_optical_axis_projection_x_px": _parse_optional_number(
                row["expected_optical_axis_projection_x_px"],
                (
                    f"manifest row {row_number} "
                    "expected_optical_axis_projection_x_px"
                ),
            ),
            "expected_optical_axis_projection_y_px": _parse_optional_number(
                row["expected_optical_axis_projection_y_px"],
                (
                    f"manifest row {row_number} "
                    "expected_optical_axis_projection_y_px"
                ),
            ),
            "expected_ray_range_projection_x_px": _parse_optional_number(
                row["expected_ray_range_projection_x_px"],
                (
                    f"manifest row {row_number} "
                    "expected_ray_range_projection_x_px"
                ),
            ),
            "expected_ray_range_projection_y_px": _parse_optional_number(
                row["expected_ray_range_projection_y_px"],
                (
                    f"manifest row {row_number} "
                    "expected_ray_range_projection_y_px"
                ),
            ),
        }

        if fixture_type in NORMAL_FIXTURE_TYPES:
            if not expected_valid or expected_boundary != "none":
                raise ValueError(
                    f"Normal fixture row {row_number} must declare valid/none"
                )
            required_geometry = (
                "plane_distance_m",
                "plane_slant_deg",
                "fov_deg",
                "baseline_m",
                "fx_px",
                "fy_px",
                "cx_px",
                "cy_px",
            )
            for field in required_geometry:
                if parsed[field] is None:
                    raise ValueError(
                        f"Normal fixture row {row_number} requires {field}"
                    )
            if float(parsed["plane_distance_m"]) <= 0.0:
                raise ValueError("plane_distance_m must be positive")
            if not 0.0 < float(parsed["fov_deg"]) < 180.0:
                raise ValueError("fov_deg must be in (0, 180)")
            if float(parsed["baseline_m"]) < 0.0:
                raise ValueError("baseline_m must be non-negative")
            if float(parsed["fx_px"]) <= 0.0 or float(parsed["fy_px"]) <= 0.0:
                raise ValueError("fx_px and fy_px must be positive")

            for convention in ("optical_axis", "ray_range"):
                expected_m = parsed[f"expected_{convention}_m"]
                if expected_m is None or not (
                    DEPTH_MIN_M < float(expected_m) < DEPTH_MAX_M
                ):
                    raise ValueError(
                        f"Normal fixture {convention} depth must be strictly "
                        "inside the codec interval"
                    )
                expected_code = int(parsed[f"expected_{convention}_code"])
                if expected_code != _encode_depth_m(float(expected_m)):
                    raise ValueError(
                        f"Manifest expected {convention} code does not match "
                        f"the canonical encoder at row {row_number}"
                    )
                if expected_code in {INVALID_CODE, LOWER_CODE, UPPER_CODE}:
                    raise ValueError(
                        "Normal fixture expected codes must be interior codes"
                    )
                for axis in ("x", "y"):
                    if (
                        parsed[
                            f"expected_{convention}_projection_{axis}_px"
                        ]
                        is None
                    ):
                        raise ValueError(
                            f"Normal fixture row {row_number} requires "
                            f"{convention} projection {axis}"
                        )
        else:
            if expected_boundary == "none":
                raise ValueError(
                    f"Boundary fixture row {row_number} needs a boundary label"
                )
            expected_code = {
                "invalid": INVALID_CODE,
                "lower": LOWER_CODE,
                "upper": UPPER_CODE,
            }[expected_boundary]
            should_be_valid = expected_boundary != "invalid"
            if expected_valid != should_be_valid:
                raise ValueError(
                    f"Boundary fixture validity mismatch at row {row_number}"
                )
            for convention in ("optical_axis", "ray_range"):
                if int(parsed[f"expected_{convention}_code"]) != expected_code:
                    raise ValueError(
                        f"Boundary fixture code mismatch at row {row_number}"
                    )
                expected_m = parsed[f"expected_{convention}_m"]
                if expected_boundary == "invalid":
                    if expected_m is not None:
                        raise ValueError(
                            "Invalid boundary rows require empty expected depths"
                        )
                else:
                    target = (
                        DEPTH_MIN_M
                        if expected_boundary == "lower"
                        else DEPTH_MAX_M
                    )
                    if expected_m is None or not math.isclose(
                        float(expected_m),
                        target,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(
                            f"Boundary fixture expected depth must be {target}"
                        )
                for axis in ("x", "y"):
                    if (
                        parsed[
                            f"expected_{convention}_projection_{axis}_px"
                        ]
                        is not None
                    ):
                        raise ValueError(
                            "Boundary fixtures require empty projection fields"
                        )

        metadata = (
            parsed["fixture_type"],
            parsed["plane_distance_m"],
            parsed["plane_slant_deg"],
            parsed["fov_deg"],
            parsed["baseline_m"],
            parsed["fx_px"],
            parsed["fy_px"],
            parsed["cx_px"],
            parsed["cy_px"],
            parsed["camera_pose_id"],
        )
        prior_metadata = fixture_metadata.setdefault(fixture_id, metadata)
        if prior_metadata != metadata:
            raise ValueError(
                f"Fixture {fixture_id!r} has inconsistent geometry/camera metadata"
            )

        rows[sample_id] = parsed
        fixture_samples[fixture_id].append(sample_id)

    expected_fixture_ids = set(config["required_normal_fixture_ids"]) | set(
        config["required_boundary_fixture_ids"]
    )
    if set(fixture_samples) != expected_fixture_ids:
        raise ValueError(
            "Fixture manifest/config ID mismatch: "
            f"missing={sorted(expected_fixture_ids - set(fixture_samples))}, "
            f"extra={sorted(set(fixture_samples) - expected_fixture_ids)}"
        )

    for fixture_id in config["required_normal_fixture_ids"]:
        if fixture_types[fixture_id] not in NORMAL_FIXTURE_TYPES:
            raise ValueError(
                f"Required normal fixture {fixture_id!r} has type "
                f"{fixture_types[fixture_id]!r}"
            )
    for fixture_id in config["required_boundary_fixture_ids"]:
        if fixture_types[fixture_id] != "boundary":
            raise ValueError(
                f"Required boundary fixture {fixture_id!r} is not boundary type"
            )

    boundary_labels = {
        str(rows[sample_id]["expected_boundary"])
        for fixture_id in config["required_boundary_fixture_ids"]
        for sample_id in fixture_samples[fixture_id]
    }
    if not {"invalid", "lower", "upper"} <= boundary_labels:
        raise ValueError(
            "Boundary fixtures must jointly include invalid, lower, and upper cases"
        )

    return rows, {
        fixture_id: sorted(sample_ids)
        for fixture_id, sample_ids in sorted(fixture_samples.items())
    }


def _load_observations(path: Path) -> dict[str, dict[str, object]]:
    raw_rows = _read_csv_rows(path, OBSERVATION_COLUMNS, "observations CSV")
    rows: dict[str, dict[str, object]] = {}
    for row_number, row in enumerate(raw_rows, start=2):
        fixture_id = row["fixture_id"].strip()
        sample_id = row["sample_id"].strip()
        if not fixture_id or not sample_id:
            raise ValueError(
                f"Empty fixture_id/sample_id in observations row {row_number}"
            )
        if sample_id in rows:
            raise ValueError(f"Duplicate sample_id in observations: {sample_id}")
        boundary = row["observed_boundary"].strip()
        if boundary not in BOUNDARY_LABELS:
            raise ValueError(
                f"Unknown observed_boundary in observations row {row_number}"
            )
        rows[sample_id] = {
            "fixture_id": fixture_id,
            "sample_id": sample_id,
            "raw_depth_m": _parse_optional_number(
                row["raw_depth_m"],
                f"observations row {row_number} raw_depth_m",
            ),
            "encoded_code": _parse_required_int(
                row["encoded_code"],
                f"observations row {row_number} encoded_code",
                minimum=0,
                maximum=UPPER_CODE,
            ),
            "decoded_depth_m": _parse_optional_number(
                row["decoded_depth_m"],
                f"observations row {row_number} decoded_depth_m",
            ),
            "observed_valid": _parse_bool(
                row["observed_valid"],
                f"observations row {row_number} observed_valid",
            ),
            "observed_boundary": boundary,
            "observed_projection_x_px": _parse_optional_number(
                row["observed_projection_x_px"],
                f"observations row {row_number} observed_projection_x_px",
            ),
            "observed_projection_y_px": _parse_optional_number(
                row["observed_projection_y_px"],
                f"observations row {row_number} observed_projection_y_px",
            ),
        }
    return rows


def _verify_hash(path: Path, expected: str, label: str) -> dict[str, object]:
    expected_digest = _require_sha256(expected, f"expected {label} SHA-256")
    if not path.is_file():
        raise ValueError(f"{label} source file does not exist: {path}")
    observed_digest = file_sha256(path)
    if observed_digest != expected_digest:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_digest}, "
            f"observed {observed_digest}"
        )
    return {
        "path": str(path.resolve()),
        "sha256": observed_digest,
        "expected_sha256": expected_digest,
        "hash_verified": True,
    }


def _error_summary(values: list[float]) -> dict[str, object]:
    if not values:
        return {
            "count": 0,
            "max": None,
            "p50": None,
            "p95": None,
        }
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "max": max(ordered),
        "p50": percentile(ordered, 0.50),
        "p95": percentile(ordered, 0.95),
    }


def _common_contract(
    observation: dict[str, object],
    *,
    fixture_type: str,
    metre_tolerance: float,
) -> tuple[bool, list[str], float | None]:
    reasons: list[str] = []
    raw_depth = observation["raw_depth_m"]
    code = int(observation["encoded_code"])
    decoded = observation["decoded_depth_m"]
    expected_code_from_raw = _encode_depth_m(
        None if raw_depth is None else float(raw_depth)
    )
    if code != expected_code_from_raw:
        reasons.append("encoded_code_does_not_match_canonical_encoder")

    canonical_decoded = _decode_depth_code(code)
    codec_decode_error: float | None
    if canonical_decoded is None:
        codec_decode_error = None
        if decoded is not None:
            reasons.append("invalid_code_must_decode_to_empty")
    else:
        if decoded is None:
            codec_decode_error = None
            reasons.append("valid_code_requires_decoded_depth")
        else:
            codec_decode_error = abs(float(decoded) - canonical_decoded)
            if codec_decode_error > metre_tolerance:
                reasons.append("decoded_depth_does_not_match_canonical_decoder")

    expected_valid, expected_boundary = _code_semantics(code)
    if bool(observation["observed_valid"]) != expected_valid:
        reasons.append("observed_valid_disagrees_with_code")
    if str(observation["observed_boundary"]) != expected_boundary:
        reasons.append("observed_boundary_disagrees_with_code")

    projection_present = (
        observation["observed_projection_x_px"] is not None
        and observation["observed_projection_y_px"] is not None
    )
    projection_partially_present = (
        observation["observed_projection_x_px"] is None
    ) != (observation["observed_projection_y_px"] is None)
    if projection_partially_present:
        reasons.append("projection_coordinates_must_be_both_present_or_both_empty")
    if fixture_type in NORMAL_FIXTURE_TYPES and not projection_present:
        reasons.append("normal_fixture_requires_observed_projection")
    if fixture_type == "boundary" and projection_present:
        reasons.append("boundary_fixture_requires_empty_projection")

    return not reasons, reasons, codec_decode_error


def _evaluate_convention(
    manifest: dict[str, object],
    observation: dict[str, object],
    *,
    convention: str,
    common_pass: bool,
    tolerances: dict[str, object],
) -> dict[str, object]:
    expected_m = float(manifest[f"expected_{convention}_m"])
    expected_code = int(manifest[f"expected_{convention}_code"])
    raw = observation["raw_depth_m"]
    decoded = observation["decoded_depth_m"]
    observed_x = observation["observed_projection_x_px"]
    observed_y = observation["observed_projection_y_px"]

    code_error = abs(int(observation["encoded_code"]) - expected_code)
    raw_error = None if raw is None else abs(float(raw) - expected_m)
    decoded_error = (
        None if decoded is None else abs(float(decoded) - expected_m)
    )
    projection_error = None
    if observed_x is not None and observed_y is not None:
        expected_x = float(
            manifest[f"expected_{convention}_projection_x_px"]
        )
        expected_y = float(
            manifest[f"expected_{convention}_projection_y_px"]
        )
        projection_error = math.hypot(
            float(observed_x) - expected_x,
            float(observed_y) - expected_y,
        )

    reasons: list[str] = []
    if not common_pass:
        reasons.append("common_data_contract_failed")
    if not bool(observation["observed_valid"]):
        reasons.append("normal_fixture_observation_is_invalid")
    if str(observation["observed_boundary"]) != "none":
        reasons.append("normal_fixture_observation_is_boundary")
    if code_error > int(tolerances["code_units"]):
        reasons.append("code_tolerance_failed")
    if raw_error is None or raw_error > float(tolerances["metres"]):
        reasons.append("raw_metre_tolerance_failed")
    if decoded_error is None or decoded_error > float(tolerances["metres"]):
        reasons.append("decoded_metre_tolerance_failed")
    if (
        projection_error is None
        or projection_error > float(tolerances["projection_residual_px"])
    ):
        reasons.append("projection_tolerance_failed")

    return {
        "pass": not reasons,
        "reasons": sorted(reasons),
        "code_error_units": code_error,
        "raw_metre_error": raw_error,
        "decoded_metre_error": decoded_error,
        "projection_residual_px": projection_error,
    }


def _evaluate_boundary(
    manifest: dict[str, object],
    observation: dict[str, object],
    *,
    common_pass: bool,
    metre_tolerance: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not common_pass:
        reasons.append("common_data_contract_failed")
    expected_code = int(manifest["expected_optical_axis_code"])
    if int(observation["encoded_code"]) != expected_code:
        reasons.append("boundary_code_mismatch")
    if bool(observation["observed_valid"]) != bool(manifest["expected_valid"]):
        reasons.append("boundary_validity_mismatch")
    if str(observation["observed_boundary"]) != str(
        manifest["expected_boundary"]
    ):
        reasons.append("boundary_label_mismatch")

    expected_m = manifest["expected_optical_axis_m"]
    observed_m = observation["decoded_depth_m"]
    if expected_m is None:
        if observed_m is not None:
            reasons.append("invalid_boundary_decoded_depth_must_be_empty")
    elif observed_m is None or abs(float(observed_m) - float(expected_m)) > metre_tolerance:
        reasons.append("boundary_decoded_metre_tolerance_failed")
    return not reasons, sorted(reasons)


def _design_distinguishability(
    manifest_rows: dict[str, dict[str, object]],
    fixture_samples: dict[str, list[str]],
    config: dict[str, Any],
) -> dict[str, object]:
    tolerances = config["tolerances"]
    fixture_results: dict[str, dict[str, object]] = {}
    for fixture_id in config["discriminative_fixture_ids"]:
        distinguishable_ids: list[str] = []
        max_code_separation = 0
        max_metre_separation = 0.0
        max_projection_separation = 0.0
        for sample_id in fixture_samples[fixture_id]:
            row = manifest_rows[sample_id]
            code_separation = abs(
                int(row["expected_optical_axis_code"])
                - int(row["expected_ray_range_code"])
            )
            metre_separation = abs(
                float(row["expected_optical_axis_m"])
                - float(row["expected_ray_range_m"])
            )
            projection_separation = math.hypot(
                float(row["expected_optical_axis_projection_x_px"])
                - float(row["expected_ray_range_projection_x_px"]),
                float(row["expected_optical_axis_projection_y_px"])
                - float(row["expected_ray_range_projection_y_px"]),
            )
            max_code_separation = max(max_code_separation, code_separation)
            max_metre_separation = max(max_metre_separation, metre_separation)
            max_projection_separation = max(
                max_projection_separation,
                projection_separation,
            )
            if (
                code_separation > int(tolerances["code_units"])
                or metre_separation > float(tolerances["metres"])
                or projection_separation
                > float(tolerances["projection_residual_px"])
            ):
                distinguishable_ids.append(sample_id)
        fixture_results[fixture_id] = {
            "fixture_type": manifest_rows[
                fixture_samples[fixture_id][0]
            ]["fixture_type"],
            "sample_count": len(fixture_samples[fixture_id]),
            "distinguishable_sample_count": len(distinguishable_ids),
            "distinguishable_sample_ids": sorted(distinguishable_ids),
            "max_code_separation_units": max_code_separation,
            "max_metre_separation": max_metre_separation,
            "max_projection_separation_px": max_projection_separation,
            "pass": bool(distinguishable_ids),
        }

    fronto_ids = [
        fixture_id
        for fixture_id, result in fixture_results.items()
        if result["fixture_type"] == "fronto_parallel"
    ]
    slanted_or_off_axis_ids = [
        fixture_id
        for fixture_id, result in fixture_results.items()
        if result["fixture_type"] in {"slanted", "off_axis"}
    ]
    all_fixture_pass = all(
        bool(result["pass"]) for result in fixture_results.values()
    )
    family_pass = bool(fronto_ids) and bool(slanted_or_off_axis_ids)
    normal_rows = [
        manifest_rows[sample_ids[0]]
        for fixture_id, sample_ids in fixture_samples.items()
        if fixture_id in config["required_normal_fixture_ids"]
    ]
    distinct_fov_deg = sorted({float(row["fov_deg"]) for row in normal_rows})
    distinct_baseline_m = sorted(
        {float(row["baseline_m"]) for row in normal_rows}
    )
    settings_pass = len(distinct_fov_deg) >= 2 and len(distinct_baseline_m) >= 2
    if not all_fixture_pass or not family_pass or not settings_pass:
        raise ValueError(
            "Predeclared discriminative fixtures must each separate the two "
            "conventions beyond at least one frozen tolerance and must include "
            "both fronto_parallel and slanted/off_axis families, at least two "
            "FOV settings, and at least two baseline settings"
        )
    return {
        "rule": (
            "each predeclared discriminative fixture must contain at least one "
            "sample whose optical-axis/ray-range expectations differ by more "
            "than the corresponding frozen code, metre, or projection tolerance"
        ),
        "fronto_parallel_fixture_ids": sorted(fronto_ids),
        "slanted_or_off_axis_fixture_ids": sorted(slanted_or_off_axis_ids),
        "distinct_fov_deg": distinct_fov_deg,
        "distinct_baseline_m": distinct_baseline_m,
        "fixtures": fixture_results,
        "pass": True,
    }


def validate_depth_canary(
    config_path: Path,
    fixture_manifest_path: Path,
    observations_path: Path,
    *,
    expected_config_sha256: str,
    expected_observations_sha256: str,
    raw_artifact_path: Path,
    expected_raw_artifact_sha256: str,
    encoded_artifact_path: Path,
    expected_encoded_artifact_sha256: str,
    decoded_artifact_path: Path,
    expected_decoded_artifact_sha256: str,
) -> dict[str, object]:
    """Validate a renderer-generated depth canary without running Unreal."""

    config_path = config_path.resolve()
    fixture_manifest_path = fixture_manifest_path.resolve()
    observations_path = observations_path.resolve()
    raw_artifact_path = raw_artifact_path.resolve()
    encoded_artifact_path = encoded_artifact_path.resolve()
    decoded_artifact_path = decoded_artifact_path.resolve()

    config_source = _verify_hash(
        config_path,
        expected_config_sha256,
        "frozen config",
    )
    config = _load_config(config_path)
    manifest_source = _verify_hash(
        fixture_manifest_path,
        str(config["fixture_manifest_sha256"]),
        "fixture manifest",
    )
    observations_source = _verify_hash(
        observations_path,
        expected_observations_sha256,
        "observations CSV",
    )
    raw_source = _verify_hash(
        raw_artifact_path,
        expected_raw_artifact_sha256,
        "raw artifact",
    )
    encoded_source = _verify_hash(
        encoded_artifact_path,
        expected_encoded_artifact_sha256,
        "encoded artifact",
    )
    decoded_source = _verify_hash(
        decoded_artifact_path,
        expected_decoded_artifact_sha256,
        "decoded artifact",
    )

    manifest_rows, fixture_samples = _load_manifest(
        fixture_manifest_path,
        config,
    )
    observations = _load_observations(observations_path)

    unexpected_ids = set(observations) - set(manifest_rows)
    if unexpected_ids:
        raise ValueError(
            f"Observations contain unexpected sample IDs: {sorted(unexpected_ids)}"
        )
    for sample_id, observation in observations.items():
        if observation["fixture_id"] != manifest_rows[sample_id]["fixture_id"]:
            raise ValueError(
                f"Observation fixture_id mismatch for sample {sample_id!r}"
            )

    design = _design_distinguishability(
        manifest_rows,
        fixture_samples,
        config,
    )
    tolerances = config["tolerances"]
    minimum_coverage = float(config["minimum_fixture_coverage"])

    fixture_results: dict[str, dict[str, object]] = {}
    all_missing_ids: list[str] = []
    partial_reasons: set[str] = set()
    total_common_mismatches = 0
    total_normal_invalid = 0

    for fixture_id in sorted(fixture_samples):
        sample_ids = fixture_samples[fixture_id]
        first_manifest = manifest_rows[sample_ids[0]]
        fixture_type = str(first_manifest["fixture_type"])
        missing_ids = [
            sample_id for sample_id in sample_ids if sample_id not in observations
        ]
        all_missing_ids.extend(missing_ids)
        observed_ids = [
            sample_id for sample_id in sample_ids if sample_id in observations
        ]
        valid_count = sum(
            bool(observations[sample_id]["observed_valid"])
            for sample_id in observed_ids
        )
        invalid_count = len(observed_ids) - valid_count
        observation_coverage = len(observed_ids) / len(sample_ids)
        valid_coverage = (
            valid_count / len(sample_ids)
            if fixture_type in NORMAL_FIXTURE_TYPES
            else None
        )

        common_by_sample: dict[str, tuple[bool, list[str], float | None]] = {}
        common_mismatch_ids: list[str] = []
        common_reason_counts: dict[str, int] = defaultdict(int)
        codec_decode_errors: list[float] = []
        for sample_id in observed_ids:
            result = _common_contract(
                observations[sample_id],
                fixture_type=fixture_type,
                metre_tolerance=float(tolerances["metres"]),
            )
            common_by_sample[sample_id] = result
            if result[2] is not None:
                codec_decode_errors.append(float(result[2]))
            if not result[0]:
                common_mismatch_ids.append(sample_id)
                for reason in result[1]:
                    common_reason_counts[reason] += 1

        total_common_mismatches += len(common_mismatch_ids)
        base: dict[str, object] = {
            "fixture_id": fixture_id,
            "fixture_type": fixture_type,
            "geometry": {
                "plane_distance_m": first_manifest["plane_distance_m"],
                "plane_slant_deg": first_manifest["plane_slant_deg"],
                "fov_deg": first_manifest["fov_deg"],
                "baseline_m": first_manifest["baseline_m"],
                "fx_px": first_manifest["fx_px"],
                "fy_px": first_manifest["fy_px"],
                "cx_px": first_manifest["cx_px"],
                "cy_px": first_manifest["cy_px"],
                "camera_pose_id": first_manifest["camera_pose_id"],
            },
            "total": len(sample_ids),
            "observed": len(observed_ids),
            "valid": valid_count,
            "invalid": invalid_count,
            "missing": len(missing_ids),
            "missing_sample_ids": sorted(missing_ids),
            "observation_coverage": observation_coverage,
            "valid_coverage": valid_coverage,
            "minimum_fixture_coverage": minimum_coverage,
            "coverage_pass": (
                valid_coverage >= minimum_coverage
                if valid_coverage is not None
                else observation_coverage == 1.0
            ),
            "data_contract_mismatch_count": len(common_mismatch_ids),
            "data_contract_mismatch_sample_ids": sorted(common_mismatch_ids),
            "data_contract_reason_counts": dict(
                sorted(common_reason_counts.items())
            ),
            "canonical_decode_error_m": _error_summary(codec_decode_errors),
        }

        if fixture_type in NORMAL_FIXTURE_TYPES:
            total_normal_invalid += invalid_count
            convention_results: dict[str, dict[str, object]] = {}
            for convention in ("optical_axis", "ray_range"):
                sample_results: dict[str, dict[str, object]] = {}
                code_errors: list[float] = []
                raw_errors: list[float] = []
                decoded_errors: list[float] = []
                projection_errors: list[float] = []
                mismatch_ids: list[str] = []
                reason_counts: dict[str, int] = defaultdict(int)
                for sample_id in observed_ids:
                    result = _evaluate_convention(
                        manifest_rows[sample_id],
                        observations[sample_id],
                        convention=convention,
                        common_pass=common_by_sample[sample_id][0],
                        tolerances=tolerances,
                    )
                    sample_results[sample_id] = result
                    code_errors.append(float(result["code_error_units"]))
                    if result["raw_metre_error"] is not None:
                        raw_errors.append(float(result["raw_metre_error"]))
                    if result["decoded_metre_error"] is not None:
                        decoded_errors.append(
                            float(result["decoded_metre_error"])
                        )
                    if result["projection_residual_px"] is not None:
                        projection_errors.append(
                            float(result["projection_residual_px"])
                        )
                    if not result["pass"]:
                        mismatch_ids.append(sample_id)
                        for reason in result["reasons"]:
                            reason_counts[str(reason)] += 1

                fixture_pass = (
                    not missing_ids
                    and valid_coverage is not None
                    and valid_coverage >= minimum_coverage
                    and invalid_count == 0
                    and not common_mismatch_ids
                    and not mismatch_ids
                )
                convention_results[convention] = {
                    "pass": fixture_pass,
                    "mismatch_count": len(mismatch_ids),
                    "mismatch_sample_ids": sorted(mismatch_ids),
                    "reason_counts": dict(sorted(reason_counts.items())),
                    "code_error_units": _error_summary(code_errors),
                    "raw_metre_error": _error_summary(raw_errors),
                    "decoded_metre_error": _error_summary(decoded_errors),
                    "projection_residual_px": _error_summary(
                        projection_errors
                    ),
                    "sample_results": dict(sorted(sample_results.items())),
                }
            base["mismatch_count"] = len(common_mismatch_ids)
            base["conventions"] = convention_results
        else:
            boundary_mismatch_ids: list[str] = []
            boundary_reason_counts: dict[str, int] = defaultdict(int)
            boundary_sample_results: dict[str, dict[str, object]] = {}
            for sample_id in observed_ids:
                passed, reasons = _evaluate_boundary(
                    manifest_rows[sample_id],
                    observations[sample_id],
                    common_pass=common_by_sample[sample_id][0],
                    metre_tolerance=float(tolerances["metres"]),
                )
                boundary_sample_results[sample_id] = {
                    "pass": passed,
                    "reasons": reasons,
                }
                if not passed:
                    boundary_mismatch_ids.append(sample_id)
                    for reason in reasons:
                        boundary_reason_counts[reason] += 1
            boundary_pass = (
                not missing_ids
                and observation_coverage == 1.0
                and not common_mismatch_ids
                and not boundary_mismatch_ids
            )
            base["mismatch_count"] = len(boundary_mismatch_ids)
            base["boundary"] = {
                "pass": boundary_pass,
                "mismatch_count": len(boundary_mismatch_ids),
                "mismatch_sample_ids": sorted(boundary_mismatch_ids),
                "reason_counts": dict(sorted(boundary_reason_counts.items())),
                "sample_results": dict(sorted(boundary_sample_results.items())),
            }
        fixture_results[fixture_id] = base

    if all_missing_ids:
        partial_reasons.add("missing_observations")
    if total_common_mismatches:
        partial_reasons.add("data_contract_mismatch")
    if total_normal_invalid:
        partial_reasons.add("invalid_observations_in_normal_fixtures")

    normal_fixture_ids = list(config["required_normal_fixture_ids"])
    boundary_fixture_ids = list(config["required_boundary_fixture_ids"])
    coverage_failures = [
        fixture_id
        for fixture_id in normal_fixture_ids
        if not bool(fixture_results[fixture_id]["coverage_pass"])
    ]
    if coverage_failures:
        partial_reasons.add("normal_fixture_coverage_below_minimum")

    boundary_pass = all(
        bool(fixture_results[fixture_id]["boundary"]["pass"])
        for fixture_id in boundary_fixture_ids
    )
    if not boundary_pass:
        partial_reasons.add("boundary_contract_failed")

    completeness_pass = not partial_reasons
    convention_fixture_pass: dict[str, dict[str, bool]] = {}
    convention_all_pass: dict[str, bool] = {}
    for convention in ("optical_axis", "ray_range"):
        convention_fixture_pass[convention] = {
            fixture_id: bool(
                fixture_results[fixture_id]["conventions"][convention]["pass"]
            )
            for fixture_id in normal_fixture_ids
        }
        convention_all_pass[convention] = all(
            convention_fixture_pass[convention].values()
        )

    discriminative_ids = list(config["discriminative_fixture_ids"])
    ray_failed_discriminative = [
        fixture_id
        for fixture_id in discriminative_ids
        if not convention_fixture_pass["ray_range"][fixture_id]
    ]
    optical_failed_discriminative = [
        fixture_id
        for fixture_id in discriminative_ids
        if not convention_fixture_pass["optical_axis"][fixture_id]
    ]
    optical_supported = (
        completeness_pass
        and convention_all_pass["optical_axis"]
        and bool(ray_failed_discriminative)
    )
    ray_supported = (
        completeness_pass
        and convention_all_pass["ray_range"]
        and bool(optical_failed_discriminative)
    )
    if optical_supported and ray_supported:
        raise ValueError("Internal decision contradiction: both conventions supported")

    if not completeness_pass:
        claim_status = "PARTIAL"
    elif optical_supported:
        claim_status = "OPTICAL_AXIS_SUPPORTED"
    elif ray_supported:
        claim_status = "RAY_RANGE_SUPPORTED"
    else:
        claim_status = "INCONCLUSIVE"

    if (
        completeness_pass
        and convention_all_pass["optical_axis"]
        and convention_all_pass["ray_range"]
    ):
        inconclusive_reason = "both_conventions_passed"
    elif (
        completeness_pass
        and not convention_all_pass["optical_axis"]
        and not convention_all_pass["ray_range"]
    ):
        inconclusive_reason = "both_conventions_failed"
    elif completeness_pass and not (optical_supported or ray_supported):
        inconclusive_reason = (
            "the_competing_convention_did_not_fail_a_predeclared_"
            "discriminative_fixture"
        )
    else:
        inconclusive_reason = None

    validator_path = Path(__file__).resolve()
    return {
        "schema_version": SCHEMA_VERSION,
        "validator": {
            "name": validator_path.name,
            "version": VALIDATOR_VERSION,
            "output_schema_version": SCHEMA_VERSION,
            "source_sha256": file_sha256(validator_path),
        },
        "experiment_id": EXPERIMENT_ID,
        "provenance": {
            "frozen_config": config_source,
            "fixture_manifest": manifest_source,
            "observations": observations_source,
            "raw_artifact": raw_source,
            "encoded_artifact": encoded_source,
            "decoded_artifact": decoded_source,
        },
        "configuration": {
            "config_schema_version": config["schema_version"],
            "renderer_provenance": config["renderer_provenance"],
            "required_normal_fixture_ids": normal_fixture_ids,
            "discriminative_fixture_ids": discriminative_ids,
            "required_boundary_fixture_ids": boundary_fixture_ids,
            "minimum_fixture_coverage": minimum_coverage,
            "tolerances": tolerances,
            "codec": config["codec"],
        },
        "design_distinguishability": design,
        "fixture_results": fixture_results,
        "denominator_and_completeness": {
            "total_expected": len(manifest_rows),
            "total_observed": len(observations),
            "total_missing": len(all_missing_ids),
            "missing_sample_ids": sorted(all_missing_ids),
            "normal_invalid_count": total_normal_invalid,
            "data_contract_mismatch_count": total_common_mismatches,
            "normal_coverage_failure_fixture_ids": sorted(coverage_failures),
            "boundary_pass": boundary_pass,
            "completeness_pass": completeness_pass,
            "partial_reasons": sorted(partial_reasons),
        },
        "convention_decisions": {
            "optical_axis": {
                "all_required_fixtures_pass": convention_all_pass[
                    "optical_axis"
                ],
                "fixture_pass": convention_fixture_pass["optical_axis"],
                "competing_failed_discriminative_fixture_ids": (
                    ray_failed_discriminative
                ),
                "supported": optical_supported,
            },
            "ray_range": {
                "all_required_fixtures_pass": convention_all_pass["ray_range"],
                "fixture_pass": convention_fixture_pass["ray_range"],
                "competing_failed_discriminative_fixture_ids": (
                    optical_failed_discriminative
                ),
                "supported": ray_supported,
            },
        },
        "decision_flags": {
            "completeness_pass": completeness_pass,
            "boundary_pass": boundary_pass,
            "optical_axis_supported": optical_supported,
            "ray_range_supported": ray_supported,
        },
        "claim": {
            "status": claim_status,
            "inconclusive_reason": inconclusive_reason,
            "boundary": (
                "This validator establishes renderer semantics only for the "
                "exact hashed Unreal/build artifacts represented by the "
                "analytic fixtures. It does not convert a prior negative "
                "geometry audit into a certificate and does not restore the "
                "retracted Table 3 row."
            ),
            "decision_rule": (
                "Optical-axis is supported iff it passes every required "
                "normal fixture and ray range fails at least one predeclared "
                "discriminative fixture; ray range is symmetric. Both pass, "
                "both fail, or failure only outside the discriminative set is "
                "inconclusive. Missing/invalid evidence, failed coverage, "
                "codec mismatch, or failed boundary fixtures is partial."
            ),
        },
    }


def _write_json(path: Path, value: dict[str, object]) -> str:
    serialized = json.dumps(
        value,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    path.write_text(serialized, encoding="utf-8")
    return file_sha256(path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--fixture-manifest", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--expected-observations-sha256", required=True)
    parser.add_argument("--raw-artifact", type=Path, required=True)
    parser.add_argument("--expected-raw-artifact-sha256", required=True)
    parser.add_argument("--encoded-artifact", type=Path, required=True)
    parser.add_argument("--expected-encoded-artifact-sha256", required=True)
    parser.add_argument("--decoded-artifact", type=Path, required=True)
    parser.add_argument("--expected-decoded-artifact-sha256", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = validate_depth_canary(
        args.config,
        args.fixture_manifest,
        args.observations,
        expected_config_sha256=args.expected_config_sha256,
        expected_observations_sha256=args.expected_observations_sha256,
        raw_artifact_path=args.raw_artifact,
        expected_raw_artifact_sha256=args.expected_raw_artifact_sha256,
        encoded_artifact_path=args.encoded_artifact,
        expected_encoded_artifact_sha256=(
            args.expected_encoded_artifact_sha256
        ),
        decoded_artifact_path=args.decoded_artifact,
        expected_decoded_artifact_sha256=(
            args.expected_decoded_artifact_sha256
        ),
    )
    output_sha256 = _write_json(args.output_json, result)
    print(f"Wrote {args.output_json.resolve()}")
    print(f"output_sha256={output_sha256}")


if __name__ == "__main__":
    main()
