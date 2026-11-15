"""Freeze manifests and the six-condition plan for EXP-G1-ADHERE-01.

This module is intentionally inference-free.  It validates and hash-binds the
released 833-row frame-40 manifest, predeclares the 409-row transform-valid
benchmark-envelope primary subset, and creates a row-complete StereoSpace
conditioning plan.  A previously
frozen 176-row fallback can replace the execution panel only when a separately
hash-bound, post-smoke/pre-output resource decision records that the 833-row
four-shard execution exceeds 28 hours at the two-concurrent-GPU cap.

Every generated artifact is deterministic: no timestamp, absolute input path,
host name, random UUID, or filesystem metadata enters its bytes.  The bundle
directory must not already exist, and validation requires the externally
frozen SHA-256 of the bundle lock.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


EXPERIMENT_ID = "EXP-G1-ADHERE-01"
BASE_MANIFEST_VERSION = "stereogenbench-paired-frame-v2"
PLAN_SCHEMA_VERSION = "stereogenbench-g1-condition-plan-v1"
BUNDLE_LOCK_SCHEMA_VERSION = "stereogenbench-g1-manifest-bundle-lock-v1"
BUDGET_DECISION_SCHEMA_VERSION = "stereogenbench-g1-resource-decision-v1"
PERTURBATION_CONFIG_SCHEMA_VERSION = (
    "stereogenbench-g1-perturbation-config-v2"
)

CONDITIONS = (
    "correct",
    "half_b",
    "double_b",
    "shuffled_b",
    "wrong_fx",
    "product_matched",
)
MAIN_CONTROLS = ("half_b", "double_b", "shuffled_b", "wrong_fx")
PRODUCT_CONDITION = "product_matched"
SHUFFLE_SEED = 20260725
SHUFFLE_MIN_ABS_DELTA_M = Decimal("1e-9")
SHUFFLE_MIN_ABS_LOG2_RATIO = 0.4
BENCHMARK_ENVELOPE_MIN_BASELINE_M = Decimal("0.02")
BENCHMARK_ENVELOPE_MAX_BASELINE_M = Decimal("0.75")
RUNTIME_THRESHOLD_HOURS = Decimal("28")
SHARD_COUNT = 4
CONCURRENT_GPU_CAP = 2
DIRECTION_AGREEMENT_THRESHOLD = 0.8
EQUIVALENCE_MARGIN_DB = 0.2
FAMILY_ALPHA = 0.05

BASE_FIELDNAMES = (
    "manifest_version",
    "sample_id",
    "pair_id",
    "scene_path",
    "scene_label",
    "scene_index",
    "source_camera_index",
    "target_camera_index",
    "frame_index",
    "baseline_cm",
    "baseline_m",
    "fx_px",
    "baseline_bin_cm",
    "scene_bin_coverage",
    "source_rgb_relpath",
    "target_rgb_relpath",
    "source_depth_relpath",
    "target_depth_relpath",
    "baseline_relpath",
    "trajectory_relpath",
    "source_view",
    "target_view",
    "width",
    "height",
    "fps",
    "conditioning_note",
)

PLAN_FIELDNAMES = (
    "sample_id",
    "scene_label",
    "condition",
    "source_baseline_m",
    "target_baseline_m",
    "source_fx_px",
    "target_fx_px",
    "source_fy_px",
    "target_fy_px",
    "source_cx_px",
    "target_cx_px",
    "source_cy_px",
    "target_cy_px",
    "width",
    "height",
    "frame_index",
    "source_rgb_relpath",
    "target_rgb_relpath",
    "shuffled_from_sample_id",
    "shuffle_stratum",
)

EXPECTED_FULL_FILENAME = "expected_full_manifest.csv"
BENCHMARK_ENVELOPE_FILENAME = "analysis_benchmark_envelope_manifest.csv"
EXECUTION_FILENAME = "execution_manifest.csv"
FALLBACK_FILENAME = "expected_fallback_manifest.csv"
FALLBACK_BENCHMARK_ENVELOPE_FILENAME = (
    "analysis_fallback_benchmark_envelope_manifest.csv"
)
PLAN_CSV_FILENAME = "condition_plan.csv"
PLAN_JSON_FILENAME = "condition_plan.json"
CONFIG_FILENAME = "perturbation_config.json"
LOCK_FILENAME = "bundle_lock.json"

SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
NONNEGATIVE_INTEGER_RE = re.compile(r"^(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class ManifestExpectations:
    """Exact production cardinalities; tests may inject a smaller fixture."""

    full_rows: int = 833
    full_scenes: int = 281
    benchmark_envelope_rows: int = 409
    benchmark_envelope_scenes: int = 215
    fallback_rows: int = 176
    fallback_scenes: int = 22
    fallback_pairs: int = 88
    fallback_benchmark_envelope_rows: int = 104
    fallback_benchmark_envelope_scenes: int = 22
    fallback_benchmark_envelope_pairs: int = 52

    def validate(self) -> None:
        for name, value in self.__dict__.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"Manifest expectation {name} must be a positive integer"
                )
        if self.benchmark_envelope_rows > self.full_rows:
            raise ValueError(
                "benchmark_envelope_rows cannot exceed full_rows"
            )
        if self.benchmark_envelope_scenes > self.full_scenes:
            raise ValueError(
                "benchmark_envelope_scenes cannot exceed full_scenes"
            )
        if self.fallback_pairs > self.fallback_rows:
            raise ValueError("fallback_pairs cannot exceed fallback_rows")
        if self.fallback_benchmark_envelope_rows >= self.fallback_rows:
            raise ValueError(
                "fallback_benchmark_envelope_rows must be a strict subset "
                "of fallback_rows"
            )
        if self.fallback_benchmark_envelope_scenes > self.fallback_scenes:
            raise ValueError(
                "fallback_benchmark_envelope_scenes cannot exceed "
                "fallback_scenes"
            )
        if self.fallback_benchmark_envelope_pairs > self.fallback_pairs:
            raise ValueError(
                "fallback_benchmark_envelope_pairs cannot exceed "
                "fallback_pairs"
            )


@dataclass(frozen=True)
class ManifestTable:
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    raw_bytes: bytes
    sha256: str


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _require_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must contain exactly 64 hexadecimal digits")
    return value.lower()


def _require_exact_keys(
    value: Mapping[str, object],
    expected: set[str],
    label: str,
) -> None:
    observed = set(value)
    missing = expected - observed
    unexpected = observed - expected
    if missing or unexpected:
        raise ValueError(
            f"{label} keys must exactly equal {sorted(expected)}; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


def _parse_decimal(value: str, label: str) -> Decimal:
    if value != value.strip() or not value:
        raise ValueError(f"{label} must be a non-empty canonical numeric string")
    try:
        result = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"{label} is not numeric") from error
    if not result.is_finite():
        raise ValueError(f"{label} must be finite")
    return result


def _parse_positive_decimal(value: str, label: str) -> Decimal:
    result = _parse_decimal(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _parse_nonnegative_integer(value: str, label: str) -> int:
    if NONNEGATIVE_INTEGER_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a canonical nonnegative integer")
    return int(value)


def _decimal_text(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError("Cannot serialize a non-finite decimal")
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def _load_manifest(
    path: Path | str,
    *,
    expected_sha256: str,
    label: str,
    allowed_frames: set[int],
) -> ManifestTable:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{label} must be a regular file: {path}")
    expected_hash = _require_sha256(expected_sha256, f"Expected {label} SHA-256")
    raw_bytes = path.read_bytes()
    observed_hash = _bytes_sha256(raw_bytes)
    if observed_hash != expected_hash:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_hash}, "
            f"observed {observed_hash}"
        )
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{label} must be UTF-8 CSV") from error
    if "\x00" in text:
        raise ValueError(f"{label} contains a NUL byte")

    reader = csv.DictReader(io.StringIO(text, newline=""))
    observed_fieldnames = tuple(reader.fieldnames or ())
    if observed_fieldnames != BASE_FIELDNAMES:
        raise ValueError(
            f"{label} header must exactly equal the canonical "
            f"{len(BASE_FIELDNAMES)}-column schema"
        )

    rows: list[dict[str, str]] = []
    sample_ids: set[str] = set()
    for row_number, raw_row in enumerate(reader, start=2):
        if None in raw_row:
            raise ValueError(f"{label} row {row_number} has excess fields")
        row = {key: str(raw_row[key]) for key in BASE_FIELDNAMES}
        for key in (
            "manifest_version",
            "sample_id",
            "pair_id",
            "scene_path",
            "scene_label",
            "source_rgb_relpath",
            "target_rgb_relpath",
            "source_depth_relpath",
            "target_depth_relpath",
            "baseline_relpath",
            "trajectory_relpath",
        ):
            if not row[key] or row[key] != row[key].strip():
                raise ValueError(
                    f"{label} row {row_number} has invalid {key!r}"
                )
        if row["manifest_version"] != BASE_MANIFEST_VERSION:
            raise ValueError(
                f"{label} row {row_number} has unsupported manifest_version"
            )
        sample_id = row["sample_id"]
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id in {label}: {sample_id}")
        sample_ids.add(sample_id)

        frame_index = _parse_nonnegative_integer(
            row["frame_index"], f"{label} row {row_number} frame_index"
        )
        if frame_index not in allowed_frames:
            raise ValueError(
                f"{label} row {row_number} frame_index={frame_index} is not "
                f"in the allowed set {sorted(allowed_frames)}"
            )
        baseline_m = _parse_positive_decimal(
            row["baseline_m"], f"{label} row {row_number} baseline_m"
        )
        baseline_cm = _parse_positive_decimal(
            row["baseline_cm"], f"{label} row {row_number} baseline_cm"
        )
        if abs(baseline_cm - baseline_m * Decimal(100)) > Decimal("1e-8"):
            raise ValueError(
                f"{label} row {row_number} baseline_cm/baseline_m mismatch"
            )
        _parse_positive_decimal(
            row["fx_px"], f"{label} row {row_number} fx_px"
        )
        width = _parse_nonnegative_integer(
            row["width"], f"{label} row {row_number} width"
        )
        height = _parse_nonnegative_integer(
            row["height"], f"{label} row {row_number} height"
        )
        if width <= 0 or height <= 0:
            raise ValueError(f"{label} row {row_number} dimensions must be positive")
        source_camera = _parse_nonnegative_integer(
            row["source_camera_index"],
            f"{label} row {row_number} source_camera_index",
        )
        target_camera = _parse_nonnegative_integer(
            row["target_camera_index"],
            f"{label} row {row_number} target_camera_index",
        )
        if source_camera == target_camera:
            raise ValueError(
                f"{label} row {row_number} source and target cameras must differ"
            )
        rows.append(row)

    if not rows:
        raise ValueError(f"{label} contains no rows")
    return ManifestTable(
        fieldnames=observed_fieldnames,
        rows=tuple(rows),
        raw_bytes=raw_bytes,
        sha256=observed_hash,
    )


def _validate_full_manifest(
    table: ManifestTable,
    expectations: ManifestExpectations,
) -> None:
    if len(table.rows) != expectations.full_rows:
        raise ValueError(
            f"Base manifest must contain exactly {expectations.full_rows} rows; "
            f"observed {len(table.rows)}"
        )
    scenes = {row["scene_label"] for row in table.rows}
    if len(scenes) != expectations.full_scenes:
        raise ValueError(
            f"Base manifest must contain exactly {expectations.full_scenes} "
            f"scenes; observed {len(scenes)}"
        )
    pair_counts = Counter(row["pair_id"] for row in table.rows)
    duplicate_pairs = sorted(pair for pair, count in pair_counts.items() if count != 1)
    if duplicate_pairs:
        raise ValueError(
            "Frame-40 base manifest must have one row per pair_id; "
            f"invalid pair_ids={duplicate_pairs[:5]}"
        )


def _select_benchmark_envelope(
    table: ManifestTable,
    expectations: ManifestExpectations,
) -> tuple[dict[str, str], ...]:
    rows = tuple(
        row
        for row in table.rows
        if BENCHMARK_ENVELOPE_MIN_BASELINE_M
        <= _parse_decimal(row["baseline_m"], "baseline_m")
        <= BENCHMARK_ENVELOPE_MAX_BASELINE_M
    )
    if len(rows) != expectations.benchmark_envelope_rows:
        raise ValueError(
            "Predeclared inclusive benchmark-envelope rule "
            f"{BENCHMARK_ENVELOPE_MIN_BASELINE_M} <= baseline_m <= "
            f"{BENCHMARK_ENVELOPE_MAX_BASELINE_M} must select exactly "
            f"{expectations.benchmark_envelope_rows} rows; observed {len(rows)}"
        )
    scenes = {row["scene_label"] for row in rows}
    if len(scenes) != expectations.benchmark_envelope_scenes:
        raise ValueError(
            "Predeclared benchmark-envelope rule must select exactly "
            f"{expectations.benchmark_envelope_scenes} scenes; observed "
            f"{len(scenes)}"
        )
    return rows


_FALLBACK_CROSSCHECK_FIELDS = tuple(
    field
    for field in BASE_FIELDNAMES
    if field not in {"sample_id", "frame_index", "scene_bin_coverage"}
)


def _validate_fallback_manifest(
    fallback: ManifestTable,
    full: ManifestTable,
    expectations: ManifestExpectations,
) -> None:
    if len(fallback.rows) != expectations.fallback_rows:
        raise ValueError(
            f"Fallback manifest must contain exactly "
            f"{expectations.fallback_rows} rows; observed {len(fallback.rows)}"
        )
    scenes = {row["scene_label"] for row in fallback.rows}
    if len(scenes) != expectations.fallback_scenes:
        raise ValueError(
            f"Fallback manifest must contain exactly "
            f"{expectations.fallback_scenes} scenes; observed {len(scenes)}"
        )
    pairs: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in fallback.rows:
        pairs[row["pair_id"]].append(row)
    if len(pairs) != expectations.fallback_pairs:
        raise ValueError(
            f"Fallback manifest must contain exactly "
            f"{expectations.fallback_pairs} pair_ids; observed {len(pairs)}"
        )
    for pair_id, rows in pairs.items():
        frames = {
            _parse_nonnegative_integer(row["frame_index"], "frame_index")
            for row in rows
        }
        if len(rows) != 2 or frames != {20, 40}:
            raise ValueError(
                f"Fallback pair {pair_id} must contain exactly frames 20 and 40"
            )

    full_by_pair = {row["pair_id"]: row for row in full.rows}
    for fallback_row in fallback.rows:
        pair_id = fallback_row["pair_id"]
        if pair_id not in full_by_pair:
            raise ValueError(
                f"Fallback pair_id is absent from full manifest: {pair_id}"
            )
        full_row = full_by_pair[pair_id]
        mismatched = [
            field
            for field in _FALLBACK_CROSSCHECK_FIELDS
            if fallback_row[field] != full_row[field]
        ]
        if mismatched:
            raise ValueError(
                f"Fallback metadata disagrees with full manifest for "
                f"pair_id={pair_id}: {mismatched}"
            )


def _select_fallback_benchmark_envelope(
    fallback: ManifestTable,
    expectations: ManifestExpectations,
) -> tuple[dict[str, str], ...]:
    rows = tuple(
        row
        for row in fallback.rows
        if BENCHMARK_ENVELOPE_MIN_BASELINE_M
        <= _parse_decimal(row["baseline_m"], "fallback baseline_m")
        <= BENCHMARK_ENVELOPE_MAX_BASELINE_M
    )
    if not rows or len(rows) >= len(fallback.rows):
        raise ValueError(
            "Fallback benchmark-envelope primary panel must be a non-empty "
            "strict subset of the frozen fallback manifest"
        )
    if len(rows) != expectations.fallback_benchmark_envelope_rows:
        raise ValueError(
            "Fallback inclusive benchmark-envelope rule must select exactly "
            f"{expectations.fallback_benchmark_envelope_rows} rows; observed "
            f"{len(rows)}"
        )
    scenes = {row["scene_label"] for row in rows}
    pairs = {row["pair_id"] for row in rows}
    if len(scenes) != expectations.fallback_benchmark_envelope_scenes:
        raise ValueError(
            "Fallback benchmark-envelope panel must contain exactly "
            f"{expectations.fallback_benchmark_envelope_scenes} scenes; observed "
            f"{len(scenes)}"
        )
    if len(pairs) != expectations.fallback_benchmark_envelope_pairs:
        raise ValueError(
            "Fallback benchmark-envelope panel must contain exactly "
            f"{expectations.fallback_benchmark_envelope_pairs} pairs; observed "
            f"{len(pairs)}"
        )
    return rows


def _load_budget_decision(
    path: Path | str,
    *,
    expected_sha256: str,
    expected_full_rows: int,
    expected_fallback_rows: int,
) -> tuple[dict[str, object], str]:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Budget decision must be a regular file: {path}")
    expected_hash = _require_sha256(
        expected_sha256, "Expected budget decision SHA-256"
    )
    raw = path.read_bytes()
    observed_hash = _bytes_sha256(raw)
    if observed_hash != expected_hash:
        raise ValueError(
            "Budget decision SHA-256 mismatch: "
            f"expected {expected_hash}, observed {observed_hash}"
        )
    try:
        value = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Budget decision must be valid UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Budget decision root must be a JSON object")
    _require_exact_keys(
        value,
        {
            "schema_version",
            "status",
            "choice",
            "selected_rows",
            "full_rows",
            "fallback_rows",
            "conditions",
            "shards",
            "concurrent_gpus",
            "all_unfinished_experiments_target_hours",
            "other_experiments_reserved_gpu_hours",
            "non_gpu_and_external_execution_buffer_hours",
            "maximum_projected_wall_hours",
            "safety_factor",
            "observed_max_prediction_seconds",
            "observed_model_load_seconds",
            "projected_full_two_gpu_wall_hours",
            "projected_fallback_two_gpu_wall_hours",
            "smoke_completion_sha256",
            "selection_rule",
            "queue_wait_treatment",
            "reason",
        },
        "budget decision",
    )
    if value["schema_version"] != BUDGET_DECISION_SCHEMA_VERSION:
        raise ValueError("Budget decision schema_version is unsupported")
    if value["status"] != "PASS" or value["choice"] != "fallback":
        raise ValueError("Budget decision must be an executable fallback PASS")
    exact_integer_values = {
        "selected_rows": expected_fallback_rows,
        "full_rows": expected_full_rows,
        "fallback_rows": expected_fallback_rows,
        "conditions": len(CONDITIONS),
        "shards": SHARD_COUNT,
        "concurrent_gpus": CONCURRENT_GPU_CAP,
    }
    for key, expected in exact_integer_values.items():
        if value[key] != expected:
            raise ValueError(
                f"Budget decision {key} must equal {expected}"
            )
    _require_sha256(value["smoke_completion_sha256"], "smoke_completion_sha256")
    threshold = _json_decimal(
        value["maximum_projected_wall_hours"],
        "maximum_projected_wall_hours",
    )
    if threshold != RUNTIME_THRESHOLD_HOURS:
        raise ValueError(
            "Budget decision maximum_projected_wall_hours must equal "
            f"{RUNTIME_THRESHOLD_HOURS}"
        )
    full_projection = _json_decimal(
        value["projected_full_two_gpu_wall_hours"],
        "projected_full_two_gpu_wall_hours",
    )
    fallback_projection = _json_decimal(
        value["projected_fallback_two_gpu_wall_hours"],
        "projected_fallback_two_gpu_wall_hours",
    )
    if full_projection <= RUNTIME_THRESHOLD_HOURS:
        raise ValueError(
            "Fallback is permitted only when "
            "projected_full_two_gpu_wall_hours is strictly greater than 28"
        )
    if fallback_projection <= 0 or fallback_projection > RUNTIME_THRESHOLD_HOURS:
        raise ValueError(
            "Fallback decision requires a positive fallback projection no "
            "greater than the 28-hour budget"
        )
    safety_factor = _json_decimal(value["safety_factor"], "safety_factor")
    prediction_seconds = _json_decimal(
        value["observed_max_prediction_seconds"],
        "observed_max_prediction_seconds",
    )
    model_load_seconds = _json_decimal(
        value["observed_model_load_seconds"],
        "observed_model_load_seconds",
    )
    if safety_factor < 1 or prediction_seconds <= 0 or model_load_seconds < 0:
        raise ValueError("Budget decision timing inputs are invalid")
    for key in (
        "selection_rule",
        "queue_wait_treatment",
        "reason",
    ):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"Budget decision {key} must be non-empty text")
    reserved = value["other_experiments_reserved_gpu_hours"]
    if not isinstance(reserved, dict):
        raise ValueError(
            "other_experiments_reserved_gpu_hours must be an object"
        )
    _require_exact_keys(
        reserved,
        {"resolution_upper_bound", "frame20", "b300_probes", "total"},
        "other_experiments_reserved_gpu_hours",
    )
    reserved_values = {
        key: _json_decimal(value, f"other_experiments_reserved_gpu_hours.{key}")
        for key, value in reserved.items()
    }
    if any(value < 0 for value in reserved_values.values()):
        raise ValueError("Reserved experiment-hour values must be nonnegative")
    if reserved_values["total"] != (
        reserved_values["resolution_upper_bound"]
        + reserved_values["frame20"]
        + reserved_values["b300_probes"]
    ):
        raise ValueError("Reserved experiment-hour total is inconsistent")
    all_target = _json_decimal(
        value["all_unfinished_experiments_target_hours"],
        "all_unfinished_experiments_target_hours",
    )
    non_gpu_buffer = _json_decimal(
        value["non_gpu_and_external_execution_buffer_hours"],
        "non_gpu_and_external_execution_buffer_hours",
    )
    if (
        all_target != Decimal("48")
        or reserved_values["total"] != Decimal("18")
        or non_gpu_buffer != Decimal("2")
        or all_target - reserved_values["total"] - non_gpu_buffer
        != RUNTIME_THRESHOLD_HOURS
    ):
        raise ValueError(
            "Budget arithmetic must freeze 48h total - 18h reservations - "
            "2h non-GPU buffer = 28h G1 maximum"
        )
    return value, observed_hash


def _json_decimal(value: object, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{label} must be numeric")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    result = _parse_decimal(str(value), label)
    return result


def build_numeric_derangement(
    rows: Sequence[Mapping[str, str]],
    *,
    seed: int = SHUFFLE_SEED,
) -> dict[str, Mapping[str, str]]:
    """Return a baseline-ranked, half-cycle donor rotation.

    ``seed`` is applied as a SHA-256 tie-breaker for equal baselines.  For a
    panel of size N the fixed rotation is floor(N/2), so the production
    409-row primary stratum uses shift 204 and its 424-row complement uses
    shift 212.  The mapping fails closed unless every assignment also clears
    both the absolute and log-ratio separation floors.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Derangement seed must be an integer")
    if len(rows) < 2:
        raise ValueError("Numeric derangement requires at least two rows")

    baselines: list[Decimal] = []
    sample_ids: set[str] = set()
    for row in rows:
        sample_id = str(row.get("sample_id", ""))
        if not sample_id or sample_id in sample_ids:
            raise ValueError("Derangement rows require unique non-empty sample_id")
        sample_ids.add(sample_id)
        baseline = _parse_positive_decimal(
            str(row.get("baseline_m", "")),
            f"Derangement baseline_m for {sample_id}",
        )
        baselines.append(baseline)

    def seeded_tie_key(index: int) -> bytes:
        payload = f"{seed}\0{rows[index]['sample_id']}".encode("utf-8")
        return hashlib.sha256(payload).digest()

    recipient_order = sorted(
        range(len(rows)),
        key=lambda index: (
            baselines[index],
            seeded_tie_key(index),
            str(rows[index]["sample_id"]),
        ),
    )
    shift = len(rows) // 2
    donors = recipient_order[shift:] + recipient_order[:shift]

    mapping: dict[str, Mapping[str, str]] = {}
    for recipient_index, donor_index in zip(recipient_order, donors):
        recipient = rows[recipient_index]
        donor = rows[donor_index]
        recipient_baseline = _parse_decimal(
            str(recipient["baseline_m"]), "recipient baseline_m"
        )
        donor_baseline = _parse_decimal(
            str(donor["baseline_m"]), "donor baseline_m"
        )
        absolute_delta = abs(recipient_baseline - donor_baseline)
        log2_ratio = abs(
            math.log2(float(donor_baseline / recipient_baseline))
        )
        if absolute_delta <= SHUFFLE_MIN_ABS_DELTA_M:
            raise ValueError(
                "No numerical baseline derangement: half-rotation violates "
                "|delta baseline_m| > 1e-9"
            )
        if log2_ratio < SHUFFLE_MIN_ABS_LOG2_RATIO:
            raise ValueError(
                "No numerical baseline derangement: half-rotation violates "
                "the frozen minimum "
                "|log2(target/source)| >= 0.4"
            )
        mapping[str(recipient["sample_id"])] = donor

    if set(mapping) != sample_ids:
        raise ValueError("Internal error: derangement does not cover every sample")
    source_multiset = Counter(
        _parse_decimal(str(row["baseline_m"]), "baseline_m") for row in rows
    )
    donor_multiset = Counter(
        _parse_decimal(str(row["baseline_m"]), "baseline_m")
        for row in mapping.values()
    )
    if donor_multiset != source_multiset:
        raise ValueError("Internal error: derangement changed baseline multiset")
    return mapping


def _condition_plan_rows(
    execution_rows: Sequence[Mapping[str, str]],
    *,
    primary_analysis_ids: set[str] | None = None,
    single_stratum_name: str = "expected_manifest",
    primary_stratum_name: str = (
        "predeclared_transform_valid_benchmark_envelope_primary"
    ),
    complement_stratum_name: str = "full_sensitivity_complement",
) -> tuple[list[dict[str, str]], dict[str, dict[str, object]]]:
    if primary_analysis_ids is None:
        strata = [(single_stratum_name, list(execution_rows))]
    else:
        execution_ids = {str(row["sample_id"]) for row in execution_rows}
        if not primary_analysis_ids or not primary_analysis_ids < execution_ids:
            raise ValueError(
                "Primary analysis IDs must be a non-empty proper subset of "
                "the execution manifest"
            )
        strata = [
            (
                primary_stratum_name,
                [
                    row
                    for row in execution_rows
                    if str(row["sample_id"]) in primary_analysis_ids
                ],
            ),
            (
                complement_stratum_name,
                [
                    row
                    for row in execution_rows
                    if str(row["sample_id"]) not in primary_analysis_ids
                ],
            ),
        ]

    shuffled: dict[str, Mapping[str, str]] = {}
    stratum_by_sample: dict[str, str] = {}
    stratum_summary: dict[str, dict[str, object]] = {}
    for stratum_name, stratum_rows in strata:
        stratum_mapping = build_numeric_derangement(
            stratum_rows, seed=SHUFFLE_SEED
        )
        shuffled.update(stratum_mapping)
        stratum_by_sample.update(
            {str(row["sample_id"]): stratum_name for row in stratum_rows}
        )
        absolute_deltas: list[Decimal] = []
        log2_ratios: list[float] = []
        for row in stratum_rows:
            sample_id = str(row["sample_id"])
            source_baseline = _parse_decimal(
                str(row["baseline_m"]), "source baseline_m"
            )
            donor_baseline = _parse_decimal(
                str(stratum_mapping[sample_id]["baseline_m"]),
                "donor baseline_m",
            )
            absolute_deltas.append(abs(donor_baseline - source_baseline))
            log2_ratios.append(
                abs(math.log2(float(donor_baseline / source_baseline)))
            )
        stratum_summary[stratum_name] = {
            "rows": len(stratum_rows),
            "rotation": "baseline_ranked_half_cycle",
            "rotation_shift": len(stratum_rows) // 2,
            "seeded_equal_baseline_tie_break": SHUFFLE_SEED,
            "minimum_observed_absolute_delta_m": _decimal_text(
                min(absolute_deltas)
            ),
            "minimum_observed_abs_log2_ratio": min(log2_ratios),
        }

    output: list[dict[str, str]] = []
    for source in execution_rows:
        sample_id = str(source["sample_id"])
        baseline = _parse_positive_decimal(
            str(source["baseline_m"]), f"{sample_id} baseline_m"
        )
        fx = _parse_positive_decimal(str(source["fx_px"]), f"{sample_id} fx_px")
        width = _parse_nonnegative_integer(str(source["width"]), f"{sample_id} width")
        height = _parse_nonnegative_integer(
            str(source["height"]), f"{sample_id} height"
        )
        cx = Decimal(width) / Decimal(2)
        cy = Decimal(height) / Decimal(2)
        shuffled_source = shuffled[sample_id]
        shuffled_baseline = _parse_positive_decimal(
            str(shuffled_source["baseline_m"]),
            f"Shuffled donor baseline_m for {sample_id}",
        )

        for condition in CONDITIONS:
            target_baseline = baseline
            target_fx = fx
            shuffled_from = ""
            if condition == "half_b":
                target_baseline = baseline * Decimal("0.5")
            elif condition == "double_b":
                target_baseline = baseline * Decimal("2")
            elif condition == "shuffled_b":
                target_baseline = shuffled_baseline
                shuffled_from = str(shuffled_source["sample_id"])
            elif condition == "wrong_fx":
                target_fx = fx * Decimal("0.5")
            elif condition == "product_matched":
                target_baseline = baseline * Decimal("2")
                target_fx = fx * Decimal("0.5")

            row = {
                "sample_id": sample_id,
                "scene_label": str(source["scene_label"]),
                "condition": condition,
                "source_baseline_m": _decimal_text(baseline),
                "target_baseline_m": _decimal_text(target_baseline),
                "source_fx_px": _decimal_text(fx),
                "target_fx_px": _decimal_text(target_fx),
                "source_fy_px": _decimal_text(fx),
                "target_fy_px": _decimal_text(fx),
                "source_cx_px": _decimal_text(cx),
                "target_cx_px": _decimal_text(cx),
                "source_cy_px": _decimal_text(cy),
                "target_cy_px": _decimal_text(cy),
                "width": str(source["width"]),
                "height": str(source["height"]),
                "frame_index": str(source["frame_index"]),
                "source_rgb_relpath": str(source["source_rgb_relpath"]),
                "target_rgb_relpath": str(source["target_rgb_relpath"]),
                "shuffled_from_sample_id": shuffled_from,
                "shuffle_stratum": stratum_by_sample[sample_id],
            }
            output.append(row)
    _validate_condition_rows(output, expected_samples=len(execution_rows))
    return output, stratum_summary


def _validate_condition_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    expected_samples: int,
) -> None:
    if len(rows) != expected_samples * len(CONDITIONS):
        raise ValueError("Condition plan does not contain exactly 6*N rows")
    by_sample: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        if tuple(row) != PLAN_FIELDNAMES:
            raise ValueError("Condition plan row schema/order mismatch")
        by_sample[str(row["sample_id"])].append(row)
    if len(by_sample) != expected_samples:
        raise ValueError("Condition plan sample cardinality mismatch")
    for sample_id, sample_rows in by_sample.items():
        if tuple(row["condition"] for row in sample_rows) != CONDITIONS:
            raise ValueError(
                f"Condition order mismatch for sample_id={sample_id}"
            )
        correct = sample_rows[0]
        source_b = _parse_decimal(correct["source_baseline_m"], "source_baseline_m")
        source_fx = _parse_decimal(correct["source_fx_px"], "source_fx_px")
        for row in sample_rows:
            if row["source_baseline_m"] != correct["source_baseline_m"]:
                raise ValueError("Source baseline changed across conditions")
            if row["source_fx_px"] != correct["source_fx_px"]:
                raise ValueError("Source fx changed across conditions")
            if row["source_fy_px"] != correct["source_fy_px"]:
                raise ValueError("Source fy changed across conditions")
            if row["target_fy_px"] != correct["source_fy_px"]:
                raise ValueError("Target-only fx intervention changed target fy")
            if row["source_cx_px"] != row["target_cx_px"]:
                raise ValueError("Target-only intervention changed cx")
            if row["source_cy_px"] != row["target_cy_px"]:
                raise ValueError("Target-only intervention changed cy")
            if row["shuffle_stratum"] != correct["shuffle_stratum"]:
                raise ValueError("Shuffle stratum changed across conditions")
        expected = {
            "correct": (source_b, source_fx),
            "half_b": (source_b * Decimal("0.5"), source_fx),
            "double_b": (source_b * Decimal("2"), source_fx),
            "wrong_fx": (source_b, source_fx * Decimal("0.5")),
            "product_matched": (
                source_b * Decimal("2"),
                source_fx * Decimal("0.5"),
            ),
        }
        for row in sample_rows:
            condition = row["condition"]
            target_b = _parse_decimal(row["target_baseline_m"], "target_baseline_m")
            target_fx = _parse_decimal(row["target_fx_px"], "target_fx_px")
            if condition == "shuffled_b":
                if abs(target_b - source_b) <= SHUFFLE_MIN_ABS_DELTA_M:
                    raise ValueError(
                        "shuffled_b must have |delta baseline_m| > 1e-9"
                    )
                if (
                    abs(math.log2(float(target_b / source_b)))
                    < SHUFFLE_MIN_ABS_LOG2_RATIO
                ):
                    raise ValueError(
                        "shuffled_b must have "
                        "|log2(target/source)| >= 0.4"
                    )
                if not row["shuffled_from_sample_id"]:
                    raise ValueError("shuffled_b must record its donor sample")
                donor_id = row["shuffled_from_sample_id"]
                if donor_id not in by_sample:
                    raise ValueError("shuffled_b donor is absent from plan")
                donor_stratum = by_sample[donor_id][0]["shuffle_stratum"]
                if donor_stratum != row["shuffle_stratum"]:
                    raise ValueError(
                        "shuffled_b donor crosses a predeclared stratum"
                    )
            else:
                if row["shuffled_from_sample_id"]:
                    raise ValueError(
                        "Only shuffled_b may record a donor sample"
                    )
                if (target_b, target_fx) != expected[condition]:
                    raise ValueError(
                        f"Perturbation semantics mismatch for {condition}"
                    )


def _perturbation_config() -> dict[str, object]:
    return {
        "schema_version": PERTURBATION_CONFIG_SCHEMA_VERSION,
        "conditions": list(CONDITIONS),
        "main_controls": list(MAIN_CONTROLS),
        "product_condition": PRODUCT_CONDITION,
        "direction_agreement_threshold": DIRECTION_AGREEMENT_THRESHOLD,
        "multiplicity": "bonferroni",
        "equivalence_margin": EQUIVALENCE_MARGIN_DB,
        "family_alpha": FAMILY_ALPHA,
        "metric": "psnr",
        "higher_is_better": True,
        "perturbations": {
            "correct": {
                "baseline": {"operation": "identity"},
                "fx": {"operation": "identity"},
            },
            "half_b": {
                "baseline": {"operation": "scale", "factor": 0.5},
                "fx": {"operation": "identity"},
            },
            "double_b": {
                "baseline": {"operation": "scale", "factor": 2.0},
                "fx": {"operation": "identity"},
            },
            "shuffled_b": {
                "baseline": {
                    "operation": "shuffle_across_samples",
                    "seed": SHUFFLE_SEED,
                    "scope": "expected_manifest",
                    "derangement": True,
                },
                "fx": {"operation": "identity"},
            },
            "wrong_fx": {
                "baseline": {"operation": "identity"},
                "fx": {"operation": "scale", "factor": 0.5},
            },
            "product_matched": {
                "baseline": {"operation": "scale", "factor": 2.0},
                "fx": {"operation": "scale", "factor": 0.5},
                "constraint": "preserve_b_times_fx",
            },
        },
    }


def _csv_bytes(
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, object]],
) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=list(fieldnames),
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _artifact_entry(value: bytes, *, rows: int | None = None) -> dict[str, object]:
    result: dict[str, object] = {
        "sha256": _bytes_sha256(value),
        "bytes": len(value),
    }
    if rows is not None:
        result["rows"] = rows
    return result


def prepare_g1_adherence_bundle(
    base_manifest_path: Path | str,
    output_dir: Path | str,
    *,
    expected_base_sha256: str,
    fallback_manifest_path: Path | str | None = None,
    expected_fallback_sha256: str | None = None,
    budget_decision_path: Path | str | None = None,
    expected_budget_decision_sha256: str | None = None,
    expectations: ManifestExpectations = ManifestExpectations(),
) -> dict[str, object]:
    """Create an exclusive, deterministic G1 manifest/plan bundle."""

    expectations.validate()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"Output bundle directory already exists; refusing overwrite: "
            f"{output_dir}"
        )
    if output_dir.parent.exists() and output_dir.parent.is_symlink():
        raise ValueError("Output bundle parent must not be a symlink")

    fallback_arguments = (
        fallback_manifest_path,
        expected_fallback_sha256,
        budget_decision_path,
        expected_budget_decision_sha256,
    )
    fallback_requested = any(value is not None for value in fallback_arguments)
    if fallback_requested and not all(
        value is not None for value in fallback_arguments
    ):
        raise ValueError(
            "Fallback selection requires fallback_manifest_path, "
            "expected_fallback_sha256, budget_decision_path, and "
            "expected_budget_decision_sha256 together"
        )

    full = _load_manifest(
        base_manifest_path,
        expected_sha256=expected_base_sha256,
        label="base frame-40 manifest",
        allowed_frames={40},
    )
    _validate_full_manifest(full, expectations)
    benchmark_envelope_rows = _select_benchmark_envelope(full, expectations)

    fallback: ManifestTable | None = None
    fallback_benchmark_envelope_rows: (
        tuple[dict[str, str], ...] | None
    ) = None
    budget_decision: dict[str, object] | None = None
    budget_decision_hash: str | None = None
    if fallback_requested:
        fallback = _load_manifest(
            fallback_manifest_path,
            expected_sha256=str(expected_fallback_sha256),
            label="frozen fallback manifest",
            allowed_frames={20, 40},
        )
        _validate_fallback_manifest(fallback, full, expectations)
        fallback_benchmark_envelope_rows = (
            _select_fallback_benchmark_envelope(
                fallback, expectations
            )
        )
        budget_decision, budget_decision_hash = _load_budget_decision(
            budget_decision_path,
            expected_sha256=str(expected_budget_decision_sha256),
            expected_full_rows=expectations.full_rows,
            expected_fallback_rows=expectations.fallback_rows,
        )
        execution = fallback
        selection = "fallback"
    else:
        execution = full
        selection = "full"

    if selection == "full":
        condition_rows, shuffle_strata_summary = _condition_plan_rows(
            execution.rows,
            primary_analysis_ids={
                row["sample_id"] for row in benchmark_envelope_rows
            },
        )
    else:
        assert fallback_benchmark_envelope_rows is not None
        condition_rows, shuffle_strata_summary = _condition_plan_rows(
            execution.rows,
            primary_analysis_ids={
                row["sample_id"]
                for row in fallback_benchmark_envelope_rows
            },
            primary_stratum_name=(
                "fallback_predeclared_transform_valid_benchmark_envelope_primary"
            ),
            complement_stratum_name="fallback_sensitivity_complement",
        )
    config_bytes = _json_bytes(_perturbation_config())
    full_bytes = full.raw_bytes
    benchmark_envelope_bytes = _csv_bytes(
        BASE_FIELDNAMES, benchmark_envelope_rows
    )
    execution_bytes = execution.raw_bytes
    plan_csv_bytes = _csv_bytes(PLAN_FIELDNAMES, condition_rows)
    fallback_benchmark_envelope_bytes = (
        None
        if fallback_benchmark_envelope_rows is None
        else _csv_bytes(
            BASE_FIELDNAMES, fallback_benchmark_envelope_rows
        )
    )

    artifacts: dict[str, bytes] = {
        EXPECTED_FULL_FILENAME: full_bytes,
        BENCHMARK_ENVELOPE_FILENAME: benchmark_envelope_bytes,
        EXECUTION_FILENAME: execution_bytes,
        PLAN_CSV_FILENAME: plan_csv_bytes,
        CONFIG_FILENAME: config_bytes,
    }
    if fallback is not None:
        artifacts[FALLBACK_FILENAME] = fallback.raw_bytes
        assert fallback_benchmark_envelope_bytes is not None
        artifacts[FALLBACK_BENCHMARK_ENVELOPE_FILENAME] = (
            fallback_benchmark_envelope_bytes
        )

    artifact_metadata: dict[str, dict[str, object]] = {
        EXPECTED_FULL_FILENAME: _artifact_entry(
            full_bytes, rows=len(full.rows)
        ),
        BENCHMARK_ENVELOPE_FILENAME: _artifact_entry(
            benchmark_envelope_bytes, rows=len(benchmark_envelope_rows)
        ),
        EXECUTION_FILENAME: _artifact_entry(
            execution_bytes, rows=len(execution.rows)
        ),
        PLAN_CSV_FILENAME: _artifact_entry(
            plan_csv_bytes, rows=len(condition_rows)
        ),
        CONFIG_FILENAME: _artifact_entry(config_bytes),
    }
    if fallback is not None:
        artifact_metadata[FALLBACK_FILENAME] = _artifact_entry(
            fallback.raw_bytes, rows=len(fallback.rows)
        )
        assert fallback_benchmark_envelope_bytes is not None
        assert fallback_benchmark_envelope_rows is not None
        artifact_metadata[
            FALLBACK_BENCHMARK_ENVELOPE_FILENAME
        ] = _artifact_entry(
            fallback_benchmark_envelope_bytes,
            rows=len(fallback_benchmark_envelope_rows),
        )

    plan_json: dict[str, object] = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "status": "FROZEN",
        "selection": {
            "execution_panel": selection,
            "execution_manifest_filename": EXECUTION_FILENAME,
            "execution_rows": len(execution.rows),
            "selection_is_pre_output": True,
            "fallback_permitted_only_above_hours": float(
                RUNTIME_THRESHOLD_HOURS
            ),
            "shards": SHARD_COUNT,
            "concurrent_gpu_cap": CONCURRENT_GPU_CAP,
            "budget_decision": (
                None
                if budget_decision is None
                else {
                    "schema_version": budget_decision["schema_version"],
                    "sha256": budget_decision_hash,
                    "projected_full_two_gpu_wall_hours": budget_decision[
                        "projected_full_two_gpu_wall_hours"
                    ],
                    "projected_fallback_two_gpu_wall_hours": budget_decision[
                        "projected_fallback_two_gpu_wall_hours"
                    ],
                    "smoke_completion_sha256": budget_decision[
                        "smoke_completion_sha256"
                    ],
                }
            ),
        },
        "source_and_panels": {
            "base_manifest": {
                "sha256": full.sha256,
                "rows": len(full.rows),
                "scenes": len({row["scene_label"] for row in full.rows}),
                "frame_indices": [40],
            },
            "full_expected_manifest": {
                **artifact_metadata[EXPECTED_FULL_FILENAME],
                "analysis_role": (
                    "full_833_sensitivity_panel_including_values_outside_"
                    "the_predeclared_operational_benchmark_envelope"
                ),
            },
            "benchmark_envelope_primary_analysis_manifest": {
                **artifact_metadata[BENCHMARK_ENVELOPE_FILENAME],
                "selection_rule": (
                    "0.02 <= baseline_m <= 0.75 (inclusive)"
                ),
                "selection_timing": "pre_output",
                "role": (
                    "predeclared_transform_valid_benchmark_envelope_primary"
                ),
                "scope_boundary": (
                    "This is a transform-valid benchmark-envelope subset. No "
                    "claim is made that it matches StereoSpace's official "
                    "training distribution."
                ),
                "subset_of": EXPECTED_FULL_FILENAME,
            },
            "fallback_manifest": (
                None
                if fallback is None
                else {
                    **artifact_metadata[FALLBACK_FILENAME],
                    "source_sha256": fallback.sha256,
                    "status": "previously_frozen_and_validated",
                    "selection_requires_full_projection_above_28h": True,
                }
            ),
            "fallback_benchmark_envelope_primary_analysis_manifest": (
                None
                if fallback_benchmark_envelope_rows is None
                else {
                    **artifact_metadata[
                        FALLBACK_BENCHMARK_ENVELOPE_FILENAME
                    ],
                    "selection_rule": (
                        "frozen fallback intersected with "
                        "0.02 <= baseline_m <= 0.75 (inclusive)"
                    ),
                    "selection_timing": "pre_output",
                    "role": (
                        "fallback_predeclared_transform_valid_"
                        "benchmark_envelope_primary"
                    ),
                    "scope_boundary": (
                        "This is a transform-valid benchmark-envelope subset. "
                        "No claim is made that it matches StereoSpace's "
                        "official training distribution."
                    ),
                    "strict_subset_of": FALLBACK_FILENAME,
                }
            ),
        },
        "intrinsics_assumption": {
            "status": "IMPLEMENTATION_FROZEN",
            "source_k": (
                "fx=fy=fx_px,cx=width/2,cy=height/2,zero_skew"
            ),
            "target_k_correct": (
                "fx=fy=fx_px,cx=width/2,cy=height/2,zero_skew"
            ),
            "intervention_scope": (
                "wrong_fx and product_matched scale target fx only; source K "
                "and target fy/cx/cy remain correct"
            ),
        },
        "conditions": {
            "order": list(CONDITIONS),
            "row_order": "input_sample_order_then_fixed_condition_order",
            "rows_per_sample": len(CONDITIONS),
            "shuffle_seed": SHUFFLE_SEED,
            "shuffle_scope": "expected_manifest",
            "shuffle_numeric_derangement": True,
            "shuffle_minimum_absolute_baseline_delta_m": _decimal_text(
                SHUFFLE_MIN_ABS_DELTA_M
            ),
            "shuffle_minimum_abs_log2_ratio": (
                SHUFFLE_MIN_ABS_LOG2_RATIO
            ),
            "shuffle_stratification": (
                "For full execution, donors are rotated independently inside "
                "the predeclared 409-row primary panel and its 424-row "
                "sensitivity complement. For fallback execution, donors are "
                "rotated independently inside the frozen fallback's "
                "benchmark-envelope intersection and its complement."
            ),
            "shuffle_strata": shuffle_strata_summary,
            "semantics": _perturbation_config()["perturbations"],
            "product_matched_role": (
                "secondary_disparity_product_diagnostic"
            ),
            "product_matched_in_main_adherence_gate": False,
            "product_matched_geometry_boundary": (
                "Preserving B*fx is not a complete Plucker-geometry invariant."
            ),
        },
        "decision_parameters": {
            "status": "IMPLEMENTATION_FROZEN_NOT_AUTHOR_APPROVED",
            "direction_agreement_threshold": DIRECTION_AGREEMENT_THRESHOLD,
            "equivalence_margin_db": EQUIVALENCE_MARGIN_DB,
            "warning": (
                "These values are implementation-frozen for reproducibility "
                "but are not represented as author-approved."
            ),
        },
        "artifacts": artifact_metadata,
        "condition_rows": condition_rows,
    }
    plan_json_bytes = _json_bytes(plan_json)
    artifacts[PLAN_JSON_FILENAME] = plan_json_bytes
    artifact_metadata[PLAN_JSON_FILENAME] = _artifact_entry(
        plan_json_bytes, rows=len(condition_rows)
    )

    lock = {
        "schema_version": BUNDLE_LOCK_SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "status": "FROZEN",
        "execution_panel": selection,
        "hash_algorithm": "sha256",
        "artifacts": {
            filename: {
                "sha256": _bytes_sha256(value),
                "bytes": len(value),
            }
            for filename, value in sorted(artifacts.items())
        },
        "trust_anchor": (
            "Freeze the SHA-256 of this bundle_lock.json externally; the "
            "verify CLI requires it."
        ),
    }
    lock_bytes = _json_bytes(lock)
    lock_hash = _bytes_sha256(lock_bytes)

    output_dir.mkdir(parents=True, exist_ok=False)
    for filename, value in sorted(artifacts.items()):
        with (output_dir / filename).open("xb") as stream:
            stream.write(value)
    with (output_dir / LOCK_FILENAME).open("xb") as stream:
        stream.write(lock_bytes)

    verification = validate_g1_adherence_bundle(
        output_dir,
        expected_bundle_lock_sha256=lock_hash,
    )
    return {
        "experiment_id": EXPERIMENT_ID,
        "status": "FROZEN",
        "selection": selection,
        "output_dir": str(output_dir.resolve()),
        "bundle_lock_sha256": lock_hash,
        "execution_rows": len(execution.rows),
        "primary_analysis_rows": (
            len(benchmark_envelope_rows)
            if fallback_benchmark_envelope_rows is None
            else len(fallback_benchmark_envelope_rows)
        ),
        "condition_rows": len(condition_rows),
        "verification": verification,
    }


def validate_g1_adherence_bundle(
    bundle_dir: Path | str,
    *,
    expected_bundle_lock_sha256: str,
) -> dict[str, object]:
    """Fail closed unless the directory exactly matches a pinned bundle lock."""

    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir() or bundle_dir.is_symlink():
        raise ValueError(f"Bundle must be a regular directory: {bundle_dir}")
    expected_lock_hash = _require_sha256(
        expected_bundle_lock_sha256, "Expected bundle lock SHA-256"
    )
    lock_path = bundle_dir / LOCK_FILENAME
    if not lock_path.is_file() or lock_path.is_symlink():
        raise ValueError("Bundle lock is missing or is not a regular file")
    observed_lock_hash = file_sha256(lock_path)
    if observed_lock_hash != expected_lock_hash:
        raise ValueError(
            f"Bundle lock SHA-256 mismatch: expected {expected_lock_hash}, "
            f"observed {observed_lock_hash}"
        )
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Bundle lock is not valid JSON") from error
    if not isinstance(lock, dict):
        raise ValueError("Bundle lock root must be a JSON object")
    _require_exact_keys(
        lock,
        {
            "schema_version",
            "experiment_id",
            "status",
            "execution_panel",
            "hash_algorithm",
            "artifacts",
            "trust_anchor",
        },
        "bundle lock",
    )
    if lock["schema_version"] != BUNDLE_LOCK_SCHEMA_VERSION:
        raise ValueError("Bundle lock schema_version mismatch")
    if lock["experiment_id"] != EXPERIMENT_ID or lock["status"] != "FROZEN":
        raise ValueError("Bundle lock identity/status mismatch")
    if lock["execution_panel"] not in {"full", "fallback"}:
        raise ValueError("Bundle lock execution_panel is invalid")
    if lock["hash_algorithm"] != "sha256":
        raise ValueError("Bundle lock hash_algorithm must be sha256")
    artifact_locks = lock["artifacts"]
    if not isinstance(artifact_locks, dict):
        raise ValueError("Bundle lock artifacts must be an object")

    expected_artifacts = {
        EXPECTED_FULL_FILENAME,
        BENCHMARK_ENVELOPE_FILENAME,
        EXECUTION_FILENAME,
        PLAN_CSV_FILENAME,
        PLAN_JSON_FILENAME,
        CONFIG_FILENAME,
    }
    if lock["execution_panel"] == "fallback":
        expected_artifacts.add(FALLBACK_FILENAME)
        expected_artifacts.add(FALLBACK_BENCHMARK_ENVELOPE_FILENAME)
    if set(artifact_locks) != expected_artifacts:
        raise ValueError(
            "Bundle lock artifact set does not exactly match the selected panel"
        )
    observed_names = {path.name for path in bundle_dir.iterdir()}
    expected_names = expected_artifacts | {LOCK_FILENAME}
    if observed_names != expected_names:
        raise ValueError(
            "Bundle directory contains missing or unexpected artifacts; "
            f"missing={sorted(expected_names - observed_names)}, "
            f"unexpected={sorted(observed_names - expected_names)}"
        )

    verified: dict[str, dict[str, object]] = {}
    for filename in sorted(expected_artifacts):
        entry = artifact_locks[filename]
        if not isinstance(entry, dict):
            raise ValueError(f"Artifact lock for {filename} must be an object")
        _require_exact_keys(entry, {"sha256", "bytes"}, f"artifact {filename}")
        expected_hash = _require_sha256(
            entry["sha256"], f"Artifact {filename} SHA-256"
        )
        expected_bytes = entry["bytes"]
        if (
            isinstance(expected_bytes, bool)
            or not isinstance(expected_bytes, int)
            or expected_bytes < 0
        ):
            raise ValueError(f"Artifact {filename} bytes must be nonnegative int")
        path = bundle_dir / filename
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Artifact is not a regular file: {filename}")
        observed_bytes = path.stat().st_size
        observed_hash = file_sha256(path)
        if observed_bytes != expected_bytes or observed_hash != expected_hash:
            raise ValueError(
                f"Artifact hash/size mismatch for {filename}: "
                f"expected=({expected_hash},{expected_bytes}), "
                f"observed=({observed_hash},{observed_bytes})"
            )
        verified[filename] = {
            "sha256": observed_hash,
            "bytes": observed_bytes,
        }
    return {
        "status": "PASS",
        "bundle_lock_sha256": observed_lock_hash,
        "execution_panel": lock["execution_panel"],
        "artifacts": verified,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="Create a new exclusive G1 manifest/plan bundle"
    )
    prepare.add_argument("--base-manifest", type=Path, required=True)
    prepare.add_argument("--expected-base-sha256", required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--fallback-manifest", type=Path)
    prepare.add_argument("--expected-fallback-sha256")
    prepare.add_argument("--budget-decision-json", type=Path)
    prepare.add_argument("--expected-budget-decision-sha256")

    verify = commands.add_parser(
        "verify", help="Verify an existing bundle against its frozen lock hash"
    )
    verify.add_argument("--bundle-dir", type=Path, required=True)
    verify.add_argument("--expected-bundle-lock-sha256", required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "prepare":
        result = prepare_g1_adherence_bundle(
            args.base_manifest,
            args.output_dir,
            expected_base_sha256=args.expected_base_sha256,
            fallback_manifest_path=args.fallback_manifest,
            expected_fallback_sha256=args.expected_fallback_sha256,
            budget_decision_path=args.budget_decision_json,
            expected_budget_decision_sha256=(
                args.expected_budget_decision_sha256
            ),
        )
    else:
        result = validate_g1_adherence_bundle(
            args.bundle_dir,
            expected_bundle_lock_sha256=args.expected_bundle_lock_sha256,
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
