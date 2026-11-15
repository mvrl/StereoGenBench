"""Fail-closed validator for the frozen two-method PAIR decision rule.

The existing ``analyze_paired_baseline.py`` report does not contain the
per-scene values required for a direct paired slope contrast.  This validator
therefore requires both that analyzer JSON and the exact raw metric CSV used to
produce it.  It independently rebuilds the frame -> pair -> scene/bin
aggregation, verifies the analyzer endpoint/DiD statistics, computes the
paired scene-level slope difference, and applies the complete rebuttal rule.

Structural or provenance mismatches raise ``ValueError`` and produce no output.
A scientifically valid negative result is not an error.  Incomplete coverage
or failure-ledger evidence is reported with false decision flags and a
``PARTIAL`` claim status.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from analysis_core import bootstrap_mean_ci, file_sha256, linear_slope, mean
from analyze_paired_baseline import BIN_ORDER


SCHEMA_VERSION = "stereogenbench-pair-decision-v2"
DECISION_CONFIG_SCHEMA_VERSION = "stereogenbench-pair-decision-config-v1"
DECISION_RULE_VERSION = "EXP-PAIR-01-v1"
CONFIDENCE_LEVEL = 0.95
DIRECT_SLOPE_BOOTSTRAP_SEED_OFFSET = 20000
SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
DECISION_CONFIG_FIELDS = {
    "schema_version",
    "decision_rule_version",
    "metric",
    "higher_is_better",
    "method_a",
    "method_b",
    "bin_a",
    "bin_b",
    "minimum_coverage",
    "minimum_endpoint_scene_coverage",
    "minimum_slope_scene_coverage",
    "minimum_common_scenes",
    "slope_alternative",
    "bootstrap_iterations",
    "seed",
    "allow_incomplete",
    "confidence_level",
    "direct_slope_bootstrap_seed_offset",
    "require_failure_ledgers",
    "require_identical_missing_sets",
    "require_no_extra_sample_ids",
}
RAW_REQUIRED_COLUMNS = {
    "method",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
}
MANIFEST_REQUIRED_COLUMNS = {
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
}
FAILURE_REQUIRED_COLUMNS = {"sample_id", "stage", "error_type", "error"}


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


def _require_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _require_int(value: object, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return value


def _require_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _require_ci(value: object, label: str) -> tuple[float, float]:
    items = _require_list(value, label)
    if len(items) != 2:
        raise ValueError(f"{label} must contain exactly two values")
    low = _require_number(items[0], f"{label}[0]")
    high = _require_number(items[1], f"{label}[1]")
    if low > high:
        raise ValueError(f"{label} must be ordered low-to-high")
    return low, high


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read valid JSON from {path}") from error
    return _require_mapping(value, "analyzer JSON root")


def _numbers_match(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-15)


def _load_and_validate_decision_config(
    path: Path,
    *,
    metric: str,
    higher_is_better: bool,
    method_a: str,
    method_b: str,
    bin_a: str,
    bin_b: str,
    minimum_coverage: float,
    minimum_endpoint_scene_coverage: float,
    minimum_slope_scene_coverage: float,
    minimum_common_scenes: int,
    slope_alternative: str,
    bootstrap_iterations: int,
    seed: int,
    allow_incomplete: bool,
) -> dict[str, Any]:
    config = _load_json_object(path)
    fields = set(config)
    missing = DECISION_CONFIG_FIELDS - fields
    extra = fields - DECISION_CONFIG_FIELDS
    if missing or extra:
        raise ValueError(
            "Decision config fields do not match the frozen schema; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )

    expected_strings = {
        "schema_version": DECISION_CONFIG_SCHEMA_VERSION,
        "decision_rule_version": DECISION_RULE_VERSION,
        "metric": metric,
        "method_a": method_a,
        "method_b": method_b,
        "bin_a": bin_a,
        "bin_b": bin_b,
        "slope_alternative": slope_alternative,
    }
    for field, expected_value in expected_strings.items():
        observed = _require_string(config.get(field), f"decision_config.{field}")
        if observed != expected_value:
            raise ValueError(
                f"Decision config {field} mismatch: "
                f"{observed!r} != {expected_value!r}"
            )

    expected_booleans = {
        "higher_is_better": higher_is_better,
        "allow_incomplete": allow_incomplete,
        "require_failure_ledgers": True,
        "require_identical_missing_sets": True,
        "require_no_extra_sample_ids": True,
    }
    for field, expected_value in expected_booleans.items():
        observed = _require_bool(config.get(field), f"decision_config.{field}")
        if observed is not expected_value:
            raise ValueError(
                f"Decision config {field} mismatch: "
                f"{observed!r} != {expected_value!r}"
            )

    expected_integers = {
        "minimum_common_scenes": minimum_common_scenes,
        "bootstrap_iterations": bootstrap_iterations,
        "seed": seed,
        "direct_slope_bootstrap_seed_offset": (
            DIRECT_SLOPE_BOOTSTRAP_SEED_OFFSET
        ),
    }
    for field, expected_value in expected_integers.items():
        minimum = 1 if field in {"minimum_common_scenes", "bootstrap_iterations"} else None
        observed = _require_int(
            config.get(field),
            f"decision_config.{field}",
            minimum=minimum,
        )
        if observed != expected_value:
            raise ValueError(
                f"Decision config {field} mismatch: "
                f"{observed!r} != {expected_value!r}"
            )

    expected_numbers = {
        "minimum_coverage": minimum_coverage,
        "minimum_endpoint_scene_coverage": (
            minimum_endpoint_scene_coverage
        ),
        "minimum_slope_scene_coverage": minimum_slope_scene_coverage,
        "confidence_level": CONFIDENCE_LEVEL,
    }
    for field, expected_value in expected_numbers.items():
        observed = _require_number(config.get(field), f"decision_config.{field}")
        if not _numbers_match(observed, expected_value):
            raise ValueError(
                f"Decision config {field} mismatch: "
                f"{observed!r} != {expected_value!r}"
            )
    return config


def _load_manifest(path: Path) -> dict[str, dict[str, str]]:
    expected: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = MANIFEST_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Expected manifest is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            sample_id = row["sample_id"].strip()
            if not sample_id or sample_id in expected:
                raise ValueError(
                    f"Duplicate/empty sample_id in manifest at row {row_number}"
                )
            _validated_metadata(row, row_number=row_number, source="manifest")
            expected[sample_id] = row
    if not expected:
        raise ValueError("Expected manifest contains no rows")
    return expected


def _validated_metadata(
    row: dict[str, str],
    *,
    row_number: int,
    source: str,
) -> dict[str, object]:
    pair_id = row["pair_id"].strip()
    scene = row["scene_label"].strip()
    bin_name = row["baseline_bin_cm"].strip()
    if not pair_id or not scene:
        raise ValueError(f"Empty pair_id/scene_label in {source} row {row_number}")
    if bin_name not in BIN_ORDER:
        raise ValueError(
            f"Unknown baseline bin in {source} row {row_number}: {bin_name!r}"
        )
    try:
        frame_index = int(row["frame_index"])
        baseline = float(row["baseline_cm"])
    except ValueError as error:
        raise ValueError(f"Invalid metadata number in {source} row {row_number}") from error
    if not math.isfinite(baseline):
        raise ValueError(f"Non-finite baseline in {source} row {row_number}")
    return {
        "pair_id": pair_id,
        "scene": scene,
        "frame_index": frame_index,
        "baseline": baseline,
        "bin": bin_name,
    }


def _load_metric_rows(
    path: Path,
    *,
    metric: str,
    expected: dict[str, dict[str, str]],
) -> dict[str, dict[str, dict[str, object]]]:
    by_method: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    shared_metadata: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = (RAW_REQUIRED_COLUMNS | {metric}) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Metric CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            sample_id = row["sample_id"].strip()
            if not method or not sample_id:
                raise ValueError(
                    f"Empty method/sample_id in metric CSV row {row_number}"
                )
            if sample_id not in expected:
                raise ValueError(
                    f"Unexpected sample_id in metric CSV row {row_number}: {sample_id}"
                )
            if sample_id in by_method[method]:
                raise ValueError(
                    f"Duplicate method/sample_id in metric CSV: {method}/{sample_id}"
                )
            metadata = _validated_metadata(
                row, row_number=row_number, source="metric CSV"
            )
            expected_metadata = _validated_metadata(
                expected[sample_id],
                row_number=row_number,
                source="expected manifest",
            )
            if metadata != expected_metadata:
                raise ValueError(
                    f"Manifest metadata mismatch for metric sample {sample_id}"
                )
            prior = shared_metadata.get(sample_id)
            if prior is not None and prior != metadata:
                raise ValueError(f"Cross-method metadata mismatch for {sample_id}")
            try:
                value = float(row[metric])
            except ValueError as error:
                raise ValueError(
                    f"Invalid {metric} in metric CSV row {row_number}"
                ) from error
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {metric} in metric CSV row {row_number}")
            shared_metadata[sample_id] = metadata
            by_method[method][sample_id] = {"value": value, **metadata}
    if not by_method:
        raise ValueError("Metric CSV contains no rows")
    return dict(by_method)


def _load_failure_ledger(
    path: Path,
    *,
    expected_ids: set[str],
    success_ids: set[str],
) -> dict[str, object]:
    failure_ids: list[str] = []
    reasons: Counter[str] = Counter()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = FAILURE_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Failure CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            sample_id = row["sample_id"].strip()
            stage = row["stage"].strip()
            error_type = row["error_type"].strip()
            if not sample_id:
                raise ValueError(f"Empty sample_id in failure CSV row {row_number}")
            if sample_id not in expected_ids:
                raise ValueError(
                    f"Unexpected failure sample_id at row {row_number}: {sample_id}"
                )
            if sample_id in success_ids:
                raise ValueError(
                    f"Sample appears in both metric and failure CSV: {sample_id}"
                )
            failure_ids.append(sample_id)
            reasons[f"{stage or '<empty>'}:{error_type or '<empty>'}"] += 1
    if len(failure_ids) != len(set(failure_ids)):
        raise ValueError("Failure CSV contains duplicate sample_id values")
    return {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "count": len(failure_ids),
        "sample_ids": sorted(failure_ids),
        "reason_counts": dict(sorted(reasons.items())),
    }


def _pair_level_values(
    by_method: dict[str, dict[str, dict[str, object]]],
    methods: tuple[str, str],
    common_ids: set[str],
) -> dict[str, dict[str, dict[str, object]]]:
    result: dict[str, dict[str, dict[str, object]]] = {}
    for method in methods:
        grouped: dict[str, dict[str, object]] = {}
        for sample_id in sorted(common_ids):
            row = by_method[method][sample_id]
            pair_id = str(row["pair_id"])
            entry = grouped.setdefault(
                pair_id,
                {
                    "scene": row["scene"],
                    "bin": row["bin"],
                    "baseline": row["baseline"],
                    "values": [],
                },
            )
            for field in ("scene", "bin", "baseline"):
                if entry[field] != row[field]:
                    raise ValueError(
                        f"Inconsistent pair metadata for {method}/{pair_id}"
                    )
            values = entry["values"]
            if not isinstance(values, list):
                raise ValueError("Internal pair aggregation error")
            values.append(float(row["value"]))
        result[method] = {
            pair_id: {
                "scene": entry["scene"],
                "bin": entry["bin"],
                "baseline": entry["baseline"],
                "value": mean(entry["values"]),
            }
            for pair_id, entry in grouped.items()
        }

    pair_ids_a = set(result[methods[0]])
    pair_ids_b = set(result[methods[1]])
    if pair_ids_a != pair_ids_b:
        raise ValueError("Pair-level method sets differ after common-sample balancing")
    for pair_id in pair_ids_a:
        for field in ("scene", "bin", "baseline"):
            if result[methods[0]][pair_id][field] != result[methods[1]][pair_id][
                field
            ]:
                raise ValueError(f"Cross-method pair metadata mismatch for {pair_id}")
    return result


def _scene_bin_values(
    pair_values: dict[str, dict[str, dict[str, object]]],
    methods: tuple[str, str],
) -> dict[str, dict[tuple[str, str], float]]:
    result: dict[str, dict[tuple[str, str], float]] = {}
    for method in methods:
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in pair_values[method].values():
            grouped[(str(row["scene"]), str(row["bin"]))].append(
                float(row["value"])
            )
        result[method] = {key: mean(values) for key, values in grouped.items()}
    return result


def _scene_slopes(
    pair_values: dict[str, dict[str, dict[str, object]]],
    methods: tuple[str, str],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for method in methods:
        points_by_scene: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for row in pair_values[method].values():
            points_by_scene[str(row["scene"])].append(
                (float(row["baseline"]), float(row["value"]))
            )
        result[method] = {
            scene: linear_slope(
                [point[0] for point in points],
                [point[1] for point in points],
            )
            for scene, points in points_by_scene.items()
            if len({point[0] for point in points}) >= 2
        }
    if set(result[methods[0]]) != set(result[methods[1]]):
        raise ValueError("Methods have different scene sets for slope contrast")
    return result


def _expected_scene_sets(
    expected: dict[str, dict[str, str]],
    *,
    bin_a: str,
    bin_b: str,
) -> tuple[set[str], set[str]]:
    bins_by_scene: dict[str, set[str]] = defaultdict(set)
    baselines_by_scene: dict[str, set[float]] = defaultdict(set)
    for row_number, row in enumerate(expected.values(), start=2):
        metadata = _validated_metadata(
            row,
            row_number=row_number,
            source="expected manifest",
        )
        scene = str(metadata["scene"])
        bins_by_scene[scene].add(str(metadata["bin"]))
        baselines_by_scene[scene].add(float(metadata["baseline"]))
    endpoint_scenes = {
        scene
        for scene, bins in bins_by_scene.items()
        if bin_a in bins and bin_b in bins
    }
    slope_scenes = {
        scene
        for scene, baselines in baselines_by_scene.items()
        if len(baselines) >= 2
    }
    return endpoint_scenes, slope_scenes


def _find_analyzer_contrast(
    report: dict[str, Any],
    *,
    method_a: str,
    method_b: str,
    bin_a: str,
    bin_b: str,
) -> tuple[int, dict[str, Any]]:
    matches: list[tuple[int, dict[str, Any]]] = []
    comparisons = _require_list(
        report.get("balanced_cross_bin_comparisons"),
        "balanced_cross_bin_comparisons",
    )
    for comparison in comparisons:
        item = _require_mapping(comparison, "cross-bin comparison")
        if item.get("bin_a") != bin_a or item.get("bin_b") != bin_b:
            continue
        for contrast in _require_list(
            item.get("pairwise_method_contrasts"),
            "pairwise_method_contrasts",
        ):
            row = _require_mapping(contrast, "pairwise method contrast")
            if {row.get("method_a"), row.get("method_b")} == {method_a, method_b}:
                matches.append(
                    (
                        _require_int(
                            item.get("common_scene_count"),
                            "common_scene_count",
                            minimum=1,
                        ),
                        row,
                    )
                )
    if len(matches) != 1:
        raise ValueError(
            "Analyzer JSON must contain exactly one requested bin/method contrast"
        )
    return matches[0]


def _oriented_analyzer_statistics(
    row: dict[str, Any],
    *,
    method_a: str,
    method_b: str,
) -> dict[str, object]:
    analyzer_a = _require_string(row.get("method_a"), "contrast.method_a")
    analyzer_b = _require_string(row.get("method_b"), "contrast.method_b")
    delta_a = _require_number(
        row.get("bin_a_mean_difference"), "bin_a_mean_difference"
    )
    delta_b = _require_number(
        row.get("bin_b_mean_difference"), "bin_b_mean_difference"
    )
    ci_a = _require_ci(row.get("bin_a_ci95"), "bin_a_ci95")
    ci_b = _require_ci(row.get("bin_b_ci95"), "bin_b_ci95")
    did = _require_number(
        row.get("difference_in_differences"), "difference_in_differences"
    )
    did_ci = _require_ci(
        row.get("difference_in_differences_ci95"),
        "difference_in_differences_ci95",
    )
    _require_bool(row.get("point_estimate_sign_flip"), "point_estimate_sign_flip")
    _require_bool(
        row.get("uncertainty_supported_sign_flip"),
        "uncertainty_supported_sign_flip",
    )
    if (analyzer_a, analyzer_b) == (method_a, method_b):
        return {
            "delta_a": delta_a,
            "delta_a_ci": ci_a,
            "delta_b": delta_b,
            "delta_b_ci": ci_b,
            "did": did,
            "did_ci": did_ci,
        }
    if (analyzer_a, analyzer_b) != (method_b, method_a):
        raise ValueError("Analyzer contrast method orientation is invalid")
    return {
        "delta_a": -delta_a,
        "delta_a_ci": (-ci_a[1], -ci_a[0]),
        "delta_b": -delta_b,
        "delta_b_ci": (-ci_b[1], -ci_b[0]),
        "did": -did,
        "did_ci": (-did_ci[1], -did_ci[0]),
    }


def _assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            f"Analyzer/raw recomputation mismatch for {label}: "
            f"{actual!r} != {expected!r}"
        )


def _assert_ci_close(
    actual: tuple[float, float],
    expected: tuple[float, float],
    label: str,
) -> None:
    _assert_close(actual[0], expected[0], f"{label}[0]")
    _assert_close(actual[1], expected[1], f"{label}[1]")


def _sign(value: float) -> str:
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def _ci_supports_effect(effect: float, ci: tuple[float, float]) -> bool:
    return (effect > 0 and ci[0] > 0) or (effect < 0 and ci[1] < 0)


def _ci_excludes_zero(ci: tuple[float, float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


def _slope_rule_passes(
    ci: tuple[float, float],
    *,
    alternative: str,
) -> bool:
    if alternative == "two-sided":
        return _ci_excludes_zero(ci)
    if alternative == "method-a-greater":
        return ci[0] > 0
    if alternative == "method-a-less":
        return ci[1] < 0
    raise ValueError(f"Unknown slope alternative: {alternative}")


def validate_pair_decision(
    analyzer_json: Path,
    input_csv: Path,
    expected_manifest: Path,
    *,
    metric: str,
    method_a: str,
    method_b: str,
    bin_a: str,
    bin_b: str,
    failure_csv_a: Path | None = None,
    failure_csv_b: Path | None = None,
    minimum_coverage: float = 0.95,
    minimum_endpoint_scene_coverage: float = 0.95,
    minimum_slope_scene_coverage: float = 0.95,
    minimum_common_scenes: int = 2,
    slope_alternative: str = "two-sided",
    decision_config: Path | None = None,
    expected_decision_config_sha256: str | None = None,
    allow_unfrozen_decision_config: bool = False,
) -> dict[str, object]:
    """Validate the complete PAIR rule and return deterministic JSON data."""

    analyzer_json = analyzer_json.resolve()
    input_csv = input_csv.resolve()
    expected_manifest = expected_manifest.resolve()
    if decision_config is not None:
        decision_config = decision_config.resolve()
    if not isinstance(allow_unfrozen_decision_config, bool):
        raise ValueError("allow_unfrozen_decision_config must be boolean")
    if decision_config is None and expected_decision_config_sha256 is not None:
        raise ValueError(
            "expected_decision_config_sha256 requires decision_config"
        )
    config_hash_frozen = (
        decision_config is not None
        and expected_decision_config_sha256 is not None
    )
    if not config_hash_frozen and not allow_unfrozen_decision_config:
        raise ValueError(
            "decision_config and expected_decision_config_sha256 are required "
            "for a frozen PAIR validation; set "
            "allow_unfrozen_decision_config=True only for a fail-closed "
            "diagnostic report"
        )
    if expected_decision_config_sha256 is not None:
        if SHA256_RE.fullmatch(expected_decision_config_sha256) is None:
            raise ValueError(
                "Expected decision config SHA-256 must contain 64 hex digits"
            )
        expected_decision_config_sha256 = (
            expected_decision_config_sha256.lower()
        )
    if not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be in (0, 1]")
    if not 0.0 < minimum_endpoint_scene_coverage <= 1.0:
        raise ValueError("minimum_endpoint_scene_coverage must be in (0, 1]")
    if not 0.0 < minimum_slope_scene_coverage <= 1.0:
        raise ValueError("minimum_slope_scene_coverage must be in (0, 1]")
    if minimum_common_scenes < 2:
        raise ValueError("minimum_common_scenes must be >= 2")
    if not metric or not method_a or not method_b or method_a == method_b:
        raise ValueError("metric and two distinct method names are required")
    if bin_a not in BIN_ORDER or bin_b not in BIN_ORDER:
        raise ValueError("Requested bins must use the analyzer BIN_ORDER labels")
    if BIN_ORDER.index(bin_a) >= BIN_ORDER.index(bin_b):
        raise ValueError("bin_a must precede bin_b in BIN_ORDER")

    report = _load_json_object(analyzer_json)
    if _require_string(report.get("metric"), "metric") != metric:
        raise ValueError("Analyzer metric does not match requested metric")
    higher_is_better = _require_bool(
        report.get("higher_is_better"), "higher_is_better"
    )
    allow_incomplete = _require_bool(
        report.get("allow_incomplete"), "allow_incomplete"
    )
    bootstrap_iterations = _require_int(
        report.get("bootstrap_iterations"), "bootstrap_iterations", minimum=1
    )
    seed = _require_int(report.get("seed"), "seed")
    analyzer_methods = _require_list(report.get("methods"), "methods")
    if any(not isinstance(method, str) or not method for method in analyzer_methods):
        raise ValueError("Analyzer methods must be non-empty strings")
    if len(analyzer_methods) != 2 or set(analyzer_methods) != {method_a, method_b}:
        raise ValueError("Analyzer report must contain exactly the requested two methods")

    decision_config_provenance: dict[str, object] | None = None
    critical_parameters_cross_checked = False
    if decision_config is not None:
        observed_config_sha256 = file_sha256(decision_config)
        if (
            expected_decision_config_sha256 is not None
            and observed_config_sha256 != expected_decision_config_sha256
        ):
            raise ValueError(
                "Decision config SHA-256 mismatch: expected "
                f"{expected_decision_config_sha256}, observed "
                f"{observed_config_sha256}"
            )
        _load_and_validate_decision_config(
            decision_config,
            metric=metric,
            higher_is_better=higher_is_better,
            method_a=method_a,
            method_b=method_b,
            bin_a=bin_a,
            bin_b=bin_b,
            minimum_coverage=minimum_coverage,
            minimum_endpoint_scene_coverage=(
                minimum_endpoint_scene_coverage
            ),
            minimum_slope_scene_coverage=minimum_slope_scene_coverage,
            minimum_common_scenes=minimum_common_scenes,
            slope_alternative=slope_alternative,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
            allow_incomplete=allow_incomplete,
        )
        critical_parameters_cross_checked = True
        decision_config_provenance = {
            "path": str(decision_config),
            "sha256": observed_config_sha256,
            "expected_sha256": expected_decision_config_sha256,
            "frozen_sha256_verified": config_hash_frozen,
            "critical_parameters_cross_checked": True,
        }

    input_sha = file_sha256(input_csv)
    manifest_sha = file_sha256(expected_manifest)
    if _require_string(
        report.get("input_csv_sha256"), "input_csv_sha256"
    ) != input_sha:
        raise ValueError("Analyzer JSON input hash does not match raw metric CSV")
    if _require_string(
        report.get("expected_manifest_sha256"), "expected_manifest_sha256"
    ) != manifest_sha:
        raise ValueError(
            "Analyzer JSON manifest hash does not match expected manifest"
        )

    expected = _load_manifest(expected_manifest)
    expected_ids = set(expected)
    expected_endpoint_scenes, expected_slope_scenes = _expected_scene_sets(
        expected,
        bin_a=bin_a,
        bin_b=bin_b,
    )
    if len(expected_endpoint_scenes) < minimum_common_scenes:
        raise ValueError(
            "Expected manifest has fewer endpoint-eligible scenes than "
            "minimum_common_scenes"
        )
    if len(expected_slope_scenes) < minimum_common_scenes:
        raise ValueError(
            "Expected manifest has fewer slope-eligible scenes than "
            "minimum_common_scenes"
        )
    by_method = _load_metric_rows(input_csv, metric=metric, expected=expected)
    if set(by_method) != {method_a, method_b}:
        raise ValueError("Metric CSV must contain exactly the requested two methods")

    success_sets = {method: set(by_method[method]) for method in (method_a, method_b)}
    missing_sets = {
        method: expected_ids - success_sets[method]
        for method in (method_a, method_b)
    }
    extra_sets = {
        method: success_sets[method] - expected_ids
        for method in (method_a, method_b)
    }
    common_ids = success_sets[method_a] & success_sets[method_b] & expected_ids
    expected_count = len(expected_ids)
    coverage = {
        method: len(success_sets[method]) / expected_count
        for method in (method_a, method_b)
    }

    analyzer_counts = _require_mapping(
        report.get("method_input_row_counts"), "method_input_row_counts"
    )
    if set(analyzer_counts) != {method_a, method_b}:
        raise ValueError("Analyzer method_input_row_counts keys do not match methods")
    for method in (method_a, method_b):
        analyzer_count = _require_int(
            analyzer_counts[method],
            f"method_input_row_counts.{method}",
            minimum=0,
        )
        if analyzer_count != len(success_sets[method]):
            raise ValueError(f"Analyzer/raw success count mismatch for {method}")
    analyzer_balanced_count = _require_int(
        report.get("balanced_sample_count"), "balanced_sample_count", minimum=1
    )
    if analyzer_balanced_count != len(common_ids):
        raise ValueError("Analyzer/raw balanced sample count mismatch")

    ledgers: dict[str, dict[str, object] | None] = {
        method_a: None,
        method_b: None,
    }
    for method, ledger_path in (
        (method_a, failure_csv_a),
        (method_b, failure_csv_b),
    ):
        if ledger_path is not None:
            resolved = ledger_path.resolve()
            ledgers[method] = _load_failure_ledger(
                resolved,
                expected_ids=expected_ids,
                success_ids=success_sets[method],
            )

    both_ledgers_provided = all(ledgers[method] is not None for method in ledgers)
    ledger_matches_missing = {
        method: (
            ledgers[method] is not None
            and set(ledgers[method]["sample_ids"]) == missing_sets[method]
        )
        for method in (method_a, method_b)
    }
    failure_ledger_pass = both_ledgers_provided and all(
        ledger_matches_missing.values()
    )
    coverage_pass = {
        method: coverage[method] >= minimum_coverage
        for method in (method_a, method_b)
    }
    missing_sets_identical = missing_sets[method_a] == missing_sets[method_b]
    no_extra_ids = not extra_sets[method_a] and not extra_sets[method_b]
    completeness_pass = (
        all(coverage_pass.values())
        and missing_sets_identical
        and no_extra_ids
        and failure_ledger_pass
    )

    pair_values = _pair_level_values(
        by_method, (method_a, method_b), common_ids
    )
    scene_bin = _scene_bin_values(pair_values, (method_a, method_b))
    common_scenes = sorted(
        {
            scene
            for scene, row_bin in scene_bin[method_a]
            if row_bin in {bin_a, bin_b}
            and (scene, bin_a) in scene_bin[method_a]
            and (scene, bin_b) in scene_bin[method_a]
            and (scene, bin_a) in scene_bin[method_b]
            and (scene, bin_b) in scene_bin[method_b]
        }
    )
    if len(common_scenes) < minimum_common_scenes:
        raise ValueError(
            "Requested endpoint contrast has fewer than minimum_common_scenes"
        )
    actual_endpoint_scenes = set(common_scenes)
    if not actual_endpoint_scenes <= expected_endpoint_scenes:
        raise ValueError("Actual endpoint scenes are not a subset of expected scenes")
    endpoint_scene_coverage = (
        len(actual_endpoint_scenes) / len(expected_endpoint_scenes)
    )
    endpoint_scene_coverage_pass = (
        endpoint_scene_coverage >= minimum_endpoint_scene_coverage
    )

    endpoint_values_a = [
        scene_bin[method_a][(scene, bin_a)]
        - scene_bin[method_b][(scene, bin_a)]
        for scene in common_scenes
    ]
    endpoint_values_b = [
        scene_bin[method_a][(scene, bin_b)]
        - scene_bin[method_b][(scene, bin_b)]
        for scene in common_scenes
    ]
    did_values = [
        value_b - value_a
        for value_a, value_b in zip(endpoint_values_a, endpoint_values_b)
    ]

    comparisons = list(itertools.combinations(BIN_ORDER, 2))
    comparison_index = comparisons.index((bin_a, bin_b))
    sorted_methods = sorted((method_a, method_b))
    method_pairs = list(itertools.combinations(sorted_methods, 2))
    method_pair_index = method_pairs.index(tuple(sorted_methods))
    delta_a, delta_a_low, delta_a_high = bootstrap_mean_ci(
        endpoint_values_a,
        iterations=bootstrap_iterations,
        seed=seed + 10000 + 100 * comparison_index + 3 * method_pair_index,
    )
    delta_b, delta_b_low, delta_b_high = bootstrap_mean_ci(
        endpoint_values_b,
        iterations=bootstrap_iterations,
        seed=seed + 10001 + 100 * comparison_index + 3 * method_pair_index,
    )
    did, did_low, did_high = bootstrap_mean_ci(
        did_values,
        iterations=bootstrap_iterations,
        seed=seed + 10002 + 100 * comparison_index + 3 * method_pair_index,
    )
    delta_a_ci = (delta_a_low, delta_a_high)
    delta_b_ci = (delta_b_low, delta_b_high)
    did_ci = (did_low, did_high)

    analyzer_scene_count, analyzer_row = _find_analyzer_contrast(
        report,
        method_a=method_a,
        method_b=method_b,
        bin_a=bin_a,
        bin_b=bin_b,
    )
    if analyzer_scene_count != len(common_scenes):
        raise ValueError("Analyzer/raw common scene count mismatch")
    analyzer_statistics = _oriented_analyzer_statistics(
        analyzer_row, method_a=method_a, method_b=method_b
    )
    _assert_close(
        delta_a, float(analyzer_statistics["delta_a"]), "endpoint bin A effect"
    )
    _assert_ci_close(
        delta_a_ci,
        tuple(analyzer_statistics["delta_a_ci"]),
        "endpoint bin A CI",
    )
    _assert_close(
        delta_b, float(analyzer_statistics["delta_b"]), "endpoint bin B effect"
    )
    _assert_ci_close(
        delta_b_ci,
        tuple(analyzer_statistics["delta_b_ci"]),
        "endpoint bin B CI",
    )
    _assert_close(did, float(analyzer_statistics["did"]), "DiD effect")
    _assert_ci_close(
        did_ci, tuple(analyzer_statistics["did_ci"]), "DiD CI"
    )

    slopes = _scene_slopes(pair_values, (method_a, method_b))
    slope_scenes = sorted(set(slopes[method_a]) & set(slopes[method_b]))
    if len(slope_scenes) < minimum_common_scenes:
        raise ValueError(
            "Direct slope contrast has fewer than minimum_common_scenes"
        )
    actual_slope_scenes = set(slope_scenes)
    if not actual_slope_scenes <= expected_slope_scenes:
        raise ValueError("Actual slope scenes are not a subset of expected scenes")
    slope_scene_coverage = len(actual_slope_scenes) / len(expected_slope_scenes)
    slope_scene_coverage_pass = (
        slope_scene_coverage >= minimum_slope_scene_coverage
    )
    slope_differences = [
        slopes[method_a][scene] - slopes[method_b][scene]
        for scene in slope_scenes
    ]
    slope_effect, slope_low, slope_high = bootstrap_mean_ci(
        slope_differences,
        iterations=bootstrap_iterations,
        seed=seed + DIRECT_SLOPE_BOOTSTRAP_SEED_OFFSET,
    )
    slope_ci = (slope_low, slope_high)
    all_data_evidence_gates_pass = (
        completeness_pass
        and endpoint_scene_coverage_pass
        and slope_scene_coverage_pass
    )
    all_positive_evidence_gates_pass = (
        config_hash_frozen
        and critical_parameters_cross_checked
        and all_data_evidence_gates_pass
    )
    observed_slope_difference_pass = (
        all_data_evidence_gates_pass
        and _slope_rule_passes(slope_ci, alternative=slope_alternative)
    )
    slope_difference_pass = (
        all_positive_evidence_gates_pass
        and _slope_rule_passes(slope_ci, alternative=slope_alternative)
    )

    endpoint_signs_opposite = delta_a * delta_b < 0
    endpoint_a_ci_supports_effect = _ci_supports_effect(delta_a, delta_a_ci)
    endpoint_b_ci_supports_effect = _ci_supports_effect(delta_b, delta_b_ci)
    endpoint_cis_on_opposite_sides = (
        endpoint_a_ci_supports_effect
        and endpoint_b_ci_supports_effect
        and (
            (delta_a_ci[0] > 0 and delta_b_ci[1] < 0)
            or (delta_a_ci[1] < 0 and delta_b_ci[0] > 0)
        )
    )
    did_ci_excludes_zero = _ci_supports_effect(did, did_ci)
    observed_ordering_change_pass = (
        endpoint_signs_opposite
        and endpoint_cis_on_opposite_sides
        and did_ci_excludes_zero
        and all_data_evidence_gates_pass
    )
    ordering_change_pass = (
        observed_ordering_change_pass
        and config_hash_frozen
        and critical_parameters_cross_checked
    )
    if not all_positive_evidence_gates_pass:
        claim_status = "PARTIAL"
    elif ordering_change_pass or slope_difference_pass:
        claim_status = "VERIFIED_POSITIVE"
    else:
        claim_status = "VALID_NEGATIVE"

    partial_reasons: list[str] = []
    if not config_hash_frozen:
        partial_reasons.append(
            "pre-frozen decision-config SHA-256 not supplied"
        )
    if not critical_parameters_cross_checked:
        partial_reasons.append(
            "decision config absent; critical parameters were not cross-checked"
        )
    if not completeness_pass:
        partial_reasons.append(
            "sample coverage, symmetric missingness, or failure-ledger "
            "evidence did not pass"
        )
    if not endpoint_scene_coverage_pass:
        partial_reasons.append("endpoint scene coverage did not pass")
    if not slope_scene_coverage_pass:
        partial_reasons.append("slope scene coverage did not pass")

    observed_decision_flags = {
        "endpoint_point_estimates_have_opposite_signs": endpoint_signs_opposite,
        "endpoint_a_ci_excludes_zero_in_effect_direction": (
            endpoint_a_ci_supports_effect
        ),
        "endpoint_b_ci_excludes_zero_in_effect_direction": (
            endpoint_b_ci_supports_effect
        ),
        "endpoint_cis_are_on_opposite_sides_of_zero": (
            endpoint_cis_on_opposite_sides
        ),
        "did_ci_excludes_zero_in_effect_direction": did_ci_excludes_zero,
        "completeness_pass": completeness_pass,
        "endpoint_scene_coverage_pass": endpoint_scene_coverage_pass,
        "slope_scene_coverage_pass": slope_scene_coverage_pass,
        "all_data_evidence_gates_pass": all_data_evidence_gates_pass,
        "frozen_decision_config_hash_verified": config_hash_frozen,
        "all_positive_evidence_gates_pass": (
            all_positive_evidence_gates_pass
        ),
        "ordering_change_evidence_pass": observed_ordering_change_pass,
        "slope_difference_evidence_pass": observed_slope_difference_pass,
    }
    decision_flags = {
        "endpoint_point_estimates_have_opposite_signs": endpoint_signs_opposite,
        "endpoint_a_ci_excludes_zero_in_effect_direction": (
            endpoint_a_ci_supports_effect
        ),
        "endpoint_b_ci_excludes_zero_in_effect_direction": (
            endpoint_b_ci_supports_effect
        ),
        "endpoint_cis_are_on_opposite_sides_of_zero": (
            endpoint_cis_on_opposite_sides
        ),
        "did_ci_excludes_zero_in_effect_direction": did_ci_excludes_zero,
        "completeness_pass": completeness_pass,
        "endpoint_scene_coverage_pass": endpoint_scene_coverage_pass,
        "slope_scene_coverage_pass": slope_scene_coverage_pass,
        "frozen_decision_config_hash_verified": config_hash_frozen,
        "all_positive_evidence_gates_pass": (
            all_positive_evidence_gates_pass
        ),
        "ordering_change_pass": ordering_change_pass,
        "slope_difference_pass": slope_difference_pass,
    }
    if not config_hash_frozen:
        decision_flags = {name: False for name in decision_flags}

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "validated",
        "validator": {
            "decision_rule_version": DECISION_RULE_VERSION,
            "path": str(Path(__file__).resolve()),
            "sha256": file_sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "analyzer_json": str(analyzer_json),
            "analyzer_json_sha256": file_sha256(analyzer_json),
            "metric_csv": str(input_csv),
            "metric_csv_sha256": input_sha,
            "expected_manifest": str(expected_manifest),
            "expected_manifest_sha256": manifest_sha,
            "failure_ledgers": {
                method: ledgers[method] for method in (method_a, method_b)
            },
            "decision_config": decision_config_provenance,
        },
        "configuration": {
            "metric": metric,
            "higher_is_better": higher_is_better,
            "method_a": method_a,
            "method_b": method_b,
            "difference_orientation": f"{method_a} - {method_b}",
            "bin_a": bin_a,
            "bin_b": bin_b,
            "minimum_coverage": minimum_coverage,
            "minimum_endpoint_scene_coverage": (
                minimum_endpoint_scene_coverage
            ),
            "minimum_slope_scene_coverage": minimum_slope_scene_coverage,
            "minimum_common_scenes": minimum_common_scenes,
            "slope_alternative": slope_alternative,
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
            "confidence_level": CONFIDENCE_LEVEL,
            "direct_slope_bootstrap_seed_offset": (
                DIRECT_SLOPE_BOOTSTRAP_SEED_OFFSET
            ),
            "direct_slope_bootstrap_seed": (
                seed + DIRECT_SLOPE_BOOTSTRAP_SEED_OFFSET
            ),
            "frozen_decision_config_hash_verified": config_hash_frozen,
            "critical_parameters_cross_checked": (
                critical_parameters_cross_checked
            ),
            "allow_unfrozen_decision_config": (
                allow_unfrozen_decision_config
            ),
        },
        "denominator_and_completeness": {
            "allow_incomplete": allow_incomplete,
            "n_expected": expected_count,
            "n_success": {
                method: len(success_sets[method])
                for method in (method_a, method_b)
            },
            "n_failure": {
                method: len(missing_sets[method])
                for method in (method_a, method_b)
            },
            "n_common": len(common_ids),
            "coverage": coverage,
            "coverage_pass": coverage_pass,
            "missing_sample_ids": {
                method: sorted(missing_sets[method])
                for method in (method_a, method_b)
            },
            "extra_sample_ids": {
                method: sorted(extra_sets[method])
                for method in (method_a, method_b)
            },
            "missing_sets_identical": missing_sets_identical,
            "both_failure_ledgers_provided": both_ledgers_provided,
            "failure_ledgers_match_missing_ids": ledger_matches_missing,
            "failure_ledger_pass": failure_ledger_pass,
            "no_extra_sample_ids": no_extra_ids,
            "completeness_pass": completeness_pass,
        },
        "scene_evidence_coverage": {
            "endpoint": {
                "n_expected": len(expected_endpoint_scenes),
                "n_actual": len(actual_endpoint_scenes),
                "coverage": endpoint_scene_coverage,
                "minimum_required": minimum_endpoint_scene_coverage,
                "coverage_pass": endpoint_scene_coverage_pass,
                "missing_expected_scenes": sorted(
                    expected_endpoint_scenes - actual_endpoint_scenes
                ),
            },
            "slope": {
                "n_expected": len(expected_slope_scenes),
                "n_actual": len(actual_slope_scenes),
                "coverage": slope_scene_coverage,
                "minimum_required": minimum_slope_scene_coverage,
                "coverage_pass": slope_scene_coverage_pass,
                "missing_expected_scenes": sorted(
                    expected_slope_scenes - actual_slope_scenes
                ),
            },
        },
        "endpoint_contrast": {
            "common_scene_count": len(common_scenes),
            "bin_a": {
                "label": bin_a,
                "effect": delta_a,
                "ci95": list(delta_a_ci),
                "sign": _sign(delta_a),
                "ci_supports_effect": endpoint_a_ci_supports_effect,
            },
            "bin_b": {
                "label": bin_b,
                "effect": delta_b,
                "ci95": list(delta_b_ci),
                "sign": _sign(delta_b),
                "ci_supports_effect": endpoint_b_ci_supports_effect,
            },
            "difference_in_differences": {
                "effect": did,
                "ci95": list(did_ci),
                "sign": _sign(did),
                "ci_excludes_zero_in_effect_direction": did_ci_excludes_zero,
            },
        },
        "direct_paired_scene_slope_difference": {
            "scene_count": len(slope_scenes),
            "effect_metric_per_cm": slope_effect,
            "ci95": list(slope_ci),
            "sign": _sign(slope_effect),
            "alternative": slope_alternative,
            "ci_supports_predeclared_difference": (
                config_hash_frozen
                and _slope_rule_passes(
                    slope_ci, alternative=slope_alternative
                )
            ),
            "decision_pass_with_completeness": slope_difference_pass,
        },
        "observed_evidence_flags": observed_decision_flags,
        "decision_flags": decision_flags,
        "claim": {
            "status": claim_status,
            "claimability": (
                "CLAIMABLE"
                if claim_status != "PARTIAL"
                else "NOT_CLAIMABLE"
            ),
            "partial_reasons": sorted(set(partial_reasons)),
            "ordering_change_supported": (
                claim_status != "PARTIAL" and ordering_change_pass
            ),
            "slope_difference_supported": (
                claim_status != "PARTIAL" and slope_difference_pass
            ),
            "boundary": (
                "Ordering and slope flags apply only to the frozen two-method "
                "common-scene panel and do not reproduce Table 12."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the complete frozen PAIR decision rule."
    )
    parser.add_argument("--analyzer-json", type=Path, required=True)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument(
        "--decision-config",
        type=Path,
        required=True,
        help="Decision-rule JSON frozen before model execution",
    )
    parser.add_argument(
        "--expected-decision-config-sha256",
        required=True,
        help="SHA-256 recorded before model execution",
    )
    parser.add_argument("--metric", required=True)
    parser.add_argument("--method-a", required=True)
    parser.add_argument("--method-b", required=True)
    parser.add_argument("--bin-a", default="[1,10)")
    parser.add_argument("--bin-b", default="[100,150]")
    parser.add_argument("--failure-csv-a", type=Path)
    parser.add_argument("--failure-csv-b", type=Path)
    parser.add_argument("--minimum-coverage", type=float, default=0.95)
    parser.add_argument(
        "--minimum-endpoint-scene-coverage",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--minimum-slope-scene-coverage",
        type=float,
        default=0.95,
    )
    parser.add_argument("--minimum-common-scenes", type=int, default=2)
    parser.add_argument(
        "--slope-alternative",
        choices=("two-sided", "method-a-greater", "method-a-less"),
        default="two-sided",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    result = validate_pair_decision(
        args.analyzer_json,
        args.input_csv,
        args.expected_manifest,
        metric=args.metric,
        method_a=args.method_a,
        method_b=args.method_b,
        bin_a=args.bin_a,
        bin_b=args.bin_b,
        failure_csv_a=args.failure_csv_a,
        failure_csv_b=args.failure_csv_b,
        minimum_coverage=args.minimum_coverage,
        minimum_endpoint_scene_coverage=args.minimum_endpoint_scene_coverage,
        minimum_slope_scene_coverage=args.minimum_slope_scene_coverage,
        minimum_common_scenes=args.minimum_common_scenes,
        slope_alternative=args.slope_alternative,
        decision_config=args.decision_config,
        expected_decision_config_sha256=(
            args.expected_decision_config_sha256
        ),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output_json} (SHA-256 {file_sha256(args.output_json)})")


if __name__ == "__main__":
    main()
