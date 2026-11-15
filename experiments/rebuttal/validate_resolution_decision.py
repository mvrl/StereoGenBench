"""Fail-closed decision validator for resolution Stage A and Stage B.

The existing :mod:`analyze_resolution_ranking` script intentionally assumes a
Cartesian method-by-variant panel.  This validator leaves that analyzer
unchanged.  It verifies analyzer reports for the shared ranking variants,
independently recomputes the scene-cluster statistics from the complete raw
CSV, and treats non-Cartesian method-only variants as sensitivity analyses
only.  ``EXP-RES-SCORER-01`` Stage A additionally proves that the same frozen
prediction and target artifacts were scored at exactly three evaluator grids;
``EXP-RES-METHOD-01`` Stage B retains the method-level resolution contract.

Structural, provenance, configuration, hash, or aggregation mismatches raise
``ValueError`` and produce no scientific decision.  Coverage, asymmetric
missingness, or an incomplete failure ledger instead produce ``PARTIAL`` and
force every positive reversal/equivalence/stability flag to false.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from analysis_core import bootstrap_mean_ci, file_sha256, mean, spearman


SCHEMA_VERSION = "stereogenbench-resolution-decision-v2"
CONFIG_SCHEMA_VERSION = "stereogenbench-resolution-plan-v1"
VALIDATOR_NAME = "validate_resolution_decision.py"
VALIDATOR_VERSION = "2.0.0"
ANALYZER_AGGREGATION = (
    "same sample_id panel for every method/variant; samples averaged "
    "within scene; scenes are bootstrap units"
)
RAW_BASE_COLUMNS = {"method", "variant", "sample_id", "scene_label"}
MANIFEST_REQUIRED_COLUMNS = {"sample_id", "scene_label"}
FAILURE_REQUIRED_COLUMNS = {
    "method",
    "variant",
    "sample_id",
    "stage",
    "error_type",
    "error",
}
SHARED_SCOPE = "shared_ranking"
SENSITIVITY_SCOPE = "method_only_sensitivity"
METHOD_LEVEL_STUDY_SCOPE = "method_level_resolution"
EVALUATOR_GRID_STUDY_SCOPE = "evaluator_grid_only"
SCORER_GRID_STAGE_A_VARIANTS = {
    "scorer_416x240": (416, 240),
    "scorer_624x360": (624, 360),
    "scorer_832x480": (832, 480),
}
SCORER_GRID_PROVENANCE_COLUMNS = {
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
}


def _require_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _require_list(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _require_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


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


def _require_probability(value: object, label: str) -> float:
    result = _require_number(value, label)
    if not 0.0 < result <= 1.0:
        raise ValueError(f"{label} must be in (0, 1]")
    return result


def _require_ci(value: object, label: str) -> tuple[float, float]:
    items = _require_list(value, label)
    if len(items) != 2:
        raise ValueError(f"{label} must contain exactly two numbers")
    low = _require_number(items[0], f"{label}[0]")
    high = _require_number(items[1], f"{label}[1]")
    if low > high:
        raise ValueError(f"{label} must be ordered low-to-high")
    return low, high


def _require_unique_strings(value: object, label: str) -> list[str]:
    values = [
        _require_string(item, f"{label}[{index}]")
        for index, item in enumerate(_require_list(value, label))
    ]
    if not values:
        raise ValueError(f"{label} must not be empty")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must contain unique values")
    return values


def _require_positive_dimension(value: object, label: str) -> int:
    return _require_int(value, label, minimum=1)


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read valid JSON from {path}") from error
    return _require_mapping(value, label)


def _checked_hash(
    path: Path,
    expected_sha256: str | None,
    label: str,
    *,
    required: bool = False,
) -> str:
    actual = file_sha256(path)
    if required and not expected_sha256:
        raise ValueError(f"{label} expected SHA-256 is required")
    if expected_sha256 is not None:
        expected = _require_string(expected_sha256, f"{label} expected SHA-256")
        if len(expected) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in expected):
            raise ValueError(f"{label} expected SHA-256 must be 64 hexadecimal digits")
        if actual.lower() != expected.lower():
            raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def _numbers_match(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12)


def _assert_close(actual: float, expected: float, label: str) -> None:
    if not _numbers_match(actual, expected):
        raise ValueError(
            f"Analyzer/raw aggregation mismatch for {label}: "
            f"{actual!r} != {expected!r}"
        )


def _assert_ci_close(
    actual: tuple[float, float],
    expected: tuple[float, float],
    label: str,
) -> None:
    _assert_close(actual[0], expected[0], f"{label} lower bound")
    _assert_close(actual[1], expected[1], f"{label} upper bound")


def _load_manifest(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = MANIFEST_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Expected manifest is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if not sample_id or not scene:
                raise ValueError(f"Empty manifest identifier at row {row_number}")
            if sample_id in rows:
                raise ValueError(f"Duplicate manifest sample_id at row {row_number}")
            rows[sample_id] = scene
    if not rows:
        raise ValueError("Expected manifest contains no rows")
    return rows


def _validate_variant_configuration(
    name: str,
    value: object,
    *,
    ranking_methods: list[str],
) -> dict[str, Any]:
    variant = _require_mapping(value, f"variants.{name}")
    scope = _require_string(variant.get("scope"), f"variants.{name}.scope")
    if scope not in {SHARED_SCOPE, SENSITIVITY_SCOPE}:
        raise ValueError(f"variants.{name}.scope is not supported")
    applicable = _require_unique_strings(
        variant.get("applicable_methods"),
        f"variants.{name}.applicable_methods",
    )
    unknown = set(applicable) - set(ranking_methods)
    if unknown:
        raise ValueError(f"variants.{name} has unknown methods: {sorted(unknown)}")
    if scope == SHARED_SCOPE and set(applicable) != set(ranking_methods):
        raise ValueError(
            f"Shared ranking variant {name} must apply to every ranking method"
        )
    if scope == SENSITIVITY_SCOPE and len(applicable) != 1:
        raise ValueError(
            f"Method-only sensitivity variant {name} must name exactly one method"
        )

    config_id = variant.get("config_id")
    if config_id is not None:
        config_id = _require_string(config_id, f"variants.{name}.config_id")
    resolution_fields: dict[str, dict[str, Any]] = {}
    for field in ("input", "preprocess", "native_output", "scoring_grid"):
        if field in variant:
            mapping = _require_mapping(variant[field], f"variants.{name}.{field}")
            if not mapping:
                raise ValueError(f"variants.{name}.{field} must not be empty")
            resolution_fields[field] = mapping
    if config_id is None and set(resolution_fields) != {
        "input",
        "preprocess",
        "native_output",
        "scoring_grid",
    }:
        raise ValueError(
            f"Variant {name} must provide config_id or explicit input, preprocess, "
            "native_output, and scoring_grid mappings"
        )
    return {
        "scope": scope,
        "applicable_methods": applicable,
        "config_id": config_id,
        "resolution_fields": resolution_fields,
    }


def _load_and_validate_config(
    path: Path,
    *,
    expected_sha256: str | None,
) -> tuple[dict[str, Any], str]:
    config_sha = _checked_hash(
        path,
        expected_sha256,
        "resolution decision config",
        required=True,
    )
    config = _load_json_object(path, "resolution decision config")
    if _require_string(config.get("schema_version"), "config.schema_version") != (
        CONFIG_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported resolution config schema_version")
    experiment_id = _require_string(
        config.get("experiment_id"), "config.experiment_id"
    )
    study_scope = config.get("study_scope", METHOD_LEVEL_STUDY_SCOPE)
    study_scope = _require_string(study_scope, "config.study_scope")
    if study_scope not in {
        METHOD_LEVEL_STUDY_SCOPE,
        EVALUATOR_GRID_STUDY_SCOPE,
    }:
        raise ValueError("config.study_scope is not supported")
    expected_experiment_id = (
        "EXP-RES-SCORER-01"
        if study_scope == EVALUATOR_GRID_STUDY_SCOPE
        else "EXP-RES-METHOD-01"
    )
    if experiment_id != expected_experiment_id:
        raise ValueError(
            f"config.experiment_id must be {expected_experiment_id} for "
            f"study_scope={study_scope}"
        )

    ranking_methods = _require_unique_strings(
        config.get("ranking_methods"), "config.ranking_methods"
    )
    if len(ranking_methods) < 2:
        raise ValueError("config.ranking_methods must contain at least two methods")
    reference_variant = _require_string(
        config.get("reference_variant"), "config.reference_variant"
    )
    minimum_coverage = _require_probability(
        config.get("minimum_coverage"), "config.minimum_coverage"
    )
    minimum_scene_coverage = _require_probability(
        config.get("minimum_scene_coverage"), "config.minimum_scene_coverage"
    )
    minimum_common_scenes = _require_int(
        config.get("minimum_common_scenes"),
        "config.minimum_common_scenes",
        minimum=2,
    )
    bootstrap_iterations = _require_int(
        config.get("bootstrap_iterations"),
        "config.bootstrap_iterations",
        minimum=1,
    )
    seed = _require_int(config.get("seed"), "config.seed")

    metric_values = _require_mapping(config.get("metrics"), "config.metrics")
    if not metric_values:
        raise ValueError("config.metrics must not be empty")
    metrics: dict[str, dict[str, Any]] = {}
    for metric_name, raw_metric in metric_values.items():
        metric = _require_string(metric_name, "config metric name")
        details = _require_mapping(raw_metric, f"config.metrics.{metric}")
        metrics[metric] = {
            "higher_is_better": _require_bool(
                details.get("higher_is_better"),
                f"config.metrics.{metric}.higher_is_better",
            ),
            "unit": _require_string(
                details.get("unit"), f"config.metrics.{metric}.unit"
            ),
        }

    variant_values = _require_mapping(config.get("variants"), "config.variants")
    if not variant_values:
        raise ValueError("config.variants must not be empty")
    variants = {
        _require_string(name, "config variant name"): _validate_variant_configuration(
            name,
            value,
            ranking_methods=ranking_methods,
        )
        for name, value in variant_values.items()
    }
    if reference_variant not in variants:
        raise ValueError("config.reference_variant is not declared in variants")
    if variants[reference_variant]["scope"] != SHARED_SCOPE:
        raise ValueError("config.reference_variant must be a shared ranking variant")
    shared_variants = sorted(
        name for name, value in variants.items() if value["scope"] == SHARED_SCOPE
    )
    if len(shared_variants) < 2:
        raise ValueError("At least two shared ranking variants are required")
    if study_scope == EVALUATOR_GRID_STUDY_SCOPE:
        expected_variant_names = set(SCORER_GRID_STAGE_A_VARIANTS)
        if set(variants) != expected_variant_names:
            raise ValueError(
                "evaluator_grid_only Stage A requires exactly "
                f"{sorted(expected_variant_names)}"
            )
        if reference_variant != "scorer_832x480":
            raise ValueError(
                "evaluator_grid_only Stage A reference_variant must be "
                "scorer_832x480"
            )
        reference_controls: dict[str, dict[str, Any]] | None = None
        observed_grids: set[tuple[int, int]] = set()
        for variant_name, expected_grid in SCORER_GRID_STAGE_A_VARIANTS.items():
            details = variants[variant_name]
            if details["scope"] != SHARED_SCOPE:
                raise ValueError(
                    "Every evaluator_grid_only Stage A variant must be "
                    "shared_ranking"
                )
            fields = details["resolution_fields"]
            if set(fields) != {
                "input",
                "preprocess",
                "native_output",
                "scoring_grid",
            }:
                raise ValueError(
                    f"evaluator_grid_only variant {variant_name} must declare "
                    "explicit input, preprocess, native_output, and scoring_grid"
                )
            grid = fields["scoring_grid"]
            width = _require_positive_dimension(
                grid.get("width"),
                f"variants.{variant_name}.scoring_grid.width",
            )
            height = _require_positive_dimension(
                grid.get("height"),
                f"variants.{variant_name}.scoring_grid.height",
            )
            if (width, height) != expected_grid:
                raise ValueError(
                    f"variants.{variant_name}.scoring_grid must be "
                    f"{expected_grid[0]}x{expected_grid[1]}"
                )
            observed_grids.add((width, height))
            controls = {
                key: fields[key]
                for key in ("input", "preprocess", "native_output")
            }
            if reference_controls is None:
                reference_controls = controls
            elif controls != reference_controls:
                raise ValueError(
                    "evaluator_grid_only variants may differ only in "
                    "scoring_grid"
                )
        if len(observed_grids) != len(SCORER_GRID_STAGE_A_VARIANTS):
            raise ValueError(
                "evaluator_grid_only Stage A scoring grids must be distinct"
            )

    expected_cells_raw = _require_list(
        config.get("expected_cells"), "config.expected_cells"
    )
    expected_cells: list[tuple[str, str]] = []
    for index, raw_cell in enumerate(expected_cells_raw):
        cell = _require_mapping(raw_cell, f"config.expected_cells[{index}]")
        method = _require_string(
            cell.get("method"), f"config.expected_cells[{index}].method"
        )
        variant = _require_string(
            cell.get("variant"), f"config.expected_cells[{index}].variant"
        )
        expected_cells.append((method, variant))
    if len(expected_cells) != len(set(expected_cells)):
        raise ValueError("config.expected_cells contains duplicate cells")
    implied_cells = {
        (method, variant)
        for variant, details in variants.items()
        for method in details["applicable_methods"]
    }
    if set(expected_cells) != implied_cells:
        raise ValueError(
            "config.expected_cells does not exactly match variant applicability"
        )

    family_values = _require_mapping(config.get("families"), "config.families")
    if not family_values:
        raise ValueError("config.families must not be empty")
    families: dict[str, dict[str, Any]] = {}
    for family_name, raw_family in family_values.items():
        family = _require_string(family_name, "config family name")
        details = _require_mapping(raw_family, f"config.families.{family}")
        multiplicity = _require_string(
            details.get("multiplicity"),
            f"config.families.{family}.multiplicity",
        )
        if multiplicity != "bonferroni":
            raise ValueError("Only predeclared Bonferroni families are supported")
        families[family] = {
            "alpha": _require_probability(
                details.get("alpha"), f"config.families.{family}.alpha"
            ),
            "multiplicity": multiplicity,
        }

    contrasts_raw = _require_list(
        config.get("primary_contrasts"), "config.primary_contrasts"
    )
    if not contrasts_raw:
        raise ValueError("config.primary_contrasts must not be empty")
    contrasts: list[dict[str, Any]] = []
    contrast_ids: set[str] = set()
    contrast_keys: set[tuple[str, frozenset[str], str, str]] = set()
    used_families: set[str] = set()
    for index, raw_contrast in enumerate(contrasts_raw):
        label = f"config.primary_contrasts[{index}]"
        item = _require_mapping(raw_contrast, label)
        contrast_id = _require_string(item.get("id"), f"{label}.id")
        if contrast_id in contrast_ids:
            raise ValueError("config.primary_contrasts contains duplicate ids")
        contrast_ids.add(contrast_id)
        metric = _require_string(item.get("metric"), f"{label}.metric")
        if metric not in metrics:
            raise ValueError(f"{label}.metric is not configured")
        method_a = _require_string(item.get("method_a"), f"{label}.method_a")
        method_b = _require_string(item.get("method_b"), f"{label}.method_b")
        if method_a == method_b or {method_a, method_b} - set(ranking_methods):
            raise ValueError(f"{label} must name two distinct ranking methods")
        reference = _require_string(
            item.get("reference_variant"), f"{label}.reference_variant"
        )
        candidate = _require_string(
            item.get("candidate_variant"), f"{label}.candidate_variant"
        )
        if reference != reference_variant:
            raise ValueError(f"{label} reference does not match frozen reference")
        if (
            candidate == reference
            or candidate not in variants
            or variants[candidate]["scope"] != SHARED_SCOPE
        ):
            raise ValueError(f"{label} candidate must be a non-reference shared variant")
        family = _require_string(item.get("family"), f"{label}.family")
        if family not in families:
            raise ValueError(f"{label}.family is not configured")
        used_families.add(family)

        margin_value = item.get("equivalence_margin")
        if margin_value is None:
            margin: float | None = None
            if item.get("equivalence_unit") not in (None, ""):
                raise ValueError(
                    f"{label}.equivalence_unit is invalid without a margin"
                )
            margin_unit: str | None = None
        else:
            margin = _require_number(margin_value, f"{label}.equivalence_margin")
            if margin <= 0:
                raise ValueError(f"{label}.equivalence_margin must be positive")
            margin_unit = _require_string(
                item.get("equivalence_unit"), f"{label}.equivalence_unit"
            )
            if margin_unit != metrics[metric]["unit"]:
                raise ValueError(
                    f"{label}.equivalence_unit must match the metric unit"
                )

        key = (metric, frozenset((method_a, method_b)), reference, candidate)
        if key in contrast_keys:
            raise ValueError("Duplicate oriented/unoriented primary contrast")
        contrast_keys.add(key)
        contrasts.append(
            {
                "id": contrast_id,
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "reference_variant": reference,
                "candidate_variant": candidate,
                "family": family,
                "equivalence_margin": margin,
                "equivalence_unit": margin_unit,
            }
        )
    if used_families != set(families):
        raise ValueError("Every configured multiplicity family must be used")

    family_sizes: dict[str, int] = defaultdict(int)
    for contrast in contrasts:
        family_sizes[contrast["family"]] += 1
    for family, size in family_sizes.items():
        # A supported ordering reversal requires three interval decisions:
        # reference endpoint, candidate endpoint, and their DiD.  Treat all
        # three as members of the frozen Bonferroni family so that an
        # "adjusted CI" cannot silently mean an unadjusted 95% interval when
        # only one pair/variant contrast was declared.
        test_count = 3 * size
        families[family]["contrast_count"] = size
        families[family]["test_count"] = test_count
        families[family]["adjusted_alpha"] = (
            families[family]["alpha"] / test_count
        )

    exhaustive_keys = {
        (
            metric,
            frozenset(pair),
            reference_variant,
            candidate,
        )
        for metric in metrics
        for candidate in shared_variants
        if candidate != reference_variant
        for pair in itertools.combinations(ranking_methods, 2)
    }
    primary_scope_complete = contrast_keys == exhaustive_keys

    return (
        {
            "experiment_id": experiment_id,
            "study_scope": study_scope,
            "ranking_methods": ranking_methods,
            "reference_variant": reference_variant,
            "minimum_coverage": minimum_coverage,
            "minimum_scene_coverage": minimum_scene_coverage,
            "minimum_common_scenes": minimum_common_scenes,
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
            "metrics": metrics,
            "variants": variants,
            "shared_variants": shared_variants,
            "expected_cells": expected_cells,
            "families": families,
            "primary_contrasts": contrasts,
            "primary_contrast_scope_complete": primary_scope_complete,
            "expected_primary_contrast_count": len(exhaustive_keys),
        },
        config_sha,
    )


def _load_metric_rows(
    path: Path,
    *,
    metrics: Iterable[str],
    expected_cells: set[tuple[str, str]],
    manifest: dict[str, str],
) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    metric_names = list(metrics)
    rows: dict[tuple[str, str], dict[str, dict[str, float]]] = {
        cell: {} for cell in expected_cells
    }
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = (RAW_BASE_COLUMNS | set(metric_names)) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Raw metric CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            variant = row["variant"].strip()
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if not method or not variant or not sample_id or not scene:
                raise ValueError(f"Empty raw identifier at row {row_number}")
            cell = (method, variant)
            if cell not in expected_cells:
                raise ValueError(f"Unexpected method/variant cell at row {row_number}")
            if sample_id not in manifest:
                raise ValueError(f"Unexpected sample_id at row {row_number}: {sample_id}")
            if scene != manifest[sample_id]:
                raise ValueError(f"Scene mismatch for sample_id {sample_id}")
            if sample_id in rows[cell]:
                raise ValueError(
                    f"Duplicate method/variant/sample_id at row {row_number}"
                )
            values: dict[str, float] = {}
            for metric in metric_names:
                try:
                    value = float(row[metric])
                except ValueError as error:
                    raise ValueError(
                        f"Invalid {metric} at raw row {row_number}"
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {metric} at raw row {row_number}")
                values[metric] = value
            rows[cell][sample_id] = values
    return rows


def _parse_csv_positive_int(value: str, *, label: str, row_number: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {label} at raw row {row_number}") from error
    if parsed <= 0:
        raise ValueError(f"{label} must be positive at raw row {row_number}")
    return parsed


def _validate_evaluator_grid_raw_provenance(
    path: Path,
    *,
    config: dict[str, Any],
    manifest: dict[str, str],
) -> dict[str, Any] | None:
    """Verify that Stage A re-scores fixed predictions and changes only the grid."""

    if config["study_scope"] != EVALUATOR_GRID_STUDY_SCOPE:
        return None

    expected_cells = set(config["expected_cells"])
    prediction_identity: dict[
        tuple[str, str], tuple[str, str, str, int, int]
    ] = {}
    target_identity: dict[str, tuple[str, str, int, int]] = {}
    variants_by_method_sample: dict[tuple[str, str], set[str]] = defaultdict(set)
    seen: set[tuple[str, str, str]] = set()
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = (
            RAW_BASE_COLUMNS | SCORER_GRID_PROVENANCE_COLUMNS
        ) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "evaluator_grid_only raw metric CSV is missing provenance "
                f"columns: {sorted(missing)}"
            )
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            variant = row["variant"].strip()
            sample_id = row["sample_id"].strip()
            key = (method, variant, sample_id)
            if key in seen:
                raise ValueError(
                    "Duplicate evaluator-grid provenance key at raw row "
                    f"{row_number}"
                )
            seen.add(key)
            if (method, variant) not in expected_cells:
                raise ValueError(
                    f"Unexpected evaluator-grid cell at raw row {row_number}"
                )
            if sample_id not in manifest:
                raise ValueError(
                    f"Unexpected evaluator-grid sample at raw row {row_number}"
                )
            width = _parse_csv_positive_int(
                row["score_width"],
                label="score_width",
                row_number=row_number,
            )
            height = _parse_csv_positive_int(
                row["score_height"],
                label="score_height",
                row_number=row_number,
            )
            expected_width, expected_height = SCORER_GRID_STAGE_A_VARIANTS[variant]
            if (width, height) != (expected_width, expected_height):
                raise ValueError(
                    f"Raw scorer grid does not match variant {variant} at "
                    f"row {row_number}"
                )
            prediction_root = row["prediction_root"].strip()
            prediction_relpath = row["prediction_relpath"].strip()
            prediction_sha = row["prediction_sha256"].strip().lower()
            target_relpath = row["target_rgb_relpath"].strip()
            target_sha = row["target_rgb_sha256"].strip().lower()
            if not all(
                (
                    prediction_root,
                    prediction_relpath,
                    prediction_sha,
                    target_relpath,
                    target_sha,
                )
            ):
                raise ValueError(
                    f"Empty evaluator-grid provenance at raw row {row_number}"
                )
            if len(prediction_sha) != 64 or any(
                character not in "0123456789abcdef"
                for character in prediction_sha
            ):
                raise ValueError(
                    f"Invalid prediction_sha256 at raw row {row_number}"
                )
            if len(target_sha) != 64 or any(
                character not in "0123456789abcdef"
                for character in target_sha
            ):
                raise ValueError(
                    f"Invalid target_rgb_sha256 at raw row {row_number}"
                )
            pred_width = _parse_csv_positive_int(
                row["prediction_native_width"],
                label="prediction_native_width",
                row_number=row_number,
            )
            pred_height = _parse_csv_positive_int(
                row["prediction_native_height"],
                label="prediction_native_height",
                row_number=row_number,
            )
            target_width = _parse_csv_positive_int(
                row["target_native_width"],
                label="target_native_width",
                row_number=row_number,
            )
            target_height = _parse_csv_positive_int(
                row["target_native_height"],
                label="target_native_height",
                row_number=row_number,
            )
            prediction_tuple = (
                prediction_root,
                prediction_relpath,
                prediction_sha,
                pred_width,
                pred_height,
            )
            method_sample = (method, sample_id)
            if (
                method_sample in prediction_identity
                and prediction_identity[method_sample] != prediction_tuple
            ):
                raise ValueError(
                    "evaluator_grid_only variants did not reuse the same "
                    f"prediction artifact for {method}/{sample_id}"
                )
            prediction_identity[method_sample] = prediction_tuple
            variants_by_method_sample[method_sample].add(variant)

            target_tuple = (
                target_relpath,
                target_sha,
                target_width,
                target_height,
            )
            if (
                sample_id in target_identity
                and target_identity[sample_id] != target_tuple
            ):
                raise ValueError(
                    "evaluator_grid_only variants did not reuse the same "
                    f"target artifact for {sample_id}"
                )
            target_identity[sample_id] = target_tuple
            row_count += 1

    if row_count == 0:
        raise ValueError("evaluator_grid_only raw metric CSV contains no rows")
    complete_prediction_groups = sum(
        variants == set(SCORER_GRID_STAGE_A_VARIANTS)
        for variants in variants_by_method_sample.values()
    )
    return {
        "study_scope": EVALUATOR_GRID_STUDY_SCOPE,
        "stage": "scorer_grid_stage_a",
        "controlled_axis": "scoring_grid",
        "configured_grids": {
            name: {"width": width, "height": height}
            for name, (width, height) in SCORER_GRID_STAGE_A_VARIANTS.items()
        },
        "source_rows_checked": row_count,
        "method_sample_prediction_groups_checked": len(prediction_identity),
        "complete_three_grid_prediction_groups": complete_prediction_groups,
        "same_prediction_artifact_verified_for_all_successful_rows": True,
        "same_target_artifact_verified_for_all_successful_rows": True,
        "method_input_resolution_tested": False,
        "inference_preprocessing_tested": False,
    }


def _load_failure_ledger(
    path: Path,
    *,
    expected_cells: set[tuple[str, str]],
    expected_ids: set[str],
    success_keys: set[tuple[str, str, str]],
) -> dict[str, Any]:
    failures: dict[tuple[str, str, str], dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = FAILURE_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Failure ledger is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            variant = row["variant"].strip()
            sample_id = row["sample_id"].strip()
            stage = row["stage"].strip()
            error_type = row["error_type"].strip()
            error = row["error"].strip()
            if not all((method, variant, sample_id, stage, error_type, error)):
                raise ValueError(f"Empty failure-ledger field at row {row_number}")
            cell = (method, variant)
            key = (method, variant, sample_id)
            if cell not in expected_cells or sample_id not in expected_ids:
                raise ValueError(f"Unexpected failure-ledger key at row {row_number}")
            if key in success_keys:
                raise ValueError(
                    f"Failure ledger conflicts with a successful row at {row_number}"
                )
            if key in failures:
                raise ValueError(f"Duplicate failure-ledger key at row {row_number}")
            failures[key] = {
                "stage": stage,
                "error_type": error_type,
                "error": error,
            }
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "keys": set(failures),
        "records": failures,
    }


def _scene_means(
    rows: dict[tuple[str, str], dict[str, dict[str, float]]],
    *,
    cells: Sequence[tuple[str, str]],
    sample_ids: set[str],
    manifest: dict[str, str],
    metric: str,
) -> dict[tuple[str, str], dict[str, float]]:
    output: dict[tuple[str, str], dict[str, float]] = {}
    for cell in cells:
        grouped: dict[str, list[float]] = defaultdict(list)
        for sample_id in sorted(sample_ids):
            grouped[manifest[sample_id]].append(rows[cell][sample_id][metric])
        output[cell] = {
            scene: mean(values) for scene, values in sorted(grouped.items())
        }
    return output


def _ci_supports_effect(effect: float, ci: tuple[float, float]) -> bool:
    return (effect > 0 and ci[0] > 0) or (effect < 0 and ci[1] < 0)


def _ci_inside_margin(ci: tuple[float, float], margin: float) -> bool:
    return ci[0] > -margin and ci[1] < margin


def _sign(value: float) -> str:
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def _resolve_analyzer_input(report_path: Path, input_value: str) -> Path:
    candidate = Path(input_value)
    if not candidate.is_absolute():
        candidate = report_path.parent / candidate
    return candidate.resolve()


def _projection_rows(
    path: Path,
    *,
    metric: str,
    expected_cells: set[tuple[str, str]],
    manifest: dict[str, str],
) -> dict[tuple[str, str], dict[str, float]]:
    rows: dict[tuple[str, str], dict[str, float]] = {
        cell: {} for cell in expected_cells
    }
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = (RAW_BASE_COLUMNS | {metric}) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Analyzer source CSV is missing columns: {sorted(missing)}"
            )
        for row_number, row in enumerate(reader, start=2):
            cell = (row["method"].strip(), row["variant"].strip())
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if cell not in expected_cells:
                raise ValueError(
                    f"Analyzer source contains an out-of-scope cell at row {row_number}"
                )
            if sample_id not in manifest or scene != manifest[sample_id]:
                raise ValueError(
                    f"Analyzer source sample/scene mismatch at row {row_number}"
                )
            if sample_id in rows[cell]:
                raise ValueError(
                    f"Duplicate analyzer source key at row {row_number}"
                )
            try:
                value = float(row[metric])
            except ValueError as error:
                raise ValueError(
                    f"Invalid analyzer source metric at row {row_number}"
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"Non-finite analyzer source metric at row {row_number}"
                )
            rows[cell][sample_id] = value
    return rows


def _find_exact_row(
    rows: object,
    *,
    key_fields: dict[str, object],
    label: str,
) -> dict[str, Any]:
    values = _require_list(rows, label)
    matches: list[dict[str, Any]] = []
    for index, raw in enumerate(values):
        row = _require_mapping(raw, f"{label}[{index}]")
        if all(row.get(field) == value for field, value in key_fields.items()):
            matches.append(row)
    if len(matches) != 1:
        raise ValueError(
            f"{label} must contain exactly one row matching {key_fields}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _validate_analyzer_report(
    report_path: Path,
    *,
    raw_rows: dict[tuple[str, str], dict[str, dict[str, float]]],
    manifest: dict[str, str],
    manifest_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    report = _load_json_object(report_path, "resolution analyzer JSON")
    metric = _require_string(report.get("metric"), "analyzer.metric")
    if metric not in config["metrics"]:
        raise ValueError(f"Analyzer metric {metric!r} is not configured")
    if _require_bool(
        report.get("higher_is_better"), "analyzer.higher_is_better"
    ) != config["metrics"][metric]["higher_is_better"]:
        raise ValueError("Analyzer metric direction does not match frozen config")
    if _require_string(
        report.get("reference_variant"), "analyzer.reference_variant"
    ) != config["reference_variant"]:
        raise ValueError("Analyzer reference variant does not match frozen config")
    if _require_string(report.get("aggregation"), "analyzer.aggregation") != (
        ANALYZER_AGGREGATION
    ):
        raise ValueError("Analyzer aggregation contract does not match")
    if _require_int(
        report.get("bootstrap_iterations"),
        "analyzer.bootstrap_iterations",
        minimum=1,
    ) != config["bootstrap_iterations"]:
        raise ValueError("Analyzer bootstrap iterations do not match frozen config")
    if _require_int(report.get("seed"), "analyzer.seed") != config["seed"]:
        raise ValueError("Analyzer seed does not match frozen config")

    methods = _require_unique_strings(report.get("methods"), "analyzer.methods")
    variants = _require_unique_strings(report.get("variants"), "analyzer.variants")
    expected_methods = sorted(config["ranking_methods"])
    expected_variants = sorted(config["shared_variants"])
    if methods != expected_methods:
        raise ValueError("Analyzer methods do not match shared ranking methods")
    if variants != expected_variants:
        raise ValueError("Analyzer variants do not match shared ranking variants")

    manifest_sha = file_sha256(manifest_path)
    if _require_string(
        report.get("expected_manifest_sha256"),
        "analyzer.expected_manifest_sha256",
    ).lower() != manifest_sha.lower():
        raise ValueError("Analyzer expected-manifest hash mismatch")

    input_value = _require_string(report.get("input_csv"), "analyzer.input_csv")
    analyzer_input = _resolve_analyzer_input(report_path, input_value)
    if not analyzer_input.is_file():
        raise ValueError("Analyzer source CSV cannot be resolved")
    analyzer_input_sha = file_sha256(analyzer_input)
    if _require_string(
        report.get("input_csv_sha256"), "analyzer.input_csv_sha256"
    ).lower() != analyzer_input_sha.lower():
        raise ValueError("Analyzer source CSV hash mismatch")

    shared_cells = {
        (method, variant)
        for method in expected_methods
        for variant in expected_variants
    }
    projection = _projection_rows(
        analyzer_input,
        metric=metric,
        expected_cells=shared_cells,
        manifest=manifest,
    )
    for cell in sorted(shared_cells):
        raw_projection = {
            sample_id: values[metric]
            for sample_id, values in raw_rows[cell].items()
        }
        if set(projection[cell]) != set(raw_projection):
            raise ValueError(
                f"Analyzer/full-raw successful sample sets differ for {cell}"
            )
        for sample_id, value in projection[cell].items():
            _assert_close(
                value,
                raw_projection[sample_id],
                f"analyzer projection {cell}/{sample_id}",
            )

    expected_ids = set(manifest)
    sample_sets = {cell: set(projection[cell]) for cell in shared_cells}
    common_ids = set.intersection(*(sample_sets[cell] for cell in sorted(shared_cells)))
    if not common_ids:
        raise ValueError("Analyzer shared panel has no common sample IDs")
    analyzer_balanced = _require_int(
        report.get("balanced_sample_count"),
        "analyzer.balanced_sample_count",
        minimum=1,
    )
    if analyzer_balanced != len(common_ids):
        raise ValueError("Analyzer balanced sample count mismatch")
    expected_incomplete = {
        f"{method}/{variant}": {
            "missing": len(expected_ids - sample_sets[(method, variant)]),
            "extra": len(sample_sets[(method, variant)] - expected_ids),
        }
        for method, variant in sorted(shared_cells)
        if sample_sets[(method, variant)] != expected_ids
    }
    actual_incomplete = _require_mapping(
        report.get("incomplete_sets_before_intersection"),
        "analyzer.incomplete_sets_before_intersection",
    )
    if actual_incomplete != expected_incomplete:
        raise ValueError("Analyzer incomplete-set accounting mismatch")
    allow_incomplete = _require_bool(
        report.get("allow_incomplete"), "analyzer.allow_incomplete"
    )
    if expected_incomplete and not allow_incomplete:
        raise ValueError(
            "Analyzer reports incomplete cells while allow_incomplete is false"
        )

    scene_values = _scene_means(
        raw_rows,
        cells=sorted(shared_cells),
        sample_ids=common_ids,
        manifest=manifest,
        metric=metric,
    )
    scenes = sorted(
        set.intersection(*(set(scene_values[cell]) for cell in sorted(shared_cells)))
    )
    if _require_int(
        report.get("balanced_scene_count"),
        "analyzer.balanced_scene_count",
        minimum=1,
    ) != len(scenes):
        raise ValueError("Analyzer balanced scene count mismatch")

    method_means: dict[str, dict[str, float]] = defaultdict(dict)
    for variant in expected_variants:
        for method in expected_methods:
            method_means[variant][method] = mean(
                scene_values[(method, variant)][scene] for scene in scenes
            )
    rankings = _require_mapping(report.get("rankings"), "analyzer.rankings")
    if set(rankings) != set(expected_variants):
        raise ValueError("Analyzer ranking variants mismatch")
    for variant in expected_variants:
        expected_order = sorted(
            method_means[variant].items(),
            key=lambda item: item[1],
            reverse=config["metrics"][metric]["higher_is_better"],
        )
        rows_for_variant = _require_list(
            rankings[variant], f"analyzer.rankings.{variant}"
        )
        if len(rows_for_variant) != len(expected_order):
            raise ValueError("Analyzer ranking row count mismatch")
        for index, ((method, value), raw_row) in enumerate(
            zip(expected_order, rows_for_variant),
            start=1,
        ):
            row = _require_mapping(
                raw_row, f"analyzer.rankings.{variant}[{index - 1}]"
            )
            if row.get("method") != method or row.get("rank") != index:
                raise ValueError("Analyzer ranking order mismatch")
            _assert_close(
                _require_number(row.get("mean"), "analyzer ranking mean"),
                value,
                "ranking mean",
            )

    paired_rows = report.get("paired_method_deltas")
    ordering_rows = report.get("paired_method_ordering_contrasts")
    reference = config["reference_variant"]
    iterations = config["bootstrap_iterations"]
    seed = config["seed"]
    expected_candidate_count = len(expected_variants) - 1
    if len(_require_list(paired_rows, "analyzer.paired_method_deltas")) != (
        expected_candidate_count * len(expected_methods)
    ):
        raise ValueError("Analyzer paired-method-delta row count mismatch")
    if len(
        _require_list(
            ordering_rows,
            "analyzer.paired_method_ordering_contrasts",
        )
    ) != (
        expected_candidate_count
        * len(list(itertools.combinations(expected_methods, 2)))
    ):
        raise ValueError("Analyzer pairwise-ordering row count mismatch")
    for variant_index, variant in enumerate(expected_variants):
        if variant == reference:
            continue
        for method_index, method in enumerate(expected_methods):
            values = [
                scene_values[(method, variant)][scene]
                - scene_values[(method, reference)][scene]
                for scene in scenes
            ]
            effect, low, high = bootstrap_mean_ci(
                values,
                iterations=iterations,
                seed=seed + 100 * variant_index + method_index,
            )
            row = _find_exact_row(
                paired_rows,
                key_fields={
                    "method": method,
                    "reference_variant": reference,
                    "candidate_variant": variant,
                },
                label="analyzer.paired_method_deltas",
            )
            if _require_int(row.get("scene_count"), "paired delta scene_count") != (
                len(scenes)
            ):
                raise ValueError("Analyzer paired-delta scene count mismatch")
            _assert_close(
                _require_number(
                    row.get("candidate_minus_reference"),
                    "paired delta effect",
                ),
                effect,
                "paired method delta",
            )
            _assert_ci_close(
                (
                    _require_number(row.get("ci95_low"), "paired delta CI low"),
                    _require_number(row.get("ci95_high"), "paired delta CI high"),
                ),
                (low, high),
                "paired method delta CI",
            )

        for pair_index, (method_a, method_b) in enumerate(
            itertools.combinations(expected_methods, 2)
        ):
            ref_values = [
                scene_values[(method_a, reference)][scene]
                - scene_values[(method_b, reference)][scene]
                for scene in scenes
            ]
            candidate_values = [
                scene_values[(method_a, variant)][scene]
                - scene_values[(method_b, variant)][scene]
                for scene in scenes
            ]
            did_values = [
                candidate - ref
                for ref, candidate in zip(ref_values, candidate_values)
            ]
            ref_effect, ref_low, ref_high = bootstrap_mean_ci(
                ref_values,
                iterations=iterations,
                seed=seed + 10000 + 10 * variant_index + 3 * pair_index,
            )
            candidate_effect, candidate_low, candidate_high = bootstrap_mean_ci(
                candidate_values,
                iterations=iterations,
                seed=seed + 10001 + 10 * variant_index + 3 * pair_index,
            )
            did_effect, did_low, did_high = bootstrap_mean_ci(
                did_values,
                iterations=iterations,
                seed=seed + 10002 + 10 * variant_index + 3 * pair_index,
            )
            row = _find_exact_row(
                ordering_rows,
                key_fields={
                    "candidate_variant": variant,
                    "method_a": method_a,
                    "method_b": method_b,
                },
                label="analyzer.paired_method_ordering_contrasts",
            )
            _assert_close(
                _require_number(
                    row.get("reference_mean_difference"),
                    "ordering reference effect",
                ),
                ref_effect,
                "ordering reference effect",
            )
            _assert_ci_close(
                _require_ci(row.get("reference_ci95"), "ordering reference CI"),
                (ref_low, ref_high),
                "ordering reference CI",
            )
            _assert_close(
                _require_number(
                    row.get("candidate_mean_difference"),
                    "ordering candidate effect",
                ),
                candidate_effect,
                "ordering candidate effect",
            )
            _assert_ci_close(
                _require_ci(row.get("candidate_ci95"), "ordering candidate CI"),
                (candidate_low, candidate_high),
                "ordering candidate CI",
            )
            _assert_close(
                _require_number(
                    row.get("difference_in_differences"), "ordering DiD"
                ),
                did_effect,
                "ordering DiD",
            )
            _assert_ci_close(
                _require_ci(
                    row.get("difference_in_differences_ci95"),
                    "ordering DiD CI",
                ),
                (did_low, did_high),
                "ordering DiD CI",
            )

    correlations = _require_list(
        report.get("variant_rank_correlations"),
        "analyzer.variant_rank_correlations",
    )
    if len(correlations) != expected_candidate_count:
        raise ValueError("Analyzer rank-correlation row count mismatch")
    for variant in expected_variants:
        if variant == reference:
            continue
        row = _find_exact_row(
            correlations,
            key_fields={
                "reference_variant": reference,
                "candidate_variant": variant,
            },
            label="analyzer.variant_rank_correlations",
        )
        expected_rho = spearman(
            [method_means[reference][method] for method in expected_methods],
            [method_means[variant][method] for method in expected_methods],
            higher_is_better=config["metrics"][metric]["higher_is_better"],
        )
        actual_rho = row.get("spearman_rho")
        if expected_rho is None:
            if actual_rho is not None:
                raise ValueError("Analyzer Spearman nullability mismatch")
        else:
            _assert_close(
                _require_number(actual_rho, "analyzer Spearman rho"),
                expected_rho,
                "Spearman rho",
            )

    return {
        "metric": metric,
        "path": str(report_path),
        "sha256": file_sha256(report_path),
        "source_csv": str(analyzer_input),
        "source_csv_sha256": analyzer_input_sha,
        "balanced_sample_count": len(common_ids),
        "balanced_scene_count": len(scenes),
        "aggregation_verified": True,
    }


def validate_resolution_decision(
    analyzer_jsons: Sequence[Path],
    input_csv: Path,
    expected_manifest: Path,
    config_json: Path,
    *,
    expected_config_sha256: str | None,
    failure_ledger: Path | None = None,
    expected_input_sha256: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_failure_sha256: str | None = None,
) -> dict[str, object]:
    """Validate resolution robustness under a frozen, fail-closed contract."""

    analyzer_paths = [path.resolve() for path in analyzer_jsons]
    if not analyzer_paths:
        raise ValueError("At least one analyzer JSON is required")
    if len(analyzer_paths) != len(set(analyzer_paths)):
        raise ValueError("Analyzer JSON paths must be unique")
    input_csv = input_csv.resolve()
    expected_manifest = expected_manifest.resolve()
    config_json = config_json.resolve()
    config, config_sha = _load_and_validate_config(
        config_json,
        expected_sha256=expected_config_sha256,
    )
    input_sha = _checked_hash(input_csv, expected_input_sha256, "raw metric CSV")
    manifest_sha = _checked_hash(
        expected_manifest,
        expected_manifest_sha256,
        "expected manifest",
    )
    manifest = _load_manifest(expected_manifest)
    expected_ids = set(manifest)
    expected_cells = set(config["expected_cells"])
    raw_rows = _load_metric_rows(
        input_csv,
        metrics=config["metrics"],
        expected_cells=expected_cells,
        manifest=manifest,
    )
    evaluator_grid_provenance = _validate_evaluator_grid_raw_provenance(
        input_csv,
        config=config,
        manifest=manifest,
    )

    success_keys = {
        (method, variant, sample_id)
        for (method, variant), samples in raw_rows.items()
        for sample_id in samples
    }
    ledger: dict[str, Any] | None = None
    if failure_ledger is not None:
        failure_ledger = failure_ledger.resolve()
        failure_sha = _checked_hash(
            failure_ledger,
            expected_failure_sha256,
            "failure ledger",
        )
        ledger = _load_failure_ledger(
            failure_ledger,
            expected_cells=expected_cells,
            expected_ids=expected_ids,
            success_keys=success_keys,
        )
        if ledger["sha256"] != failure_sha:
            raise ValueError("Failure-ledger hash changed while reading")
    elif expected_failure_sha256 is not None:
        raise ValueError("Expected failure-ledger hash supplied without a ledger")

    cell_evidence: dict[tuple[str, str], dict[str, Any]] = {}
    all_missing_keys: set[tuple[str, str, str]] = set()
    expected_scenes = set(manifest.values())
    for cell in sorted(expected_cells):
        successful_ids = set(raw_rows[cell])
        missing_ids = expected_ids - successful_ids
        all_missing_keys.update((cell[0], cell[1], sample) for sample in missing_ids)
        successful_scenes = {manifest[sample] for sample in successful_ids}
        sample_coverage = len(successful_ids) / len(expected_ids)
        scene_coverage = len(successful_scenes) / len(expected_scenes)
        cell_evidence[cell] = {
            "n_expected": len(expected_ids),
            "n_success": len(successful_ids),
            "n_failure": len(missing_ids),
            "sample_coverage": sample_coverage,
            "sample_coverage_pass": (
                sample_coverage >= config["minimum_coverage"]
            ),
            "n_expected_scenes": len(expected_scenes),
            "n_success_scenes": len(successful_scenes),
            "scene_coverage": scene_coverage,
            "scene_coverage_pass": (
                scene_coverage >= config["minimum_scene_coverage"]
            ),
            "missing_sample_ids": sorted(missing_ids),
        }

    ledger_provided = ledger is not None
    ledger_keys = set() if ledger is None else set(ledger["keys"])
    ledger_missing_keys = all_missing_keys - ledger_keys
    ledger_unmatched_keys = ledger_keys - all_missing_keys
    failure_ledger_pass = (
        ledger_provided
        and not ledger_missing_keys
        and not ledger_unmatched_keys
    )

    shared_cells = sorted(
        (method, variant)
        for method in config["ranking_methods"]
        for variant in config["shared_variants"]
    )
    shared_common_ids = set.intersection(
        *(set(raw_rows[cell]) for cell in shared_cells)
    )
    if not shared_common_ids:
        raise ValueError("Shared ranking cells have no common sample IDs")
    shared_common_scenes = {manifest[sample_id] for sample_id in shared_common_ids}
    shared_missing_sets = [
        frozenset(cell_evidence[cell]["missing_sample_ids"]) for cell in shared_cells
    ]
    shared_missing_sets_identical = len(set(shared_missing_sets)) == 1
    sensitivity_symmetry: dict[str, bool] = {}
    for variant, details in sorted(config["variants"].items()):
        if details["scope"] != SENSITIVITY_SCOPE:
            continue
        method = details["applicable_methods"][0]
        candidate_cell = (method, variant)
        reference_cell = (method, config["reference_variant"])
        sensitivity_symmetry[variant] = (
            cell_evidence[candidate_cell]["missing_sample_ids"]
            == cell_evidence[reference_cell]["missing_sample_ids"]
        )

    every_cell_sample_coverage_pass = all(
        evidence["sample_coverage_pass"] for evidence in cell_evidence.values()
    )
    every_cell_scene_coverage_pass = all(
        evidence["scene_coverage_pass"] for evidence in cell_evidence.values()
    )
    all_sensitivity_missing_sets_symmetric = all(sensitivity_symmetry.values())
    completeness_pass = (
        every_cell_sample_coverage_pass
        and every_cell_scene_coverage_pass
        and shared_missing_sets_identical
        and all_sensitivity_missing_sets_symmetric
        and failure_ledger_pass
    )

    analyzer_evidence: list[dict[str, Any]] = []
    analyzer_metrics: set[str] = set()
    for analyzer_path in analyzer_paths:
        evidence = _validate_analyzer_report(
            analyzer_path,
            raw_rows=raw_rows,
            manifest=manifest,
            manifest_path=expected_manifest,
            config=config,
        )
        metric = str(evidence["metric"])
        if metric in analyzer_metrics:
            raise ValueError(f"Duplicate analyzer report for metric {metric}")
        analyzer_metrics.add(metric)
        analyzer_evidence.append(evidence)
    if analyzer_metrics != set(config["metrics"]):
        raise ValueError(
            "Analyzer reports must cover every configured metric exactly once"
        )
    analyzer_evidence.sort(key=lambda row: row["metric"])

    contrast_results: list[dict[str, Any]] = []
    for index, contrast in enumerate(config["primary_contrasts"]):
        method_a = contrast["method_a"]
        method_b = contrast["method_b"]
        reference = contrast["reference_variant"]
        candidate = contrast["candidate_variant"]
        metric = contrast["metric"]
        cells = [
            (method_a, reference),
            (method_b, reference),
            (method_a, candidate),
            (method_b, candidate),
        ]
        # The current analyzer uses one intersection across every shared
        # method/variant cell.  Reuse that exact balanced panel for every
        # primary contrast, including diagnostic PARTIAL runs.
        common_ids = set(shared_common_ids)
        scene_values = _scene_means(
            raw_rows,
            cells=cells,
            sample_ids=common_ids,
            manifest=manifest,
            metric=metric,
        )
        common_scenes = sorted(
            set.intersection(*(set(scene_values[cell]) for cell in cells))
        )
        if not common_scenes:
            raise ValueError(f"Primary contrast {contrast['id']} has no common scenes")
        reference_values = [
            scene_values[(method_a, reference)][scene]
            - scene_values[(method_b, reference)][scene]
            for scene in common_scenes
        ]
        candidate_values = [
            scene_values[(method_a, candidate)][scene]
            - scene_values[(method_b, candidate)][scene]
            for scene in common_scenes
        ]
        did_values = [
            candidate_value - reference_value
            for reference_value, candidate_value in zip(
                reference_values, candidate_values
            )
        ]
        family = config["families"][contrast["family"]]
        adjusted_alpha = family["adjusted_alpha"]
        base_seed = config["seed"] + 100000 + 10 * index
        reference_nominal = bootstrap_mean_ci(
            reference_values,
            iterations=config["bootstrap_iterations"],
            seed=base_seed,
            alpha=0.05,
        )
        candidate_nominal = bootstrap_mean_ci(
            candidate_values,
            iterations=config["bootstrap_iterations"],
            seed=base_seed + 1,
            alpha=0.05,
        )
        did_nominal = bootstrap_mean_ci(
            did_values,
            iterations=config["bootstrap_iterations"],
            seed=base_seed + 2,
            alpha=0.05,
        )
        reference_adjusted = bootstrap_mean_ci(
            reference_values,
            iterations=config["bootstrap_iterations"],
            seed=base_seed,
            alpha=adjusted_alpha,
        )
        candidate_adjusted = bootstrap_mean_ci(
            candidate_values,
            iterations=config["bootstrap_iterations"],
            seed=base_seed + 1,
            alpha=adjusted_alpha,
        )
        did_adjusted = bootstrap_mean_ci(
            did_values,
            iterations=config["bootstrap_iterations"],
            seed=base_seed + 2,
            alpha=adjusted_alpha,
        )
        expected_contrast_scenes = expected_scenes
        contrast_scene_coverage = len(common_scenes) / len(expected_contrast_scenes)
        contrast_completeness = (
            completeness_pass
            and len(common_scenes) >= config["minimum_common_scenes"]
            and contrast_scene_coverage >= config["minimum_scene_coverage"]
        )
        endpoint_signs_opposite = (
            reference_adjusted[0] * candidate_adjusted[0] < 0
        )
        reference_ci_supports = _ci_supports_effect(
            reference_adjusted[0],
            (reference_adjusted[1], reference_adjusted[2]),
        )
        candidate_ci_supports = _ci_supports_effect(
            candidate_adjusted[0],
            (candidate_adjusted[1], candidate_adjusted[2]),
        )
        did_ci_supports = _ci_supports_effect(
            did_adjusted[0], (did_adjusted[1], did_adjusted[2])
        )
        contrast_results.append(
            {
                **contrast,
                "difference_orientation": f"{method_a} - {method_b}",
                "family_contrast_count": family["contrast_count"],
                "family_test_count": family["test_count"],
                "family_alpha": family["alpha"],
                "adjusted_alpha": adjusted_alpha,
                "n_common_samples": len(common_ids),
                "n_common_scenes": len(common_scenes),
                "scene_coverage": contrast_scene_coverage,
                "minimum_common_scenes": config["minimum_common_scenes"],
                "contrast_completeness_pass": contrast_completeness,
                "reference_endpoint": {
                    "effect": reference_nominal[0],
                    "nominal_ci95": [
                        reference_nominal[1],
                        reference_nominal[2],
                    ],
                    "multiplicity_adjusted_ci": [
                        reference_adjusted[1],
                        reference_adjusted[2],
                    ],
                    "sign": _sign(reference_adjusted[0]),
                    "adjusted_ci_excludes_zero_in_effect_direction": (
                        reference_ci_supports
                    ),
                },
                "candidate_endpoint": {
                    "effect": candidate_nominal[0],
                    "nominal_ci95": [
                        candidate_nominal[1],
                        candidate_nominal[2],
                    ],
                    "multiplicity_adjusted_ci": [
                        candidate_adjusted[1],
                        candidate_adjusted[2],
                    ],
                    "sign": _sign(candidate_adjusted[0]),
                    "adjusted_ci_excludes_zero_in_effect_direction": (
                        candidate_ci_supports
                    ),
                },
                "candidate_minus_reference_did": {
                    "effect": did_nominal[0],
                    "nominal_ci95": [did_nominal[1], did_nominal[2]],
                    "multiplicity_adjusted_ci": [
                        did_adjusted[1],
                        did_adjusted[2],
                    ],
                    "sign": _sign(did_adjusted[0]),
                    "adjusted_ci_excludes_zero_in_effect_direction": did_ci_supports,
                },
                "endpoint_point_estimates_have_opposite_signs": (
                    endpoint_signs_opposite
                ),
                "_raw_reversal_rule_pass": (
                    endpoint_signs_opposite
                    and reference_ci_supports
                    and candidate_ci_supports
                    and did_ci_supports
                    and contrast_completeness
                ),
            }
        )

    family_results: dict[str, dict[str, Any]] = {}
    for family_name, family in sorted(config["families"].items()):
        members = [
            result for result in contrast_results if result["family"] == family_name
        ]
        family_results[family_name] = {
            "multiplicity": family["multiplicity"],
            "family_alpha": family["alpha"],
            "family_contrast_count": family["contrast_count"],
            "family_test_count": family["test_count"],
            "tests_per_contrast": 3,
            "adjusted_alpha": family["adjusted_alpha"],
            "member_ids": [member["id"] for member in members],
            "all_members_complete": all(
                member["contrast_completeness_pass"] for member in members
            ),
            "family_rule_pass": (
                completeness_pass
                and len(members) == family["contrast_count"]
                and all(member["contrast_completeness_pass"] for member in members)
            ),
        }

    for result in contrast_results:
        family_rule_pass = family_results[result["family"]]["family_rule_pass"]
        result["family_rule_pass"] = family_rule_pass
        result["supported_reversal"] = (
            bool(result.pop("_raw_reversal_rule_pass")) and family_rule_pass
        )
        margin = result["equivalence_margin"]
        did_ci = tuple(
            result["candidate_minus_reference_did"][
                "multiplicity_adjusted_ci"
            ]
        )
        result["equivalence_tested"] = margin is not None
        result["did_ci_inside_equivalence_margin"] = (
            False if margin is None else _ci_inside_margin(did_ci, margin)
        )
        result["equivalence_supported"] = (
            margin is not None
            and result["did_ci_inside_equivalence_margin"]
            and result["contrast_completeness_pass"]
            and family_rule_pass
        )

    sensitivity_results: list[dict[str, Any]] = []
    sensitivity_index = 0
    for variant, details in sorted(config["variants"].items()):
        if details["scope"] != SENSITIVITY_SCOPE:
            continue
        method = details["applicable_methods"][0]
        reference = config["reference_variant"]
        cells = [(method, reference), (method, variant)]
        common_ids = set(raw_rows[cells[0]]) & set(raw_rows[cells[1]])
        if not common_ids:
            raise ValueError(f"Method-only variant {variant} has no common samples")
        for metric in sorted(config["metrics"]):
            scene_values = _scene_means(
                raw_rows,
                cells=cells,
                sample_ids=common_ids,
                manifest=manifest,
                metric=metric,
            )
            common_scenes = sorted(
                set(scene_values[cells[0]]) & set(scene_values[cells[1]])
            )
            if not common_scenes:
                raise ValueError(f"Method-only variant {variant} has no common scenes")
            values = [
                scene_values[cells[1]][scene] - scene_values[cells[0]][scene]
                for scene in common_scenes
            ]
            effect, low, high = bootstrap_mean_ci(
                values,
                iterations=config["bootstrap_iterations"],
                seed=config["seed"] + 200000 + sensitivity_index,
            )
            sensitivity_index += 1
            sensitivity_results.append(
                {
                    "method": method,
                    "reference_variant": reference,
                    "candidate_variant": variant,
                    "metric": metric,
                    "metric_unit": config["metrics"][metric]["unit"],
                    "candidate_minus_reference": effect,
                    "nominal_ci95": [low, high],
                    "n_common_samples": len(common_ids),
                    "n_common_scenes": len(common_scenes),
                    "missing_sets_symmetric": sensitivity_symmetry[variant],
                    "ranking_eligible": False,
                    "interpretation": "METHOD_ONLY_SENSITIVITY_ONLY",
                }
            )

    any_supported_reversal = any(
        result["supported_reversal"] for result in contrast_results
    )
    no_supported_reversal = completeness_pass and not any_supported_reversal
    every_primary_has_margin = all(
        result["equivalence_margin"] is not None for result in contrast_results
    )
    all_primary_equivalent = all(
        result["equivalence_supported"] for result in contrast_results
    )
    all_primary_endpoint_signs_supported_and_same = all(
        result["reference_endpoint"][
            "adjusted_ci_excludes_zero_in_effect_direction"
        ]
        and result["candidate_endpoint"][
            "adjusted_ci_excludes_zero_in_effect_direction"
        ]
        and result["reference_endpoint"]["sign"]
        == result["candidate_endpoint"]["sign"]
        and result["reference_endpoint"]["sign"] != "zero"
        for result in contrast_results
    )
    all_family_rules_pass = all(
        result["family_rule_pass"] for result in family_results.values()
    )
    ranking_stability_supported = (
        completeness_pass
        and config["primary_contrast_scope_complete"]
        and every_primary_has_margin
        and all_primary_equivalent
        and all_primary_endpoint_signs_supported_and_same
        and all_family_rules_pass
        and not any_supported_reversal
    )
    if not completeness_pass:
        claim_status = "PARTIAL"
    elif any_supported_reversal:
        claim_status = "REVERSAL_SUPPORTED"
    elif ranking_stability_supported:
        claim_status = "RANKING_STABILITY_SUPPORTED"
    else:
        claim_status = "NO_SUPPORTED_REVERSAL"

    cell_rows = {
        f"{method}/{variant}": {
            "scope": config["variants"][variant]["scope"],
            **cell_evidence[(method, variant)],
        }
        for method, variant in sorted(expected_cells)
    }
    failure_records_by_cell: dict[str, int] = {}
    failure_reason_counts: dict[str, int] = {}
    failure_reason_counts_by_cell: dict[str, dict[str, int]] = {}
    if ledger is not None:
        counter: dict[str, int] = defaultdict(int)
        reason_counter: dict[str, int] = defaultdict(int)
        cell_reason_counters: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        for key, record in ledger["records"].items():
            method, variant, _sample_id = key
            cell_name = f"{method}/{variant}"
            counter[cell_name] += 1
            reason = f"{record['stage']}:{record['error_type']}"
            reason_counter[reason] += 1
            cell_reason_counters[cell_name][reason] += 1
        failure_records_by_cell = dict(sorted(counter.items()))
        failure_reason_counts = dict(sorted(reason_counter.items()))
        failure_reason_counts_by_cell = {
            cell: dict(sorted(reasons.items()))
            for cell, reasons in sorted(cell_reason_counters.items())
        }

    validator_path = Path(__file__).resolve()
    return {
        "schema_version": SCHEMA_VERSION,
        "validator": {
            "name": VALIDATOR_NAME,
            "version": VALIDATOR_VERSION,
            "source_sha256": file_sha256(validator_path),
        },
        "status": "validated",
        "inputs": {
            "config_json": str(config_json),
            "config_json_sha256": config_sha,
            "config_sha256_was_predeclared": True,
            "raw_metric_csv": str(input_csv),
            "raw_metric_csv_sha256": input_sha,
            "expected_manifest": str(expected_manifest),
            "expected_manifest_sha256": manifest_sha,
            "failure_ledger": (
                None
                if failure_ledger is None
                else {
                    "path": str(failure_ledger),
                    "sha256": ledger["sha256"],
                }
            ),
            "analyzer_reports": analyzer_evidence,
        },
        "configuration": {
            "experiment_id": config["experiment_id"],
            "study_scope": config["study_scope"],
            "reference_variant": config["reference_variant"],
            "ranking_methods": config["ranking_methods"],
            "metrics": config["metrics"],
            "variants": config["variants"],
            "expected_method_variant_matrix": [
                {"method": method, "variant": variant}
                for method, variant in sorted(expected_cells)
            ],
            "minimum_coverage": config["minimum_coverage"],
            "minimum_scene_coverage": config["minimum_scene_coverage"],
            "minimum_common_scenes": config["minimum_common_scenes"],
            "bootstrap_iterations": config["bootstrap_iterations"],
            "seed": config["seed"],
            "primary_contrast_scope_complete": (
                config["primary_contrast_scope_complete"]
            ),
            "declared_primary_contrast_count": len(contrast_results),
            "expected_exhaustive_primary_contrast_count": (
                config["expected_primary_contrast_count"]
            ),
        },
        "denominator_and_completeness": {
            "cells": cell_rows,
            "every_cell_sample_coverage_pass": every_cell_sample_coverage_pass,
            "every_cell_scene_coverage_pass": every_cell_scene_coverage_pass,
            "shared_ranking_missing_sets_identical": (
                shared_missing_sets_identical
            ),
            "method_only_vs_reference_missing_sets_identical": (
                sensitivity_symmetry
            ),
            "all_method_only_missing_sets_symmetric": (
                all_sensitivity_missing_sets_symmetric
            ),
            "shared_balanced_panel": {
                "n_samples": len(shared_common_ids),
                "n_scenes": len(shared_common_scenes),
                "sample_ids": sorted(shared_common_ids),
                "scenes": sorted(shared_common_scenes),
            },
            "failure_ledger_provided": ledger_provided,
            "failure_ledger_record_count": len(ledger_keys),
            "failure_records_by_cell": failure_records_by_cell,
            "failure_reason_counts": failure_reason_counts,
            "failure_reason_counts_by_cell": failure_reason_counts_by_cell,
            "missing_failure_ledger_keys": [
                {"method": method, "variant": variant, "sample_id": sample_id}
                for method, variant, sample_id in sorted(ledger_missing_keys)
            ],
            "unmatched_failure_ledger_keys": [
                {"method": method, "variant": variant, "sample_id": sample_id}
                for method, variant, sample_id in sorted(ledger_unmatched_keys)
            ],
            "failure_ledger_pass": failure_ledger_pass,
            "completeness_pass": completeness_pass,
        },
        "multiplicity_families": family_results,
        "primary_ranking_contrasts": contrast_results,
        "method_only_sensitivity": sensitivity_results,
        "decision_flags": {
            "evaluator_grid_only": (
                config["study_scope"] == EVALUATOR_GRID_STUDY_SCOPE
            ),
            "method_input_resolution_tested": (
                config["study_scope"] == METHOD_LEVEL_STUDY_SCOPE
            ),
            "completeness_pass": completeness_pass,
            "any_supported_reversal": any_supported_reversal,
            "no_supported_reversal": no_supported_reversal,
            "every_primary_contrast_has_equivalence_margin": (
                every_primary_has_margin
            ),
            "all_primary_contrasts_equivalent": all_primary_equivalent,
            "all_primary_endpoint_signs_supported_and_same": (
                all_primary_endpoint_signs_supported_and_same
            ),
            "all_family_rules_pass": all_family_rules_pass,
            "primary_contrast_scope_complete": (
                config["primary_contrast_scope_complete"]
            ),
            "ranking_stability_supported": ranking_stability_supported,
        },
        "claim": {
            "status": claim_status,
            "supported_reversal": any_supported_reversal,
            "no_supported_reversal": no_supported_reversal,
            "ranking_stability_supported": ranking_stability_supported,
            "boundary": (
                (
                    "This Stage A decision characterizes only evaluator-grid "
                    "sensitivity when the same frozen prediction artifacts are "
                    "re-scored at 416x240, 624x360, and 832x480. It does not test "
                    "method input resolution, inference preprocessing, latent "
                    "resolution, or native-output generation. "
                )
                if config["study_scope"] == EVALUATOR_GRID_STUDY_SCOPE
                else (
                    "Ranking decisions apply only to the predeclared shared "
                    "variants, methods, metrics, and common scene-cluster panel. "
                    "Method-only variants are sensitivity analyses and cannot "
                    "support a ranking claim. "
                )
            )
            + (
                "Without a predeclared metric-unit equivalence margin, absence "
                "of a supported reversal is not ranking stability."
            ),
        },
        "evaluator_grid_provenance": evaluator_grid_provenance,
    }


def _write_json(path: Path, value: dict[str, object]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return file_sha256(path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the frozen EXP-RES-METHOD-01 decision contract."
    )
    parser.add_argument(
        "--analyzer-json",
        type=Path,
        action="append",
        required=True,
        help="Repeat once per configured metric.",
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--failure-ledger", type=Path)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument(
        "--expected-config-sha256",
        required=True,
        help="SHA-256 frozen before inspecting model outputs.",
    )
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--expected-failure-sha256")
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = validate_resolution_decision(
        args.analyzer_json,
        args.input_csv,
        args.expected_manifest,
        args.config_json,
        expected_config_sha256=args.expected_config_sha256,
        failure_ledger=args.failure_ledger,
        expected_input_sha256=args.expected_input_sha256,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_failure_sha256=args.expected_failure_sha256,
    )
    output_sha = _write_json(args.output_json.resolve(), result)
    print(
        f"Wrote {args.output_json.resolve()} "
        f"(schema {SCHEMA_VERSION}; SHA-256 {output_sha})"
    )


if __name__ == "__main__":
    main()
