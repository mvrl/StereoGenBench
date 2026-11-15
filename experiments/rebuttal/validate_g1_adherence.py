"""Fail-closed validator for the frozen G1 adherence/sensitivity experiment.

The validator consumes only an expected sample manifest, a tidy metric CSV, a
predeclared perturbation JSON, and an optional unified failure ledger.  It does
not import or call a StereoSpace inference wrapper.

Structural, schema, hash, or configuration mismatches raise ``ValueError`` and
produce no output.  Missing or asymmetric execution evidence is instead
reported as ``PARTIAL`` with every positive decision forced false.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from analysis_core import bootstrap_mean_ci, file_sha256, mean


SCHEMA_VERSION = "stereogenbench-g1-adherence-decision-v3"
VALIDATOR_VERSION = "1.2.0"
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
PERTURBATION_CONFIG_KEYS = {
    "schema_version",
    "conditions",
    "main_controls",
    "product_condition",
    "direction_agreement_threshold",
    "multiplicity",
    "equivalence_margin",
    "family_alpha",
    "metric",
    "higher_is_better",
    "perturbations",
}
MANIFEST_REQUIRED_COLUMNS = {"sample_id", "scene_label"}
METRIC_REQUIRED_COLUMNS = {"condition", "sample_id"}
FAILURE_REQUIRED_COLUMNS = {
    "condition",
    "sample_id",
    "stage",
    "error_type",
    "error",
}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _require_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _require_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _numbers_match(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)


def _require_exact_keys(
    value: dict[str, Any],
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


def _validate_identity_transform(value: object, label: str) -> None:
    transform = _require_mapping(value, label)
    _require_exact_keys(transform, {"operation"}, label)
    if transform["operation"] != "identity":
        raise ValueError(f"{label} operation must be 'identity'")


def _validate_scale_transform(
    value: object,
    label: str,
    *,
    expected_factor: float | None = None,
    require_nonidentity: bool = False,
) -> float:
    transform = _require_mapping(value, label)
    _require_exact_keys(transform, {"operation", "factor"}, label)
    if transform["operation"] != "scale":
        raise ValueError(f"{label} operation must be 'scale'")
    factor = _require_number(transform["factor"], f"{label} factor")
    if factor <= 0.0:
        raise ValueError(f"{label} factor must be positive")
    if expected_factor is not None and not _numbers_match(
        factor, expected_factor
    ):
        raise ValueError(f"{label} factor must equal {expected_factor}")
    if require_nonidentity and _numbers_match(factor, 1.0):
        raise ValueError(f"{label} factor must differ from 1.0")
    return factor


def _validate_perturbation_semantics(value: object) -> dict[str, Any]:
    perturbations = _require_mapping(value, "perturbation config perturbations")
    _require_exact_keys(
        perturbations,
        set(CONDITIONS),
        "perturbation config perturbations",
    )

    for condition in ("correct", "half_b", "double_b", "wrong_fx"):
        condition_config = _require_mapping(
            perturbations[condition],
            f"perturbation config perturbations.{condition}",
        )
        _require_exact_keys(
            condition_config,
            {"baseline", "fx"},
            f"perturbation config perturbations.{condition}",
        )

    correct = perturbations["correct"]
    _validate_identity_transform(
        correct["baseline"], "perturbations.correct.baseline"
    )
    _validate_identity_transform(correct["fx"], "perturbations.correct.fx")

    half_b = perturbations["half_b"]
    _validate_scale_transform(
        half_b["baseline"],
        "perturbations.half_b.baseline",
        expected_factor=0.5,
    )
    _validate_identity_transform(half_b["fx"], "perturbations.half_b.fx")

    double_b = perturbations["double_b"]
    _validate_scale_transform(
        double_b["baseline"],
        "perturbations.double_b.baseline",
        expected_factor=2.0,
    )
    _validate_identity_transform(
        double_b["fx"], "perturbations.double_b.fx"
    )

    shuffled_b = _require_mapping(
        perturbations["shuffled_b"],
        "perturbation config perturbations.shuffled_b",
    )
    _require_exact_keys(
        shuffled_b,
        {"baseline", "fx"},
        "perturbation config perturbations.shuffled_b",
    )
    shuffled_baseline = _require_mapping(
        shuffled_b["baseline"], "perturbations.shuffled_b.baseline"
    )
    _require_exact_keys(
        shuffled_baseline,
        {"operation", "seed", "scope", "derangement"},
        "perturbations.shuffled_b.baseline",
    )
    if shuffled_baseline["operation"] != "shuffle_across_samples":
        raise ValueError(
            "perturbations.shuffled_b.baseline operation must be "
            "'shuffle_across_samples'"
        )
    shuffle_seed = shuffled_baseline["seed"]
    if isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, int):
        raise ValueError("perturbations.shuffled_b.baseline seed must be integer")
    if shuffled_baseline["scope"] != "expected_manifest":
        raise ValueError(
            "perturbations.shuffled_b.baseline scope must be "
            "'expected_manifest'"
        )
    if shuffled_baseline["derangement"] is not True:
        raise ValueError(
            "perturbations.shuffled_b.baseline derangement must be true"
        )
    _validate_identity_transform(
        shuffled_b["fx"], "perturbations.shuffled_b.fx"
    )

    wrong_fx = perturbations["wrong_fx"]
    _validate_identity_transform(
        wrong_fx["baseline"], "perturbations.wrong_fx.baseline"
    )
    _validate_scale_transform(
        wrong_fx["fx"],
        "perturbations.wrong_fx.fx",
        require_nonidentity=True,
    )

    product_matched = _require_mapping(
        perturbations[PRODUCT_CONDITION],
        f"perturbation config perturbations.{PRODUCT_CONDITION}",
    )
    _require_exact_keys(
        product_matched,
        {"baseline", "fx", "constraint"},
        f"perturbation config perturbations.{PRODUCT_CONDITION}",
    )
    product_b_factor = _validate_scale_transform(
        product_matched["baseline"],
        "perturbations.product_matched.baseline",
        require_nonidentity=True,
    )
    product_fx_factor = _validate_scale_transform(
        product_matched["fx"],
        "perturbations.product_matched.fx",
        require_nonidentity=True,
    )
    if product_matched["constraint"] != "preserve_b_times_fx":
        raise ValueError(
            "perturbations.product_matched constraint must be "
            "'preserve_b_times_fx'"
        )
    if not _numbers_match(product_b_factor * product_fx_factor, 1.0):
        raise ValueError(
            "product_matched baseline and fx scale factors must multiply to 1"
        )
    return perturbations


def _checked_hash(
    path: Path,
    *,
    label: str,
    expected_sha256: str | None,
) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"{label} does not exist or is not a file: {path}")
    actual = file_sha256(path)
    if expected_sha256 is not None:
        if SHA256_RE.fullmatch(expected_sha256) is None:
            raise ValueError(f"Expected {label} SHA-256 must contain 64 hex digits")
        if actual != expected_sha256.lower():
            raise ValueError(
                f"{label} SHA-256 mismatch: expected "
                f"{expected_sha256.lower()}, observed {actual}"
            )
    return {
        "path": str(path.resolve()),
        "sha256": actual,
        "expected_sha256_supplied": expected_sha256 is not None,
        "hash_check_pass": True,
    }


def _load_manifest(path: Path) -> dict[str, str]:
    samples: dict[str, str] = {}
    try:
        stream = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as error:
        raise ValueError(f"Could not read expected manifest: {path}") from error
    with stream:
        reader = csv.DictReader(stream)
        missing = MANIFEST_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Expected manifest is missing columns: {sorted(missing)}"
            )
        for row_number, row in enumerate(reader, start=2):
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if not sample_id or not scene:
                raise ValueError(
                    "Expected manifest has an empty sample_id/scene_label "
                    f"at row {row_number}"
                )
            if sample_id in samples:
                raise ValueError(
                    f"Duplicate sample_id in expected manifest: {sample_id}"
                )
            samples[sample_id] = scene
    if not samples:
        raise ValueError("Expected manifest contains no samples")
    return samples


def _load_metric_rows(
    path: Path,
    *,
    metric: str,
    expected_ids: set[str],
) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, float]] = {condition: {} for condition in CONDITIONS}
    try:
        stream = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as error:
        raise ValueError(f"Could not read metric CSV: {path}") from error
    with stream:
        reader = csv.DictReader(stream)
        missing = (METRIC_REQUIRED_COLUMNS | {metric}) - set(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(f"Metric CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            condition = row["condition"].strip()
            sample_id = row["sample_id"].strip()
            if condition not in CONDITIONS:
                raise ValueError(
                    f"Unknown condition in metric CSV row {row_number}: "
                    f"{condition!r}"
                )
            if not sample_id:
                raise ValueError(
                    f"Empty sample_id in metric CSV row {row_number}"
                )
            if sample_id not in expected_ids:
                raise ValueError(
                    f"Unexpected sample_id in metric CSV row {row_number}: "
                    f"{sample_id}"
                )
            if sample_id in values[condition]:
                raise ValueError(
                    "Duplicate condition/sample_id in metric CSV: "
                    f"{condition}/{sample_id}"
                )
            try:
                metric_value = float(row[metric])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid {metric} in metric CSV row {row_number}"
                ) from error
            if not math.isfinite(metric_value):
                raise ValueError(
                    f"Non-finite {metric} in metric CSV row {row_number}"
                )
            values[condition][sample_id] = metric_value
    if not any(values.values()):
        raise ValueError("Metric CSV contains no successful rows")
    return values


def _load_failure_ledger(
    path: Path,
    *,
    expected_ids: set[str],
    successes: dict[str, dict[str, float]],
) -> tuple[dict[str, set[str]], dict[str, dict[str, int]]]:
    failures = {condition: set() for condition in CONDITIONS}
    reasons: dict[str, Counter[str]] = {
        condition: Counter() for condition in CONDITIONS
    }
    try:
        stream = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as error:
        raise ValueError(f"Could not read failure CSV: {path}") from error
    with stream:
        reader = csv.DictReader(stream)
        missing = FAILURE_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Failure CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            condition = row["condition"].strip()
            sample_id = row["sample_id"].strip()
            stage = row["stage"].strip()
            error_type = row["error_type"].strip()
            error_text = row["error"].strip()
            if condition not in CONDITIONS:
                raise ValueError(
                    f"Unknown condition in failure CSV row {row_number}: "
                    f"{condition!r}"
                )
            if not sample_id:
                raise ValueError(
                    f"Empty sample_id in failure CSV row {row_number}"
                )
            if sample_id not in expected_ids:
                raise ValueError(
                    f"Unexpected sample_id in failure CSV row {row_number}: "
                    f"{sample_id}"
                )
            if not stage or not error_type or not error_text:
                raise ValueError(
                    "Failure ledger requires non-empty stage/error_type/error "
                    f"at row {row_number}"
                )
            if sample_id in failures[condition]:
                raise ValueError(
                    "Duplicate condition/sample_id in failure CSV: "
                    f"{condition}/{sample_id}"
                )
            if sample_id in successes[condition]:
                raise ValueError(
                    "Condition/sample appears in both metric and failure CSV: "
                    f"{condition}/{sample_id}"
                )
            failures[condition].add(sample_id)
            reasons[condition][f"{stage}:{error_type}"] += 1
    return failures, {
        condition: dict(sorted(counter.items()))
        for condition, counter in reasons.items()
    }


def _load_and_validate_perturbation_config(
    path: Path,
    *,
    direction_agreement_threshold: float,
    multiplicity: str,
    equivalence_margin: float | None,
    family_alpha: float,
    metric: str,
    higher_is_better: bool,
) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read valid perturbation JSON from {path}"
        ) from error
    config = _require_mapping(value, "perturbation config root")
    _require_exact_keys(
        config,
        PERTURBATION_CONFIG_KEYS,
        "perturbation config root",
    )

    if config["schema_version"] != PERTURBATION_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            "perturbation config schema_version must exactly equal "
            f"{PERTURBATION_CONFIG_SCHEMA_VERSION!r}"
        )

    declared_conditions = config["conditions"]
    if not isinstance(declared_conditions, list) or any(
        not isinstance(item, str) for item in declared_conditions
    ):
        raise ValueError("perturbation config conditions must be a string array")
    if tuple(declared_conditions) != CONDITIONS:
        raise ValueError(
            "perturbation config conditions must exactly equal "
            f"{list(CONDITIONS)} in that order"
        )

    declared_threshold = _require_number(
        config["direction_agreement_threshold"],
        "perturbation config direction_agreement_threshold",
    )
    if not _numbers_match(
        declared_threshold, direction_agreement_threshold
    ):
        raise ValueError(
            "direction_agreement_threshold disagrees between perturbation "
            "config and CLI"
        )

    declared_multiplicity = config["multiplicity"]
    if not isinstance(declared_multiplicity, str):
        raise ValueError("perturbation config multiplicity must be a string")
    if declared_multiplicity != multiplicity:
        raise ValueError(
            "multiplicity disagrees between perturbation config and CLI"
        )
    if multiplicity != "bonferroni":
        raise ValueError(
            "validator v1 supports only the predeclared bonferroni rule"
        )

    if "equivalence_margin" not in config:
        raise ValueError(
            "perturbation config must declare equivalence_margin (number or null)"
        )
    declared_margin_value = config["equivalence_margin"]
    if declared_margin_value is None:
        declared_margin = None
    else:
        declared_margin = _require_number(
            declared_margin_value,
            "perturbation config equivalence_margin",
        )
    if (declared_margin is None) != (equivalence_margin is None):
        raise ValueError(
            "equivalence_margin disagrees between perturbation config and CLI"
        )
    if (
        declared_margin is not None
        and equivalence_margin is not None
        and not _numbers_match(declared_margin, equivalence_margin)
    ):
        raise ValueError(
            "equivalence_margin disagrees between perturbation config and CLI"
        )

    declared_family_alpha = _require_number(
        config["family_alpha"],
        "perturbation config family_alpha",
    )
    if not _numbers_match(declared_family_alpha, family_alpha):
        raise ValueError(
            "family_alpha disagrees between perturbation config and CLI"
        )
    if config["metric"] != metric:
        raise ValueError("metric disagrees between perturbation config and CLI")
    if not isinstance(config["higher_is_better"], bool):
        raise ValueError(
            "perturbation config higher_is_better must be boolean"
        )
    if config["higher_is_better"] is not higher_is_better:
        raise ValueError(
            "higher_is_better disagrees between perturbation config and CLI"
        )
    if config["main_controls"] != list(MAIN_CONTROLS):
        raise ValueError(
            "perturbation config main_controls must exactly equal "
            f"{list(MAIN_CONTROLS)}"
        )
    if config["product_condition"] != PRODUCT_CONDITION:
        raise ValueError(
            f"perturbation config product_condition must be "
            f"{PRODUCT_CONDITION!r}"
        )
    _validate_perturbation_semantics(config["perturbations"])
    return config


def _scene_means(
    values: dict[str, float],
    *,
    common_ids: set[str],
    manifest: dict[str, str],
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for sample_id in sorted(common_ids):
        grouped[manifest[sample_id]].append(values[sample_id])
    return {
        scene: mean(grouped[scene])
        for scene in sorted(grouped)
    }


def _main_effect_summary(
    correct_scene_values: dict[str, float],
    control_scene_values: dict[str, float],
    *,
    higher_is_better: bool,
    direction_agreement_threshold: float,
    bootstrap_iterations: int,
    seed: int,
    nominal_alpha: float,
    ci_alpha: float,
) -> dict[str, object]:
    scenes = sorted(set(correct_scene_values) & set(control_scene_values))
    if len(scenes) < 2:
        return {
            "available": False,
            "n_paired_scenes": len(scenes),
            "effect_correct_minus_control": None,
            "effect_correct_minus_control_ci": None,
            "effect_correct_minus_control_ci_95": None,
            "favorable_effect": None,
            "favorable_effect_ci": None,
            "favorable_effect_ci_95": None,
            "direction_agreement_count": None,
            "direction_agreement_rate": None,
            "direction_agreement_pass": False,
            "adjusted_ci_pass": False,
            "statistical_pass": False,
        }

    raw_effects = [
        correct_scene_values[scene] - control_scene_values[scene]
        for scene in scenes
    ]
    raw_mean, nominal_raw_low, nominal_raw_high = bootstrap_mean_ci(
        raw_effects,
        iterations=bootstrap_iterations,
        seed=seed,
        alpha=nominal_alpha,
    )
    _, raw_low, raw_high = bootstrap_mean_ci(
        raw_effects,
        iterations=bootstrap_iterations,
        seed=seed,
        alpha=ci_alpha,
    )
    if higher_is_better:
        favorable_effects = raw_effects
        favorable_mean = raw_mean
        favorable_low = raw_low
        favorable_high = raw_high
        nominal_favorable_low = nominal_raw_low
        nominal_favorable_high = nominal_raw_high
        expected_raw_sign = "positive"
    else:
        favorable_effects = [-value for value in raw_effects]
        favorable_mean = -raw_mean
        favorable_low = -raw_high
        favorable_high = -raw_low
        nominal_favorable_low = -nominal_raw_high
        nominal_favorable_high = -nominal_raw_low
        expected_raw_sign = "negative"
    agreement_count = sum(value > 0.0 for value in favorable_effects)
    agreement_rate = agreement_count / len(favorable_effects)
    direction_pass = agreement_rate >= direction_agreement_threshold
    adjusted_ci_pass = favorable_low > 0.0
    return {
        "available": True,
        "n_paired_scenes": len(scenes),
        "expected_correct_minus_control_sign": expected_raw_sign,
        "effect_correct_minus_control": raw_mean,
        "effect_correct_minus_control_ci": [raw_low, raw_high],
        "effect_correct_minus_control_ci_95": [
            nominal_raw_low,
            nominal_raw_high,
        ],
        "favorable_effect": favorable_mean,
        "favorable_effect_ci": [favorable_low, favorable_high],
        "favorable_effect_ci_95": [
            nominal_favorable_low,
            nominal_favorable_high,
        ],
        "direction_agreement_count": agreement_count,
        "direction_agreement_rate": agreement_rate,
        "direction_agreement_pass": direction_pass,
        "adjusted_ci_pass": adjusted_ci_pass,
        "statistical_pass": direction_pass and adjusted_ci_pass,
    }


def _product_equivalence_summary(
    correct_scene_values: dict[str, float],
    product_scene_values: dict[str, float],
    *,
    equivalence_margin: float | None,
    bootstrap_iterations: int,
    seed: int,
    alpha: float,
) -> dict[str, object]:
    scenes = sorted(set(correct_scene_values) & set(product_scene_values))
    base: dict[str, object] = {
        "available": len(scenes) >= 2,
        "n_paired_scenes": len(scenes),
        "effect_correct_minus_product_matched": None,
        "effect_correct_minus_product_matched_ci": None,
        "ci_alpha": alpha,
        "confidence_level": 1.0 - alpha,
        "equivalence_margin": equivalence_margin,
        "equivalence_interval": (
            None
            if equivalence_margin is None
            else [-equivalence_margin, equivalence_margin]
        ),
        "ci_within_equivalence_interval": False,
        "statistical_equivalence_pass": False,
    }
    if len(scenes) < 2:
        base["reason"] = "fewer than two paired scenes"
        return base

    effects = [
        correct_scene_values[scene] - product_scene_values[scene]
        for scene in scenes
    ]
    effect, low, high = bootstrap_mean_ci(
        effects,
        iterations=bootstrap_iterations,
        seed=seed,
        alpha=alpha,
    )
    base["effect_correct_minus_product_matched"] = effect
    base["effect_correct_minus_product_matched_ci"] = [low, high]
    if equivalence_margin is None:
        base["reason"] = (
            "no positive predeclared equivalence margin; equivalence is not "
            "claimable"
        )
        return base
    within = low >= -equivalence_margin and high <= equivalence_margin
    base["ci_within_equivalence_interval"] = within
    base["statistical_equivalence_pass"] = within
    if not within:
        base["reason"] = (
            "paired confidence interval is not fully contained in the "
            "predeclared equivalence interval"
        )
    return base


def validate_g1_adherence(
    expected_manifest_path: Path,
    input_csv_path: Path,
    perturbation_config_path: Path,
    *,
    metric: str,
    higher_is_better: bool = True,
    failure_csv_path: Path | None = None,
    direction_agreement_threshold: float = 0.8,
    multiplicity: str = "bonferroni",
    equivalence_margin: float | None = None,
    minimum_coverage: float = 0.95,
    minimum_common_scenes: int = 2,
    family_alpha: float = 0.05,
    bootstrap_iterations: int = 5000,
    seed: int = 20260724,
    expected_manifest_sha256: str | None = None,
    expected_input_sha256: str | None = None,
    expected_failure_sha256: str | None = None,
    expected_perturbation_config_sha256: str | None = None,
    allow_unfrozen_perturbation_config: bool = False,
) -> dict[str, object]:
    """Validate a complete G1 run and return a deterministic JSON-ready object."""

    expected_manifest_path = Path(expected_manifest_path)
    input_csv_path = Path(input_csv_path)
    perturbation_config_path = Path(perturbation_config_path)
    if failure_csv_path is not None:
        failure_csv_path = Path(failure_csv_path)

    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("metric must be a non-empty string")
    metric = metric.strip()
    if not 0.0 <= direction_agreement_threshold <= 1.0:
        raise ValueError("direction_agreement_threshold must be in [0, 1]")
    if not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be in (0, 1]")
    if minimum_common_scenes < 2:
        raise ValueError("minimum_common_scenes must be at least 2")
    if not 0.0 < family_alpha < 1.0:
        raise ValueError("family_alpha must be in (0, 1)")
    if not _numbers_match(family_alpha, 0.05):
        raise ValueError(
            "validator v1.2 requires family_alpha=0.05 so the main gate uses "
            "Bonferroni alpha=0.05/4 and product equivalence uses a 95% CI"
        )
    if (
        isinstance(bootstrap_iterations, bool)
        or not isinstance(bootstrap_iterations, int)
        or bootstrap_iterations <= 0
    ):
        raise ValueError("bootstrap_iterations must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if equivalence_margin is not None:
        if not math.isfinite(equivalence_margin) or equivalence_margin <= 0.0:
            raise ValueError("equivalence_margin must be positive and finite")
    if expected_failure_sha256 is not None and failure_csv_path is None:
        raise ValueError(
            "expected_failure_sha256 requires a failure_csv_path"
        )
    if not isinstance(allow_unfrozen_perturbation_config, bool):
        raise ValueError(
            "allow_unfrozen_perturbation_config must be boolean"
        )
    config_hash_frozen = expected_perturbation_config_sha256 is not None
    if not config_hash_frozen and not allow_unfrozen_perturbation_config:
        raise ValueError(
            "expected_perturbation_config_sha256 is required for a frozen "
            "G1 validation; set allow_unfrozen_perturbation_config=True only "
            "for a fail-closed diagnostic report"
        )

    provenance: dict[str, object] = {
        "expected_manifest": _checked_hash(
            expected_manifest_path,
            label="expected manifest",
            expected_sha256=expected_manifest_sha256,
        ),
        "metric_csv": _checked_hash(
            input_csv_path,
            label="metric CSV",
            expected_sha256=expected_input_sha256,
        ),
        "perturbation_config": _checked_hash(
            perturbation_config_path,
            label="perturbation config",
            expected_sha256=expected_perturbation_config_sha256,
        ),
        "failure_csv": None,
    }
    if failure_csv_path is not None:
        provenance["failure_csv"] = _checked_hash(
            failure_csv_path,
            label="failure CSV",
            expected_sha256=expected_failure_sha256,
        )

    perturbation_config = _load_and_validate_perturbation_config(
        perturbation_config_path,
        direction_agreement_threshold=direction_agreement_threshold,
        multiplicity=multiplicity,
        equivalence_margin=equivalence_margin,
        family_alpha=family_alpha,
        metric=metric,
        higher_is_better=higher_is_better,
    )
    manifest = _load_manifest(expected_manifest_path)
    expected_ids = set(manifest)
    metric_values = _load_metric_rows(
        input_csv_path,
        metric=metric,
        expected_ids=expected_ids,
    )

    failure_reasons: dict[str, dict[str, int]] = {
        condition: {} for condition in CONDITIONS
    }
    if failure_csv_path is None:
        failure_ids: dict[str, set[str]] | None = None
    else:
        failure_ids, failure_reasons = _load_failure_ledger(
            failure_csv_path,
            expected_ids=expected_ids,
            successes=metric_values,
        )

    expected_scenes = set(manifest.values())
    condition_summaries: dict[str, object] = {}
    missing_sets: dict[str, set[str]] = {}
    all_coverage_pass = True
    all_scene_coverage_pass = True
    ledger_pass = failure_ids is not None
    for condition in CONDITIONS:
        success_ids = set(metric_values[condition])
        missing = expected_ids - success_ids
        missing_sets[condition] = missing
        success_scenes = {manifest[sample_id] for sample_id in success_ids}
        coverage = len(success_ids) / len(expected_ids)
        scene_coverage = len(success_scenes) / len(expected_scenes)
        coverage_pass = coverage >= minimum_coverage
        scene_coverage_pass = scene_coverage >= minimum_coverage
        all_coverage_pass = all_coverage_pass and coverage_pass
        all_scene_coverage_pass = (
            all_scene_coverage_pass and scene_coverage_pass
        )
        recorded_failures = (
            set() if failure_ids is None else failure_ids[condition]
        )
        condition_ledger_pass = (
            failure_ids is not None and recorded_failures == missing
        )
        ledger_pass = ledger_pass and condition_ledger_pass
        condition_summaries[condition] = {
            "n_expected": len(expected_ids),
            "n_success": len(success_ids),
            "n_failure": len(recorded_failures),
            "n_failure_recorded": len(recorded_failures),
            "n_missing": len(missing),
            "coverage": coverage,
            "coverage_pass": coverage_pass,
            "missing_sample_ids": sorted(missing),
            "recorded_failure_sample_ids": sorted(recorded_failures),
            "failure_reason_counts": failure_reasons[condition],
            "failure_ledger_matches_missing": condition_ledger_pass,
            "n_expected_scenes": len(expected_scenes),
            "n_success_scenes": len(success_scenes),
            "scene_coverage": scene_coverage,
            "scene_coverage_pass": scene_coverage_pass,
        }

    first_missing = missing_sets[CONDITIONS[0]]
    symmetric_missing_sets = all(
        missing_sets[condition] == first_missing for condition in CONDITIONS[1:]
    )
    common_ids = set.intersection(
        *(set(metric_values[condition]) for condition in CONDITIONS)
    )
    common_scenes = {manifest[sample_id] for sample_id in common_ids}
    common_scene_pass = len(common_scenes) >= minimum_common_scenes

    partial_reasons: list[str] = []
    if not config_hash_frozen:
        partial_reasons.append(
            "pre-frozen perturbation-config SHA-256 not supplied"
        )
    if failure_ids is None:
        partial_reasons.append("unified failure ledger not supplied")
    elif not ledger_pass:
        partial_reasons.append(
            "failure ledger does not exactly account for every missing "
            "condition/sample"
        )
    if not symmetric_missing_sets:
        partial_reasons.append("missing sample sets differ across conditions")
    if not all_coverage_pass:
        partial_reasons.append(
            "at least one condition is below minimum sample coverage"
        )
    if not all_scene_coverage_pass:
        partial_reasons.append(
            "at least one condition is below minimum scene coverage"
        )
    if not common_scene_pass:
        partial_reasons.append(
            "common panel has fewer than the required paired scenes"
        )
    completeness_pass = (
        config_hash_frozen
        and ledger_pass
        and symmetric_missing_sets
        and all_coverage_pass
        and all_scene_coverage_pass
        and common_scene_pass
    )

    scene_values = {
        condition: _scene_means(
            metric_values[condition],
            common_ids=common_ids,
            manifest=manifest,
        )
        for condition in CONDITIONS
    }
    per_comparison_alpha = family_alpha / len(MAIN_CONTROLS)
    main_effects: dict[str, object] = {}
    for index, control in enumerate(MAIN_CONTROLS):
        summary = _main_effect_summary(
            scene_values["correct"],
            scene_values[control],
            higher_is_better=higher_is_better,
            direction_agreement_threshold=direction_agreement_threshold,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed + 1009 * index,
            nominal_alpha=family_alpha,
            ci_alpha=per_comparison_alpha,
        )
        summary["control_condition"] = control
        summary["nominal_ci_alpha"] = family_alpha
        summary["nominal_confidence_level"] = 1.0 - family_alpha
        summary["ci_alpha"] = per_comparison_alpha
        summary["confidence_level"] = 1.0 - per_comparison_alpha
        summary["multiplicity_method"] = multiplicity
        summary["gate_pass"] = bool(
            completeness_pass and summary["statistical_pass"]
        )
        main_effects[control] = summary

    main_statistical_pass = all(
        bool(main_effects[control]["statistical_pass"])
        for control in MAIN_CONTROLS
    )
    main_gate_pass = completeness_pass and main_statistical_pass

    product = _product_equivalence_summary(
        scene_values["correct"],
        scene_values[PRODUCT_CONDITION],
        equivalence_margin=equivalence_margin,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed + 4001,
        alpha=family_alpha,
    )
    product_equivalence_pass = bool(
        completeness_pass and product["statistical_equivalence_pass"]
    )
    product["equivalence_gate_pass"] = product_equivalence_pass
    product["included_in_main_adherence_gate"] = False
    specificity_claim_supported = (
        main_gate_pass and product_equivalence_pass
    )
    product["bfx_specificity_claim_supported"] = specificity_claim_supported

    if not completeness_pass:
        main_adherence_status = "PARTIAL"
    elif main_gate_pass:
        main_adherence_status = "VERIFIED_POSITIVE"
    else:
        main_adherence_status = "VALID_NEGATIVE"

    if equivalence_margin is None:
        product_equivalence_status = "NOT_TESTED"
        bfx_specificity_status = "NOT_CLAIMABLE"
    elif not completeness_pass:
        product_equivalence_status = "PARTIAL"
        bfx_specificity_status = "PARTIAL"
    else:
        product_equivalence_status = (
            "VERIFIED_POSITIVE"
            if product_equivalence_pass
            else "VALID_NEGATIVE"
        )
        bfx_specificity_status = (
            "VERIFIED_POSITIVE"
            if specificity_claim_supported
            else "VALID_NEGATIVE"
        )
    product["status"] = product_equivalence_status
    product["bfx_specificity_status"] = bfx_specificity_status

    validator_path = Path(__file__).resolve()
    config_schema_version = perturbation_config["schema_version"]

    return {
        "schema_version": SCHEMA_VERSION,
        "validator": {
            "name": validator_path.name,
            "version": VALIDATOR_VERSION,
            "output_schema_version": SCHEMA_VERSION,
            "source_sha256": file_sha256(validator_path),
        },
        "provenance": provenance,
        "perturbation_config": {
            "schema_version": config_schema_version,
            "conditions": list(CONDITIONS),
            "main_controls": list(MAIN_CONTROLS),
            "product_condition": PRODUCT_CONDITION,
            "semantics": perturbation_config["perturbations"],
            "sha256": provenance["perturbation_config"]["sha256"],
            "frozen_sha256_verified": config_hash_frozen,
            "critical_parameters_cross_checked": True,
        },
        "configuration": {
            "metric": metric,
            "higher_is_better": higher_is_better,
            "metric_direction": (
                "higher_is_better" if higher_is_better else "lower_is_better"
            ),
            "direction_agreement_threshold": direction_agreement_threshold,
            "minimum_coverage": minimum_coverage,
            "minimum_common_scenes": minimum_common_scenes,
            "family_alpha": family_alpha,
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
            "equivalence_margin": equivalence_margin,
            "allow_unfrozen_perturbation_config": (
                allow_unfrozen_perturbation_config
            ),
        },
        "multiplicity": {
            "method": multiplicity,
            "family": (
                "correct versus each of half_b, double_b, shuffled_b, "
                "wrong_fx"
            ),
            "family_size": len(MAIN_CONTROLS),
            "family_alpha": family_alpha,
            "per_comparison_alpha": per_comparison_alpha,
            "adjusted_confidence_level": 1.0 - per_comparison_alpha,
            "decision_rule": (
                "every Bonferroni-adjusted paired scene-bootstrap CI must "
                "exclude zero in the predeclared favorable direction"
            ),
        },
        "denominator_and_completeness": {
            "n_expected_samples": len(expected_ids),
            "n_expected_scenes": len(expected_scenes),
            "conditions": condition_summaries,
            "symmetric_missing_sets": symmetric_missing_sets,
            "common_missing_sample_ids": (
                sorted(first_missing) if symmetric_missing_sets else None
            ),
            "failure_ledger_supplied": failure_ids is not None,
            "failure_ledger_pass": ledger_pass,
            "frozen_perturbation_config_hash_verified": config_hash_frozen,
            "all_sample_coverage_pass": all_coverage_pass,
            "all_scene_coverage_pass": all_scene_coverage_pass,
            "n_common_samples": len(common_ids),
            "common_sample_coverage": len(common_ids) / len(expected_ids),
            "n_common_scenes": len(common_scenes),
            "common_scene_coverage": len(common_scenes) / len(expected_scenes),
            "minimum_common_scenes_pass": common_scene_pass,
            "completeness_pass": completeness_pass,
            "partial_reasons": sorted(partial_reasons),
        },
        "main_adherence": {
            "status": main_adherence_status,
            "included_controls": list(MAIN_CONTROLS),
            "excluded_condition": PRODUCT_CONDITION,
            "control_effects": main_effects,
            "all_controls_statistical_pass": main_statistical_pass,
            "main_adherence_gate_pass": main_gate_pass,
        },
        "product_matched_equivalence": product,
        "main_adherence_status": main_adherence_status,
        "product_equivalence_status": product_equivalence_status,
        "bfx_specificity_status": bfx_specificity_status,
        "decision_flags": {
            "main_adherence_gate_pass": main_gate_pass,
            "product_matched_equivalence_pass": product_equivalence_pass,
            "bfx_specificity_claim_supported": specificity_claim_supported,
        },
        "decision_statuses": {
            "main_adherence_status": main_adherence_status,
            "product_equivalence_status": product_equivalence_status,
            "bfx_specificity_status": bfx_specificity_status,
        },
        "claim": {
            "status": main_adherence_status,
            "main_adherence_status": main_adherence_status,
            "product_equivalence_status": product_equivalence_status,
            "bfx_specificity_status": bfx_specificity_status,
            "boundary": (
                "claim.status answers only the main metadata-adherence "
                "question. The main gate contains the directional half_b and "
                "double_b controls plus shuffled_b and wrong_fx. "
                "product_matched has an independent equivalence status, and "
                "B*fx specificity requires both positive gates. Without a "
                "positive predeclared equivalence margin, product equivalence "
                "is NOT_TESTED and B*fx specificity is NOT_CLAIMABLE."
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
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path)
    parser.add_argument("--perturbation-config", type=Path, required=True)
    parser.add_argument("--metric", required=True)
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument(
        "--higher-is-better",
        dest="higher_is_better",
        action="store_true",
    )
    direction.add_argument(
        "--lower-is-better",
        dest="higher_is_better",
        action="store_false",
    )
    parser.set_defaults(higher_is_better=True)
    parser.add_argument(
        "--direction-agreement-threshold",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--multiplicity",
        choices=("bonferroni",),
        default="bonferroni",
    )
    parser.add_argument("--equivalence-margin", type=float)
    parser.add_argument("--minimum-coverage", type=float, default=0.95)
    parser.add_argument("--minimum-common-scenes", type=int, default=2)
    parser.add_argument("--family-alpha", type=float, default=0.05)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--expected-failure-sha256")
    parser.add_argument(
        "--expected-perturbation-config-sha256",
        required=True,
        help="SHA-256 frozen before executing the G1 conditions",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = validate_g1_adherence(
        args.expected_manifest,
        args.input_csv,
        args.perturbation_config,
        metric=args.metric,
        higher_is_better=args.higher_is_better,
        failure_csv_path=args.failure_csv,
        direction_agreement_threshold=args.direction_agreement_threshold,
        multiplicity=args.multiplicity,
        equivalence_margin=args.equivalence_margin,
        minimum_coverage=args.minimum_coverage,
        minimum_common_scenes=args.minimum_common_scenes,
        family_alpha=args.family_alpha,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_input_sha256=args.expected_input_sha256,
        expected_failure_sha256=args.expected_failure_sha256,
        expected_perturbation_config_sha256=(
            args.expected_perturbation_config_sha256
        ),
    )
    output_sha256 = _write_json(args.output_json, result)
    print(f"Wrote {args.output_json.resolve()}")
    print(f"output_sha256={output_sha256}")


if __name__ == "__main__":
    main()
