"""Render the fail-closed ACT-UTILITY-FIG-01 paired-response figure.

The figure is a presentation layer over an already validated EXP-PAIR-01
decision.  It cannot infer a ranking reversal from line crossings.  Caption
language is selected exclusively from the validator's frozen claim status and
decision flags.

Input rows are re-aggregated as frames -> pair -> scene/bin.  Each plotted
point is a scene-balanced mean for one predeclared baseline bin, positioned at
that bin's mean *realized* baseline in centimetres.  Error bars are
deterministic 95% scene-cluster bootstrap intervals.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from analysis_core import bootstrap_mean_ci, file_sha256, mean
from analyze_paired_baseline import BIN_ORDER
from validate_pair_decision import SCHEMA_VERSION as PAIR_DECISION_SCHEMA


SCHEMA_VERSION = "stereogenbench-pair-utility-figure-v1"
FIGURE_ID = "ACT-UTILITY-FIG-01"
ALLOWED_METHODS = ("GenStereo", "ZeroStereo")
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SEED_OFFSET = 30000
SHA256_RE = re.compile(r"[0-9a-f]{64}")
REQUIRED_COLUMNS = {
    "method",
    "variant",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
}
PLOT_DATA_FIELDS = [
    "figure_id",
    "comparison_scope",
    "caption_branch",
    "claim_status",
    "method",
    "variant",
    "metric",
    "higher_is_better",
    "baseline_bin_cm",
    "realized_baseline_cm",
    "mean",
    "ci95_low",
    "ci95_high",
    "n_scenes",
    "n_pairs",
    "n_samples",
    "global_n_expected_samples",
    "global_n_common_samples",
    "global_common_sample_coverage",
    "method_sample_coverage",
    "endpoint_scene_coverage",
    "slope_scene_coverage",
    "bootstrap_iterations",
    "bootstrap_seed",
]
BIN_LIMITS = {
    "[1,10)": (1.0, 10.0, False),
    "[10,30)": (10.0, 30.0, False),
    "[30,60)": (30.0, 60.0, False),
    "[60,100)": (60.0, 100.0, False),
    "[100,150]": (100.0, 150.0, True),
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
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _require_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be boolean")
    return value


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


def _require_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _require_probability(value: object, label: str) -> float:
    result = _require_number(value, label)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} must be in [0, 1]")
    return result


def _require_sha256(value: object, label: str) -> str:
    result = _require_string(value, label).lower()
    if SHA256_RE.fullmatch(result) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return result


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read valid JSON from {path}") from error
    return _require_mapping(value, label)


def _float_string(value: float) -> str:
    if value == 0.0:
        value = 0.0
    return format(value, ".17g")


def _baseline_matches_bin(value: float, bin_name: str) -> bool:
    lower, upper, include_upper = BIN_LIMITS[bin_name]
    return lower <= value <= upper if include_upper else lower <= value < upper


def _caption_branch(
    *,
    claim_status: str,
    ordering_supported: bool,
    slope_supported: bool,
) -> str:
    if claim_status == "PARTIAL":
        if ordering_supported or slope_supported:
            raise ValueError("PARTIAL decision cannot expose positive claim flags")
        return "PARTIAL"
    if claim_status == "VALID_NEGATIVE":
        if ordering_supported or slope_supported:
            raise ValueError(
                "VALID_NEGATIVE decision cannot expose positive claim flags"
            )
        return "VALID_NEGATIVE"
    if claim_status != "VERIFIED_POSITIVE":
        raise ValueError(f"Unsupported PAIR claim status: {claim_status}")
    if ordering_supported:
        return "ORDERING_SUPPORTED"
    if slope_supported:
        return "SLOPE_ONLY"
    raise ValueError(
        "VERIFIED_POSITIVE decision must support ordering or slope evidence"
    )


def _validate_decision(
    decision: dict[str, Any],
    *,
    metric_csv_sha256: str,
) -> dict[str, Any]:
    if _require_string(decision.get("schema_version"), "schema_version") != (
        PAIR_DECISION_SCHEMA
    ):
        raise ValueError("Unsupported PAIR decision schema")
    if _require_string(decision.get("status"), "status") != "validated":
        raise ValueError("PAIR decision JSON is not marked validated")

    validator = _require_mapping(decision.get("validator"), "validator")
    recorded_validator_sha = _require_sha256(
        validator.get("sha256"), "validator.sha256"
    )
    local_validator_path = Path(__file__).with_name("validate_pair_decision.py")
    local_validator_sha = file_sha256(local_validator_path)
    if recorded_validator_sha != local_validator_sha:
        raise ValueError(
            "PAIR decision validator hash does not match the local validator"
        )

    inputs = _require_mapping(decision.get("inputs"), "inputs")
    recorded_metric_sha = _require_sha256(
        inputs.get("metric_csv_sha256"), "inputs.metric_csv_sha256"
    )
    if recorded_metric_sha != metric_csv_sha256:
        raise ValueError(
            "PAIR decision metric CSV hash does not match the supplied CSV"
        )
    analyzer_sha = _require_sha256(
        inputs.get("analyzer_json_sha256"),
        "inputs.analyzer_json_sha256",
    )
    manifest_sha = _require_sha256(
        inputs.get("expected_manifest_sha256"),
        "inputs.expected_manifest_sha256",
    )

    configuration = _require_mapping(
        decision.get("configuration"), "configuration"
    )
    metric = _require_string(configuration.get("metric"), "configuration.metric")
    higher_is_better = _require_bool(
        configuration.get("higher_is_better"),
        "configuration.higher_is_better",
    )
    method_a = _require_string(
        configuration.get("method_a"), "configuration.method_a"
    )
    method_b = _require_string(
        configuration.get("method_b"), "configuration.method_b"
    )
    if {method_a, method_b} != set(ALLOWED_METHODS):
        raise ValueError(
            "ACT-UTILITY-FIG-01 permits only GenStereo and ZeroStereo "
            "within the G0 tier"
        )
    bin_a = _require_string(configuration.get("bin_a"), "configuration.bin_a")
    bin_b = _require_string(configuration.get("bin_b"), "configuration.bin_b")
    if bin_a not in BIN_ORDER or bin_b not in BIN_ORDER:
        raise ValueError("Decision endpoint bins are not recognized")
    bootstrap_iterations = _require_int(
        configuration.get("bootstrap_iterations"),
        "configuration.bootstrap_iterations",
        minimum=1,
    )
    seed = _require_int(configuration.get("seed"), "configuration.seed")

    claim = _require_mapping(decision.get("claim"), "claim")
    claim_status = _require_string(claim.get("status"), "claim.status")
    ordering_supported = _require_bool(
        claim.get("ordering_change_supported"),
        "claim.ordering_change_supported",
    )
    slope_supported = _require_bool(
        claim.get("slope_difference_supported"),
        "claim.slope_difference_supported",
    )
    claimability = _require_string(
        claim.get("claimability"), "claim.claimability"
    )
    if (claim_status == "PARTIAL") != (claimability == "NOT_CLAIMABLE"):
        raise ValueError("PAIR claim status/claimability are inconsistent")
    if claim_status != "PARTIAL" and claimability != "CLAIMABLE":
        raise ValueError("Complete PAIR decisions must be claimable")
    branch = _caption_branch(
        claim_status=claim_status,
        ordering_supported=ordering_supported,
        slope_supported=slope_supported,
    )

    decision_flags = _require_mapping(
        decision.get("decision_flags"), "decision_flags"
    )
    if _require_bool(
        decision_flags.get("ordering_change_pass"),
        "decision_flags.ordering_change_pass",
    ) != ordering_supported:
        raise ValueError("PAIR ordering flag disagrees with the claim")
    if _require_bool(
        decision_flags.get("slope_difference_pass"),
        "decision_flags.slope_difference_pass",
    ) != slope_supported:
        raise ValueError("PAIR slope flag disagrees with the claim")

    frozen_hash_verified = _require_bool(
        configuration.get("frozen_decision_config_hash_verified"),
        "configuration.frozen_decision_config_hash_verified",
    )
    if claim_status != "PARTIAL" and not frozen_hash_verified:
        raise ValueError("A complete PAIR claim requires a frozen config hash")

    denominator = _require_mapping(
        decision.get("denominator_and_completeness"),
        "denominator_and_completeness",
    )
    n_expected = _require_int(
        denominator.get("n_expected"),
        "denominator_and_completeness.n_expected",
        minimum=1,
    )
    n_common = _require_int(
        denominator.get("n_common"),
        "denominator_and_completeness.n_common",
        minimum=1,
    )
    n_success_raw = _require_mapping(
        denominator.get("n_success"),
        "denominator_and_completeness.n_success",
    )
    coverage_raw = _require_mapping(
        denominator.get("coverage"),
        "denominator_and_completeness.coverage",
    )
    if set(n_success_raw) != set(ALLOWED_METHODS):
        raise ValueError("Decision n_success methods do not match the G0 panel")
    if set(coverage_raw) != set(ALLOWED_METHODS):
        raise ValueError("Decision coverage methods do not match the G0 panel")
    n_success: dict[str, int] = {}
    method_coverage: dict[str, float] = {}
    for method in ALLOWED_METHODS:
        n_success[method] = _require_int(
            n_success_raw[method],
            f"denominator_and_completeness.n_success.{method}",
            minimum=0,
        )
        method_coverage[method] = _require_probability(
            coverage_raw[method],
            f"denominator_and_completeness.coverage.{method}",
        )
        expected_coverage = n_success[method] / n_expected
        if not math.isclose(
            method_coverage[method],
            expected_coverage,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError(f"Decision coverage is inconsistent for {method}")

    scene_coverage = _require_mapping(
        decision.get("scene_evidence_coverage"),
        "scene_evidence_coverage",
    )
    endpoint_coverage = _require_probability(
        _require_mapping(
            scene_coverage.get("endpoint"),
            "scene_evidence_coverage.endpoint",
        ).get("coverage"),
        "scene_evidence_coverage.endpoint.coverage",
    )
    slope_coverage = _require_probability(
        _require_mapping(
            scene_coverage.get("slope"),
            "scene_evidence_coverage.slope",
        ).get("coverage"),
        "scene_evidence_coverage.slope.coverage",
    )

    partial_reasons_raw = _require_list(
        claim.get("partial_reasons"), "claim.partial_reasons"
    )
    if any(not isinstance(value, str) or not value for value in partial_reasons_raw):
        raise ValueError("claim.partial_reasons must contain non-empty strings")

    config_provenance = inputs.get("decision_config")
    config_sha: str | None = None
    if config_provenance is not None:
        config_sha = _require_sha256(
            _require_mapping(
                config_provenance, "inputs.decision_config"
            ).get("sha256"),
            "inputs.decision_config.sha256",
        )

    return {
        "metric": metric,
        "higher_is_better": higher_is_better,
        "method_a": method_a,
        "method_b": method_b,
        "bin_a": bin_a,
        "bin_b": bin_b,
        "bootstrap_iterations": bootstrap_iterations,
        "seed": seed,
        "claim_status": claim_status,
        "ordering_supported": ordering_supported,
        "slope_supported": slope_supported,
        "caption_branch": branch,
        "partial_reasons": sorted(set(partial_reasons_raw)),
        "n_expected": n_expected,
        "n_common": n_common,
        "n_success": n_success,
        "method_coverage": method_coverage,
        "common_coverage": n_common / n_expected,
        "endpoint_scene_coverage": endpoint_coverage,
        "slope_scene_coverage": slope_coverage,
        "source_hashes": {
            "metric_csv": metric_csv_sha256,
            "analyzer_json": analyzer_sha,
            "expected_manifest": manifest_sha,
            "decision_config": config_sha,
            "pair_decision_validator": local_validator_sha,
        },
    }


def _load_metric_rows(
    path: Path,
    *,
    metric: str,
) -> tuple[
    dict[str, dict[str, dict[str, object]]],
    dict[str, str],
]:
    by_method: dict[str, dict[str, dict[str, object]]] = {
        method: {} for method in ALLOWED_METHODS
    }
    variants_by_method: dict[str, set[str]] = {
        method: set() for method in ALLOWED_METHODS
    }
    metadata_by_sample: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError("Metric CSV has no header")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError("Metric CSV contains duplicate header names")
        missing = (REQUIRED_COLUMNS | {metric}) - set(fieldnames)
        if missing:
            raise ValueError(
                f"Metric CSV is missing columns: {sorted(missing)}"
            )
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Malformed metric CSV row {row_number}")
            method = row["method"].strip()
            if method not in ALLOWED_METHODS:
                raise ValueError(
                    "ACT-UTILITY-FIG-01 permits only GenStereo and "
                    f"ZeroStereo; found {method!r}"
                )
            sample_id = row["sample_id"].strip()
            pair_id = row["pair_id"].strip()
            scene = row["scene_label"].strip()
            variant = row["variant"].strip()
            bin_name = row["baseline_bin_cm"].strip()
            if not sample_id or not pair_id or not scene or not variant:
                raise ValueError(
                    f"Empty identity/variant field at metric row {row_number}"
                )
            if bin_name not in BIN_ORDER:
                raise ValueError(
                    f"Unknown baseline bin at metric row {row_number}: "
                    f"{bin_name!r}"
                )
            if sample_id in by_method[method]:
                raise ValueError(
                    f"Duplicate method/sample_id at row {row_number}: "
                    f"{method}/{sample_id}"
                )
            try:
                frame_index = int(row["frame_index"])
                baseline = float(row["baseline_cm"])
                value = float(row[metric])
            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric value at metric row {row_number}"
                ) from error
            if frame_index < 0:
                raise ValueError("frame_index must be nonnegative")
            if not math.isfinite(baseline) or not math.isfinite(value):
                raise ValueError(
                    f"Non-finite metric/baseline at row {row_number}"
                )
            if not _baseline_matches_bin(baseline, bin_name):
                raise ValueError(
                    f"Realized baseline {baseline} does not match "
                    f"{bin_name} at row {row_number}"
                )
            metadata = {
                "pair_id": pair_id,
                "scene": scene,
                "frame_index": frame_index,
                "baseline": baseline,
                "bin": bin_name,
            }
            prior = metadata_by_sample.get(sample_id)
            if prior is not None and prior != metadata:
                raise ValueError(
                    f"Cross-method metadata mismatch for {sample_id}"
                )
            metadata_by_sample[sample_id] = metadata
            variants_by_method[method].add(variant)
            by_method[method][sample_id] = {
                **metadata,
                "value": value,
            }

    if any(not by_method[method] for method in ALLOWED_METHODS):
        raise ValueError("Metric CSV must contain both G0 methods")
    variants: dict[str, str] = {}
    for method in ALLOWED_METHODS:
        if len(variants_by_method[method]) != 1:
            raise ValueError(
                f"{method} must use exactly one frozen variant in the figure"
            )
        variants[method] = next(iter(variants_by_method[method]))
    return by_method, variants


def _pair_level_values(
    by_method: dict[str, dict[str, dict[str, object]]],
    common_ids: set[str],
) -> dict[str, dict[str, dict[str, object]]]:
    result: dict[str, dict[str, dict[str, object]]] = {}
    for method in ALLOWED_METHODS:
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
                    "sample_ids": [],
                },
            )
            for field in ("scene", "bin", "baseline"):
                if entry[field] != row[field]:
                    raise ValueError(
                        f"Inconsistent pair metadata for {method}/{pair_id}"
                    )
            values = entry["values"]
            sample_ids = entry["sample_ids"]
            if not isinstance(values, list) or not isinstance(sample_ids, list):
                raise ValueError("Internal pair aggregation error")
            values.append(float(row["value"]))
            sample_ids.append(sample_id)
        result[method] = {
            pair_id: {
                "scene": entry["scene"],
                "bin": entry["bin"],
                "baseline": entry["baseline"],
                "value": mean(entry["values"]),
                "sample_ids": tuple(sorted(entry["sample_ids"])),
            }
            for pair_id, entry in grouped.items()
        }

    pair_sets = {method: set(result[method]) for method in ALLOWED_METHODS}
    if pair_sets[ALLOWED_METHODS[0]] != pair_sets[ALLOWED_METHODS[1]]:
        raise ValueError("Pair sets differ across the two G0 methods")
    for pair_id in pair_sets[ALLOWED_METHODS[0]]:
        for field in ("scene", "bin", "baseline", "sample_ids"):
            if (
                result[ALLOWED_METHODS[0]][pair_id][field]
                != result[ALLOWED_METHODS[1]][pair_id][field]
            ):
                raise ValueError(
                    f"Cross-method pair metadata mismatch for {pair_id}"
                )
    return result


def _build_plot_rows(
    *,
    pair_values: dict[str, dict[str, dict[str, object]]],
    variants: dict[str, str],
    decision: dict[str, Any],
) -> list[dict[str, object]]:
    scene_bin_metric: dict[
        str, dict[tuple[str, str], list[float]]
    ] = {
        method: defaultdict(list) for method in ALLOWED_METHODS
    }
    scene_bin_baseline: dict[tuple[str, str], list[float]] = defaultdict(list)
    pairs_by_bin: dict[str, set[str]] = defaultdict(set)
    samples_by_bin: dict[str, set[str]] = defaultdict(set)

    reference_method = ALLOWED_METHODS[0]
    for pair_id, row in pair_values[reference_method].items():
        key = (str(row["scene"]), str(row["bin"]))
        scene_bin_baseline[key].append(float(row["baseline"]))
        pairs_by_bin[str(row["bin"])].add(pair_id)
        samples_by_bin[str(row["bin"])].update(row["sample_ids"])
    for method in ALLOWED_METHODS:
        for row in pair_values[method].values():
            key = (str(row["scene"]), str(row["bin"]))
            scene_bin_metric[method][key].append(float(row["value"]))

    collapsed_metric = {
        method: {
            key: mean(values)
            for key, values in scene_bin_metric[method].items()
        }
        for method in ALLOWED_METHODS
    }
    collapsed_baseline = {
        key: mean(values) for key, values in scene_bin_baseline.items()
    }
    if set(collapsed_metric[ALLOWED_METHODS[0]]) != set(
        collapsed_metric[ALLOWED_METHODS[1]]
    ):
        raise ValueError("Scene/bin cells differ across the two G0 methods")
    if set(collapsed_baseline) != set(collapsed_metric[ALLOWED_METHODS[0]]):
        raise ValueError("Metric and baseline scene/bin cells differ")

    rows: list[dict[str, object]] = []
    for bin_index, bin_name in enumerate(BIN_ORDER):
        scenes = sorted(
            scene
            for scene, row_bin in collapsed_baseline
            if row_bin == bin_name
        )
        if not scenes:
            continue
        realized_baseline = mean(
            collapsed_baseline[(scene, bin_name)] for scene in scenes
        )
        if not _baseline_matches_bin(realized_baseline, bin_name):
            raise ValueError("Aggregated realized baseline escaped its bin")
        for method_index, method in enumerate(ALLOWED_METHODS):
            values = [
                collapsed_metric[method][(scene, bin_name)]
                for scene in scenes
            ]
            bootstrap_seed = (
                int(decision["seed"])
                + BOOTSTRAP_SEED_OFFSET
                + 100 * bin_index
                + method_index
            )
            estimate, low, high = bootstrap_mean_ci(
                values,
                iterations=int(decision["bootstrap_iterations"]),
                seed=bootstrap_seed,
                alpha=1.0 - CONFIDENCE_LEVEL,
            )
            rows.append(
                {
                    "figure_id": FIGURE_ID,
                    "comparison_scope": "within_G0",
                    "caption_branch": decision["caption_branch"],
                    "claim_status": decision["claim_status"],
                    "method": method,
                    "variant": variants[method],
                    "metric": decision["metric"],
                    "higher_is_better": str(
                        decision["higher_is_better"]
                    ).lower(),
                    "baseline_bin_cm": bin_name,
                    "realized_baseline_cm": realized_baseline,
                    "mean": estimate,
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_scenes": len(scenes),
                    "n_pairs": len(pairs_by_bin[bin_name]),
                    "n_samples": len(samples_by_bin[bin_name]),
                    "global_n_expected_samples": decision["n_expected"],
                    "global_n_common_samples": decision["n_common"],
                    "global_common_sample_coverage": decision[
                        "common_coverage"
                    ],
                    "method_sample_coverage": decision[
                        "method_coverage"
                    ][method],
                    "endpoint_scene_coverage": decision[
                        "endpoint_scene_coverage"
                    ],
                    "slope_scene_coverage": decision[
                        "slope_scene_coverage"
                    ],
                    "bootstrap_iterations": decision[
                        "bootstrap_iterations"
                    ],
                    "bootstrap_seed": bootstrap_seed,
                }
            )
    if not rows:
        raise ValueError("No common scene/bin values are available to plot")
    return rows


def _branch_sentence(decision: dict[str, Any]) -> str:
    branch = decision["caption_branch"]
    if branch == "ORDERING_SUPPORTED":
        return (
            "The frozen paired decision rule supports a method-ordering "
            "change between its predeclared endpoint bins."
        )
    if branch == "SLOPE_ONLY":
        return (
            "The frozen paired decision rule supports a difference in "
            "baseline-response slopes, but not a method-ordering change."
        )
    if branch == "VALID_NEGATIVE":
        return (
            "This is a valid negative result: the frozen rule supports "
            "neither the predeclared ordering change nor the predeclared "
            "slope difference."
        )
    if branch == "PARTIAL":
        reasons = "; ".join(decision["partial_reasons"]) or (
            "one or more frozen evidence gates are incomplete"
        )
        return (
            "The evidence status is PARTIAL, so the curves are descriptive "
            f"and no ordering or slope claim is permitted ({reasons})."
        )
    raise ValueError(f"Unknown caption branch: {branch}")


def _build_caption(decision: dict[str, Any], rows: list[dict[str, object]]) -> str:
    n_by_bin = []
    seen_bins: set[str] = set()
    for row in rows:
        bin_name = str(row["baseline_bin_cm"])
        if bin_name in seen_bins:
            continue
        seen_bins.add(bin_name)
        n_by_bin.append(
            f"{bin_name}: {row['n_scenes']} scenes/"
            f"{row['n_pairs']} pairs/{row['n_samples']} samples"
        )
    return (
        f"Same-scene within-G0 comparison of GenStereo and ZeroStereo on "
        f"{decision['metric']}. Each point is a scene-balanced mean within a "
        "predeclared baseline bin and is positioned at that bin's mean "
        "realized baseline B (cm); bars are deterministic 95% "
        "scene-cluster bootstrap intervals. "
        f"Common-sample coverage is {decision['n_common']}/"
        f"{decision['n_expected']} ({decision['common_coverage']:.1%}); "
        f"N by bin is {', '.join(n_by_bin)}. "
        f"{_branch_sentence(decision)} "
        "The caption branch comes from the validated decision JSON, not from "
        "visual inspection of curve crossings, and this panel does not "
        "reproduce cross-scene Table 12."
    )


def _write_plot_data(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=PLOT_DATA_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        _float_string(value)
                        if isinstance(value, float)
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _metric_label(metric: str) -> str:
    labels = {
        "psnr": "PSNR (dB)",
        "ssim": "SSIM",
        "lpips": "LPIPS",
    }
    return labels.get(metric.lower(), metric)


def _render_plot(
    *,
    rows: list[dict[str, object]],
    decision: dict[str, Any],
    output_png: Path,
    output_pdf: Path | None,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from matplotlib import pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "ACT-UTILITY-FIG-01 requires matplotlib; install it before "
            "rendering the figure"
        ) from error

    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=False)
    styles = {
        "GenStereo": {"color": "#006BA4", "marker": "o"},
        "ZeroStereo": {"color": "#FF800E", "marker": "s"},
    }
    for method in ALLOWED_METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        xs = [float(row["realized_baseline_cm"]) for row in method_rows]
        ys = [float(row["mean"]) for row in method_rows]
        yerr_low = [
            max(0.0, float(row["mean"]) - float(row["ci95_low"]))
            for row in method_rows
        ]
        yerr_high = [
            max(0.0, float(row["ci95_high"]) - float(row["mean"]))
            for row in method_rows
        ]
        ax.errorbar(
            xs,
            ys,
            yerr=[yerr_low, yerr_high],
            label=method,
            color=styles[method]["color"],
            marker=styles[method]["marker"],
            markersize=5.5,
            linewidth=1.7,
            capsize=3,
        )

    bin_rows = [row for row in rows if row["method"] == ALLOWED_METHODS[0]]
    for row in bin_rows:
        ax.text(
            float(row["realized_baseline_cm"]),
            -0.16,
            f"N={row['n_scenes']}",
            ha="center",
            va="top",
            fontsize=7.5,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )

    coverage_text = (
        f"Common samples: {decision['n_common']}/{decision['n_expected']} "
        f"({decision['common_coverage']:.1%})\n"
        "Endpoint/slope scene coverage: "
        f"{decision['endpoint_scene_coverage']:.1%}/"
        f"{decision['slope_scene_coverage']:.1%}"
    )
    ax.text(
        0.015,
        0.02,
        coverage_text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "#BBBBBB",
            "alpha": 0.9,
        },
    )
    if decision["caption_branch"] == "PARTIAL":
        ax.text(
            0.985,
            0.02,
            "PARTIAL — descriptive only",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#B22222",
            fontweight="bold",
        )

    ax.set_title("Same-scene G0 response by realized baseline")
    ax.set_xlabel("Realized baseline B (cm)\nN denotes contributing scenes")
    ax.set_ylabel(_metric_label(str(decision["metric"])))
    ax.legend(frameon=False, loc="best")
    ax.margins(x=0.06)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.23)
    png_metadata = {"Software": f"{FIGURE_ID}/{SCHEMA_VERSION}"}
    fig.savefig(
        output_png,
        format="png",
        metadata=png_metadata,
        facecolor="white",
    )
    if output_pdf is not None:
        from datetime import datetime, timezone

        fixed_time = datetime(2000, 1, 1, tzinfo=timezone.utc)
        fig.savefig(
            output_pdf,
            format="pdf",
            metadata={
                "Creator": f"{FIGURE_ID}/{SCHEMA_VERSION}",
                "CreationDate": fixed_time,
                "ModDate": fixed_time,
            },
            facecolor="white",
        )
    plt.close(fig)


def _require_distinct_paths(paths: Iterable[Path]) -> None:
    resolved = [path.resolve() for path in paths]
    if len(resolved) != len(set(resolved)):
        raise ValueError("All input and output paths must be distinct")


def _allocate_temp_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    os.close(descriptor)
    return Path(raw_path)


def render_pair_utility_figure(
    metric_csv: Path,
    decision_json: Path,
    *,
    output_plot_data_csv: Path,
    output_png: Path,
    output_caption_txt: Path,
    output_caption_json: Path,
    output_pdf: Path | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Validate inputs, render artifacts, and return caption metadata."""

    metric_csv = metric_csv.resolve()
    decision_json = decision_json.resolve()
    output_plot_data_csv = output_plot_data_csv.resolve()
    output_png = output_png.resolve()
    output_caption_txt = output_caption_txt.resolve()
    output_caption_json = output_caption_json.resolve()
    if output_pdf is not None:
        output_pdf = output_pdf.resolve()

    output_paths = [
        output_plot_data_csv,
        output_png,
        output_caption_txt,
        output_caption_json,
    ]
    if output_pdf is not None:
        output_paths.append(output_pdf)
    _require_distinct_paths([metric_csv, decision_json, *output_paths])
    if not metric_csv.is_file() or not decision_json.is_file():
        raise ValueError("Metric CSV and PAIR decision JSON must exist")
    if not overwrite:
        existing = [str(path) for path in output_paths if path.exists()]
        if existing:
            raise ValueError(
                "Output artifacts already exist; use --overwrite only after "
                f"reviewing them: {existing}"
            )

    metric_sha = file_sha256(metric_csv)
    decision_document = _load_json_object(
        decision_json, "PAIR decision JSON root"
    )
    decision = _validate_decision(
        decision_document,
        metric_csv_sha256=metric_sha,
    )
    by_method, variants = _load_metric_rows(
        metric_csv,
        metric=str(decision["metric"]),
    )
    actual_counts = {
        method: len(by_method[method]) for method in ALLOWED_METHODS
    }
    if actual_counts != decision["n_success"]:
        raise ValueError(
            "Metric CSV success counts do not match the PAIR decision"
        )
    common_ids = set(by_method[ALLOWED_METHODS[0]]) & set(
        by_method[ALLOWED_METHODS[1]]
    )
    if len(common_ids) != decision["n_common"]:
        raise ValueError(
            "Metric CSV common-sample count does not match the PAIR decision"
        )
    pair_values = _pair_level_values(by_method, common_ids)
    plot_rows = _build_plot_rows(
        pair_values=pair_values,
        variants=variants,
        decision=decision,
    )
    caption = _build_caption(decision, plot_rows)

    temp_paths = {target: _allocate_temp_path(target) for target in output_paths}
    try:
        _write_plot_data(temp_paths[output_plot_data_csv], plot_rows)
        _render_plot(
            rows=plot_rows,
            decision=decision,
            output_png=temp_paths[output_png],
            output_pdf=(
                None if output_pdf is None else temp_paths[output_pdf]
            ),
        )
        temp_paths[output_caption_txt].write_text(
            caption + "\n",
            encoding="utf-8",
        )

        artifact_hashes = {
            "plot_data_csv": file_sha256(temp_paths[output_plot_data_csv]),
            "png": file_sha256(temp_paths[output_png]),
            "pdf": (
                None
                if output_pdf is None
                else file_sha256(temp_paths[output_pdf])
            ),
            "caption_txt": file_sha256(temp_paths[output_caption_txt]),
        }
        metadata: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "figure_id": FIGURE_ID,
            "status": "rendered",
            "comparison_scope": "within_G0",
            "methods": list(ALLOWED_METHODS),
            "variants": variants,
            "metric": decision["metric"],
            "higher_is_better": decision["higher_is_better"],
            "caption_branch": decision["caption_branch"],
            "caption": caption,
            "decision_claim": {
                "status": decision["claim_status"],
                "ordering_change_supported": decision[
                    "ordering_supported"
                ],
                "slope_difference_supported": decision["slope_supported"],
                "partial_reasons": decision["partial_reasons"],
            },
            "curve_definition": (
                "frames -> pair -> scene/bin; scene-balanced means positioned "
                "at mean realized baseline_cm; scenes are bootstrap units"
            ),
            "confidence_level": CONFIDENCE_LEVEL,
            "coverage": {
                "n_expected_samples": decision["n_expected"],
                "n_common_samples": decision["n_common"],
                "common_sample_coverage": decision["common_coverage"],
                "method_sample_coverage": decision["method_coverage"],
                "endpoint_scene_coverage": decision[
                    "endpoint_scene_coverage"
                ],
                "slope_scene_coverage": decision[
                    "slope_scene_coverage"
                ],
            },
            "source_hashes": {
                **decision["source_hashes"],
                "pair_decision_json": file_sha256(decision_json),
                "plotter": file_sha256(Path(__file__).resolve()),
            },
            "artifact_hashes": artifact_hashes,
            "plot_data_columns": PLOT_DATA_FIELDS,
            "claim_boundary": (
                "Caption language is selected only from the validated PAIR "
                "decision. Curve crossings cannot create a reversal claim. "
                "The figure covers only GenStereo and ZeroStereo within G0 "
                "and does not reproduce cross-scene Table 12."
            ),
        }
        temp_paths[output_caption_json].write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        for target in output_paths:
            os.replace(temp_paths[target], target)
        return metadata
    finally:
        for temporary in temp_paths.values():
            if temporary.exists():
                temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render the deterministic, fail-closed ACT-UTILITY-FIG-01 "
            "paired-response figure."
        )
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--decision-json", type=Path, required=True)
    parser.add_argument("--output-plot-data-csv", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument("--output-pdf", type=Path)
    parser.add_argument("--output-caption-txt", type=Path, required=True)
    parser.add_argument("--output-caption-json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    metadata = render_pair_utility_figure(
        args.input_csv,
        args.decision_json,
        output_plot_data_csv=args.output_plot_data_csv,
        output_png=args.output_png,
        output_pdf=args.output_pdf,
        output_caption_txt=args.output_caption_txt,
        output_caption_json=args.output_caption_json,
        overwrite=args.overwrite,
    )
    print(
        f"Wrote {args.output_png} "
        f"(SHA-256 {metadata['artifact_hashes']['png']})"
    )


if __name__ == "__main__":
    main()
