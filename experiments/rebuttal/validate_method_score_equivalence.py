#!/usr/bin/env python3
"""Validate per-method score equivalence for method-level resolution Stage B.

The general resolution validator tests whether the *between-method gap* and
ranking are stable.  ``EXP-RES-METHOD-01`` also needs the complementary
question: for each method, is the score under the common-input path equivalent
to its official/native path?  This validator consumes the same frozen raw CSV,
manifest, failure ledger, and config, verifies the general resolution decision,
then applies a predeclared Bonferroni family to scene-clustered paired deltas.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import validate_resolution_decision as resolution
from analysis_core import bootstrap_mean_ci, file_sha256, mean


SCHEMA_VERSION = "stereogenbench-method-score-equivalence-decision-v1"
VALIDATOR_VERSION = "1.0.0"
EXTENSION_SCHEMA_VERSION = "stereogenbench-method-score-equivalence-v1"


def _require_exact_keys(
    mapping: dict[str, Any], expected: set[str], label: str
) -> None:
    if set(mapping) != expected:
        raise ValueError(
            f"{label} keys mismatch: "
            f"missing={sorted(expected - set(mapping))}, "
            f"extra={sorted(set(mapping) - expected)}"
        )


def _load_extension(
    raw_config: dict[str, Any],
    *,
    config: dict[str, Any],
) -> dict[str, Any]:
    extension = resolution._require_mapping(
        raw_config.get("method_score_equivalence"),
        "config.method_score_equivalence",
    )
    _require_exact_keys(
        extension,
        {"schema_version", "family_alpha", "multiplicity", "contrasts"},
        "config.method_score_equivalence",
    )
    if (
        resolution._require_string(
            extension.get("schema_version"),
            "config.method_score_equivalence.schema_version",
        )
        != EXTENSION_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported method_score_equivalence schema")
    alpha = resolution._require_probability(
        extension.get("family_alpha"),
        "config.method_score_equivalence.family_alpha",
    )
    multiplicity = resolution._require_string(
        extension.get("multiplicity"),
        "config.method_score_equivalence.multiplicity",
    )
    if multiplicity != "bonferroni":
        raise ValueError("method_score_equivalence must use bonferroni")

    contrasts = []
    ids: set[str] = set()
    keys: set[tuple[str, str, str, str]] = set()
    for index, value in enumerate(
        resolution._require_list(
            extension.get("contrasts"),
            "config.method_score_equivalence.contrasts",
        )
    ):
        label = f"config.method_score_equivalence.contrasts[{index}]"
        item = resolution._require_mapping(value, label)
        _require_exact_keys(
            item,
            {
                "id",
                "method",
                "metric",
                "reference_variant",
                "candidate_variant",
                "equivalence_margin",
                "equivalence_unit",
            },
            label,
        )
        contrast_id = resolution._require_string(item.get("id"), f"{label}.id")
        method = resolution._require_string(
            item.get("method"), f"{label}.method"
        )
        metric = resolution._require_string(
            item.get("metric"), f"{label}.metric"
        )
        reference = resolution._require_string(
            item.get("reference_variant"), f"{label}.reference_variant"
        )
        candidate = resolution._require_string(
            item.get("candidate_variant"), f"{label}.candidate_variant"
        )
        margin = resolution._require_number(
            item.get("equivalence_margin"), f"{label}.equivalence_margin"
        )
        unit = resolution._require_string(
            item.get("equivalence_unit"), f"{label}.equivalence_unit"
        )
        if contrast_id in ids:
            raise ValueError("Duplicate method-score equivalence contrast id")
        ids.add(contrast_id)
        if method not in config["ranking_methods"]:
            raise ValueError(f"{label}.method is not configured")
        if metric not in config["metrics"]:
            raise ValueError(f"{label}.metric is not configured")
        if unit != config["metrics"][metric]["unit"]:
            raise ValueError(f"{label}.equivalence_unit does not match metric")
        if margin <= 0:
            raise ValueError(f"{label}.equivalence_margin must be positive")
        if reference != config["reference_variant"]:
            raise ValueError(f"{label}.reference_variant is not frozen reference")
        if (
            candidate == reference
            or candidate not in config["shared_variants"]
        ):
            raise ValueError(f"{label}.candidate_variant is not shared")
        key = (method, metric, reference, candidate)
        if key in keys:
            raise ValueError("Duplicate method-score equivalence contrast")
        keys.add(key)
        contrasts.append(
            {
                "id": contrast_id,
                "method": method,
                "metric": metric,
                "reference_variant": reference,
                "candidate_variant": candidate,
                "equivalence_margin": margin,
                "equivalence_unit": unit,
            }
        )
    if not contrasts:
        raise ValueError("method_score_equivalence.contrasts is empty")

    expected = {
        (method, metric, config["reference_variant"], candidate)
        for method in config["ranking_methods"]
        for metric in config["metrics"]
        for candidate in config["shared_variants"]
        if candidate != config["reference_variant"]
    }
    if keys != expected:
        raise ValueError(
            "method_score_equivalence contrasts are not exhaustive across "
            "methods, metrics, and shared candidate variants"
        )
    return {
        "family_alpha": alpha,
        "multiplicity": multiplicity,
        "contrasts": contrasts,
        "test_count": len(contrasts),
        "adjusted_alpha": alpha / len(contrasts),
    }


def _verify_general_decision(
    path: Path,
    *,
    config_sha: str,
    input_sha: str,
    manifest_sha: str,
    failure_sha: str,
) -> dict[str, Any]:
    payload = resolution._load_json_object(path, "general resolution decision")
    if payload.get("schema_version") != resolution.SCHEMA_VERSION:
        raise ValueError("General resolution decision schema is unsupported")
    inputs = resolution._require_mapping(
        payload.get("inputs"), "general resolution decision inputs"
    )
    expected = {
        "config_json_sha256": config_sha,
        "raw_metric_csv_sha256": input_sha,
        "expected_manifest_sha256": manifest_sha,
    }
    for key, value in expected.items():
        if inputs.get(key) != value:
            raise ValueError(f"General resolution decision {key} mismatch")
    failure = resolution._require_mapping(
        inputs.get("failure_ledger"),
        "general resolution decision failure ledger",
    )
    if failure.get("sha256") != failure_sha:
        raise ValueError("General resolution decision failure-ledger mismatch")
    configuration = resolution._require_mapping(
        payload.get("configuration"),
        "general resolution decision configuration",
    )
    if configuration.get("study_scope") != resolution.METHOD_LEVEL_STUDY_SCOPE:
        raise ValueError("General resolution decision is not method-level Stage B")
    return payload


def validate(
    *,
    resolution_decision: Path,
    input_csv: Path,
    expected_manifest: Path,
    failure_ledger: Path,
    config_json: Path,
    expected_resolution_decision_sha256: str,
    expected_input_sha256: str,
    expected_manifest_sha256: str,
    expected_failure_sha256: str,
    expected_config_sha256: str,
) -> dict[str, Any]:
    resolution_decision = resolution_decision.resolve()
    input_csv = input_csv.resolve()
    expected_manifest = expected_manifest.resolve()
    failure_ledger = failure_ledger.resolve()
    config_json = config_json.resolve()
    decision_sha = resolution._checked_hash(
        resolution_decision,
        expected_resolution_decision_sha256,
        "general resolution decision",
        required=True,
    )
    input_sha = resolution._checked_hash(
        input_csv,
        expected_input_sha256,
        "raw metric CSV",
        required=True,
    )
    manifest_sha = resolution._checked_hash(
        expected_manifest,
        expected_manifest_sha256,
        "expected manifest",
        required=True,
    )
    failure_sha = resolution._checked_hash(
        failure_ledger,
        expected_failure_sha256,
        "failure ledger",
        required=True,
    )
    config, config_sha = resolution._load_and_validate_config(
        config_json,
        expected_sha256=expected_config_sha256,
    )
    if config["study_scope"] != resolution.METHOD_LEVEL_STUDY_SCOPE:
        raise ValueError("Method-score equivalence requires Stage B config")
    raw_config = resolution._load_json_object(config_json, "resolution config")
    extension = _load_extension(raw_config, config=config)
    general = _verify_general_decision(
        resolution_decision,
        config_sha=config_sha,
        input_sha=input_sha,
        manifest_sha=manifest_sha,
        failure_sha=failure_sha,
    )

    manifest = resolution._load_manifest(expected_manifest)
    rows = resolution._load_metric_rows(
        input_csv,
        metrics=config["metrics"],
        expected_cells=set(config["expected_cells"]),
        manifest=manifest,
    )
    success_keys = {
        (method, variant, sample_id)
        for (method, variant), samples in rows.items()
        for sample_id in samples
    }
    ledger = resolution._load_failure_ledger(
        failure_ledger,
        expected_cells=set(config["expected_cells"]),
        expected_ids=set(manifest),
        success_keys=success_keys,
    )
    expected_failure_keys = {
        (method, variant, sample_id)
        for method, variant in config["expected_cells"]
        for sample_id in set(manifest) - set(rows[(method, variant)])
    }
    ledger_complete = ledger["keys"] == expected_failure_keys

    adjusted_alpha = extension["adjusted_alpha"]
    contrast_results = []
    for index, contrast in enumerate(extension["contrasts"]):
        method = contrast["method"]
        metric = contrast["metric"]
        reference = (method, contrast["reference_variant"])
        candidate = (method, contrast["candidate_variant"])
        common_ids = set(rows[reference]) & set(rows[candidate])
        grouped: dict[str, list[float]] = defaultdict(list)
        for sample_id in sorted(common_ids):
            grouped[manifest[sample_id]].append(
                rows[candidate][sample_id][metric]
                - rows[reference][sample_id][metric]
            )
        scene_deltas = [
            mean(values) for _scene, values in sorted(grouped.items())
        ]
        if len(scene_deltas) < config["minimum_common_scenes"]:
            estimate = low = high = None
            equivalent = False
        else:
            estimate, low, high = bootstrap_mean_ci(
                scene_deltas,
                iterations=config["bootstrap_iterations"],
                seed=config["seed"] + 30000 + index,
                alpha=adjusted_alpha,
            )
            margin = contrast["equivalence_margin"]
            equivalent = low > -margin and high < margin
        contrast_results.append(
            {
                **contrast,
                "effect_definition": "candidate_variant - reference_variant",
                "common_sample_count": len(common_ids),
                "common_scene_count": len(scene_deltas),
                "estimate": estimate,
                "multiplicity_adjusted_ci": (
                    None if estimate is None else [low, high]
                ),
                "adjusted_alpha": adjusted_alpha,
                "adjusted_confidence_level": 1.0 - adjusted_alpha,
                "equivalence_supported": equivalent,
            }
        )

    general_completeness = bool(
        general.get("decision_flags", {}).get("completeness_pass")
    )
    general_ranking_stability = bool(
        general.get("decision_flags", {}).get("ranking_stability_supported")
    )
    method_score_equivalence = (
        ledger_complete
        and general_completeness
        and all(
            result["equivalence_supported"] for result in contrast_results
        )
    )
    joint_supported = method_score_equivalence and general_ranking_stability
    if not ledger_complete or not general_completeness:
        claim_status = "PARTIAL"
    elif joint_supported:
        claim_status = "METHOD_SCORE_AND_RANKING_EQUIVALENCE_SUPPORTED"
    else:
        claim_status = "EQUIVALENCE_NOT_SUPPORTED"

    validator_path = Path(__file__).resolve()
    return {
        "schema_version": SCHEMA_VERSION,
        "validator": {
            "name": validator_path.name,
            "version": VALIDATOR_VERSION,
            "source_sha256": file_sha256(validator_path),
        },
        "status": "validated",
        "inputs": {
            "general_resolution_decision": str(resolution_decision),
            "general_resolution_decision_sha256": decision_sha,
            "raw_metric_csv": str(input_csv),
            "raw_metric_csv_sha256": input_sha,
            "expected_manifest": str(expected_manifest),
            "expected_manifest_sha256": manifest_sha,
            "failure_ledger": str(failure_ledger),
            "failure_ledger_sha256": failure_sha,
            "config_json": str(config_json),
            "config_json_sha256": config_sha,
        },
        "multiplicity_family": {
            "alpha": extension["family_alpha"],
            "multiplicity": extension["multiplicity"],
            "test_count": extension["test_count"],
            "adjusted_alpha": adjusted_alpha,
            "adjusted_confidence_level": 1.0 - adjusted_alpha,
        },
        "method_score_contrasts": contrast_results,
        "decision_flags": {
            "failure_ledger_complete": ledger_complete,
            "general_completeness_pass": general_completeness,
            "all_method_score_equivalence_contrasts_pass": (
                method_score_equivalence
            ),
            "general_ranking_stability_supported": general_ranking_stability,
            "joint_method_score_and_ranking_equivalence_supported": (
                joint_supported
            ),
        },
        "claim": {
            "status": claim_status,
            "method_score_equivalence_supported": method_score_equivalence,
            "ranking_stability_supported": general_ranking_stability,
            "joint_supported": joint_supported,
            "boundary": (
                "This decision applies only to the frozen GenStereo/ZeroStereo "
                "panel, official_native versus common_input_512, the common "
                "832x480 PSNR/SSIM scorer, and the recorded scene-cluster "
                "panel. It does not establish arbitrary-resolution robustness "
                "or equivalence for other models, grids, crops, or latent sizes."
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution-decision", type=Path, required=True)
    parser.add_argument(
        "--expected-resolution-decision-sha256", required=True
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--failure-ledger", type=Path, required=True)
    parser.add_argument("--expected-failure-sha256", required=True)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = validate(
        resolution_decision=args.resolution_decision,
        input_csv=args.input_csv,
        expected_manifest=args.expected_manifest,
        failure_ledger=args.failure_ledger,
        config_json=args.config_json,
        expected_resolution_decision_sha256=(
            args.expected_resolution_decision_sha256
        ),
        expected_input_sha256=args.expected_input_sha256,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_failure_sha256=args.expected_failure_sha256,
        expected_config_sha256=args.expected_config_sha256,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(file_sha256(args.output_json))


if __name__ == "__main__":
    main()
