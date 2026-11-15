#!/usr/bin/env python3
"""Validate seeded method-level resolution equivalence for EXP-RES-METHOD-01."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import validate_resolution_decision as resolution
from analysis_core import file_sha256, mean, percentile
from resolution_seed import (
    BASE_SEEDS,
    EXPERIMENT_ID,
    SEED_DERIVATION,
)
from validate_method_score_equivalence import _load_extension


SCHEMA_VERSION = "stereogenbench-seeded-resolution-equivalence-v1"
VALIDATOR_VERSION = "1.0.0"
REQUIRED_METRIC_COLUMNS = {
    "method",
    "variant",
    "base_seed",
    "sample_id",
    "scene_label",
}
REQUIRED_FAILURE_COLUMNS = {
    "method",
    "variant",
    "base_seed",
    "sample_id",
    "stage",
    "error_type",
    "error",
}


def _checked_hash(path: Path, expected: str, label: str) -> str:
    return resolution._checked_hash(
        path.resolve(),
        expected,
        label,
        required=True,
    )


def _load_base_seeds(raw_config: dict[str, Any]) -> list[int]:
    values = resolution._require_list(
        raw_config.get("base_seeds"),
        "config.base_seeds",
    )
    seeds = [
        resolution._require_int(value, f"config.base_seeds[{index}]")
        for index, value in enumerate(values)
    ]
    if seeds != list(BASE_SEEDS):
        raise ValueError(f"config.base_seeds must equal {list(BASE_SEEDS)}")
    if len(seeds) != len(set(seeds)):
        raise ValueError("config.base_seeds contains duplicates")
    policy = resolution._require_mapping(
        raw_config.get("sample_seed_policy"),
        "config.sample_seed_policy",
    )
    if policy.get("expression") != (
        "SHA256(UTF8(experiment_id|base_seed|sample_id))"
    ):
        raise ValueError("config sample seed expression mismatch")
    if policy.get("bit_selection") != "first 31 bits, big-endian":
        raise ValueError("config sample seed bit selection mismatch")
    if policy.get("reset_frequency") != (
        "immediately before every sample inference"
    ):
        raise ValueError("config sample seed reset frequency mismatch")
    return seeds


def _load_seeded_metrics(
    path: Path,
    *,
    metrics: Iterable[str],
    expected_cells: set[tuple[str, str]],
    base_seeds: set[int],
    manifest: dict[str, str],
) -> dict[tuple[str, str, int, str], dict[str, float]]:
    metric_names = list(metrics)
    rows: dict[tuple[str, str, int, str], dict[str, float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = (
            REQUIRED_METRIC_COLUMNS | set(metric_names)
        ) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Seeded metric CSV is missing columns: {sorted(missing)}"
            )
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            variant = row["variant"].strip()
            if (method, variant) not in expected_cells:
                raise ValueError(f"Unexpected metric cell at row {row_number}")
            try:
                base_seed = int(row["base_seed"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid base_seed at metric row {row_number}"
                ) from error
            if base_seed not in base_seeds:
                raise ValueError(f"Unexpected base_seed at row {row_number}")
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if sample_id not in manifest:
                raise ValueError(f"Unknown sample_id at row {row_number}")
            if scene != manifest[sample_id]:
                raise ValueError(f"Scene mismatch at row {row_number}")
            key = (method, variant, base_seed, sample_id)
            if key in rows:
                raise ValueError(f"Duplicate seeded metric row: {key}")
            values: dict[str, float] = {}
            for metric in metric_names:
                try:
                    value = float(row[metric])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid {metric} at row {row_number}"
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(
                        f"Nonfinite {metric} at row {row_number}"
                    )
                values[metric] = value
            rows[key] = values
    if not rows:
        raise ValueError("Seeded metric CSV contains no rows")
    return rows


def _load_failure_keys(
    path: Path,
    *,
    expected_keys: set[tuple[str, str, int, str]],
    success_keys: set[tuple[str, str, int, str]],
) -> set[tuple[str, str, int, str]]:
    keys: set[tuple[str, str, int, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_FAILURE_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Failure ledger is missing columns: {sorted(missing)}"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                key = (
                    row["method"].strip(),
                    row["variant"].strip(),
                    int(row["base_seed"]),
                    row["sample_id"].strip(),
                )
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Malformed failure-ledger key at row {row_number}"
                ) from error
            if key not in expected_keys:
                raise ValueError(
                    f"Unexpected failure-ledger key at row {row_number}"
                )
            if key in success_keys:
                raise ValueError(
                    f"Failure ledger overlaps a success at row {row_number}"
                )
            if key in keys:
                raise ValueError(
                    f"Duplicate failure-ledger key at row {row_number}"
                )
            if not row["stage"].strip() or not row["error_type"].strip():
                raise ValueError(
                    f"Incomplete failure-ledger row at {row_number}"
                )
            keys.add(key)
    return keys


def _cell_sample_ids(
    rows: dict[tuple[str, str, int, str], dict[str, float]],
    method: str,
    variant: str,
    base_seed: int,
) -> set[str]:
    return {
        sample_id
        for row_method, row_variant, row_seed, sample_id in rows
        if (row_method, row_variant, row_seed)
        == (method, variant, base_seed)
    }


def _aggregate_scene_effects(
    *,
    sample_ids: set[str],
    manifest: dict[str, str],
    value_for_sample,
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for sample_id in sorted(sample_ids):
        grouped[manifest[sample_id]].append(value_for_sample(sample_id))
    return {
        scene: mean(values) for scene, values in sorted(grouped.items())
    }


def _two_way_paired_bootstrap(
    values: dict[int, dict[str, float]],
    *,
    iterations: int,
    seed: int,
    tail_alpha: float,
    minimum_scenes: int,
) -> dict[str, Any]:
    seeds = sorted(values)
    if not seeds:
        raise ValueError("Two-way bootstrap requires seeds")
    common_scenes = sorted(
        set.intersection(*(set(values[item]) for item in seeds))
    )
    if len(common_scenes) < minimum_scenes:
        return {
            "estimate": None,
            "ci": None,
            "common_scene_count": len(common_scenes),
            "per_seed_estimates": {},
        }
    estimate = mean(
        values[base_seed][scene]
        for base_seed in seeds
        for scene in common_scenes
    )
    per_seed = {
        str(base_seed): mean(
            values[base_seed][scene] for scene in common_scenes
        )
        for base_seed in seeds
    }
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        sampled_seeds = [seeds[rng.randrange(len(seeds))] for _ in seeds]
        sampled_scenes = [
            common_scenes[rng.randrange(len(common_scenes))]
            for _ in common_scenes
        ]
        draws.append(
            mean(
                values[base_seed][scene]
                for base_seed in sampled_seeds
                for scene in sampled_scenes
            )
        )
    draws.sort()
    return {
        "estimate": estimate,
        "ci": [
            percentile(draws, tail_alpha),
            percentile(draws, 1.0 - tail_alpha),
        ],
        "common_scene_count": len(common_scenes),
        "per_seed_estimates": per_seed,
    }


def _equivalent(result: dict[str, Any], margin: float) -> bool:
    ci = result["ci"]
    return ci is not None and ci[0] > -margin and ci[1] < margin


def _ci_supports_nonzero(result: dict[str, Any]) -> bool:
    ci = result["ci"]
    estimate = result["estimate"]
    return (
        ci is not None
        and estimate is not None
        and ((estimate > 0.0 and ci[0] > 0.0) or (estimate < 0.0 and ci[1] < 0.0))
    )


def validate(
    *,
    input_csv: Path,
    expected_manifest: Path,
    failure_ledger: Path,
    config_json: Path,
    expected_input_sha256: str,
    expected_manifest_sha256: str,
    expected_failure_sha256: str,
    expected_config_sha256: str,
) -> dict[str, Any]:
    input_sha = _checked_hash(
        input_csv, expected_input_sha256, "seeded metric CSV"
    )
    manifest_sha = _checked_hash(
        expected_manifest,
        expected_manifest_sha256,
        "expected manifest",
    )
    failure_sha = _checked_hash(
        failure_ledger,
        expected_failure_sha256,
        "failure ledger",
    )
    config, config_sha = resolution._load_and_validate_config(
        config_json.resolve(),
        expected_sha256=expected_config_sha256,
    )
    if config["experiment_id"] != EXPERIMENT_ID:
        raise ValueError("Seeded validator experiment_id mismatch")
    if config["study_scope"] != resolution.METHOD_LEVEL_STUDY_SCOPE:
        raise ValueError("Seeded validator requires method-level Stage B")
    raw_config = resolution._load_json_object(
        config_json.resolve(), "resolution config"
    )
    base_seeds = _load_base_seeds(raw_config)
    extension = _load_extension(raw_config, config=config)
    manifest = resolution._load_manifest(expected_manifest.resolve())
    if raw_config.get("panel_rows") != len(manifest):
        raise ValueError("config.panel_rows does not match manifest")
    manifest_scenes = set(manifest.values())
    if raw_config.get("panel_scenes") != len(manifest_scenes):
        raise ValueError("config.panel_scenes does not match manifest")

    expected_cells = set(config["expected_cells"])
    expected_keys = {
        (method, variant, base_seed, sample_id)
        for method, variant in expected_cells
        for base_seed in base_seeds
        for sample_id in manifest
    }
    rows = _load_seeded_metrics(
        input_csv.resolve(),
        metrics=config["metrics"],
        expected_cells=expected_cells,
        base_seeds=set(base_seeds),
        manifest=manifest,
    )
    success_keys = set(rows)
    if not success_keys <= expected_keys:
        raise ValueError("Seeded metric keys exceed the frozen Cartesian panel")
    failure_keys = _load_failure_keys(
        failure_ledger.resolve(),
        expected_keys=expected_keys,
        success_keys=success_keys,
    )
    ledger_complete = success_keys | failure_keys == expected_keys

    cell_coverage = []
    for method, variant in sorted(expected_cells):
        for base_seed in base_seeds:
            samples = _cell_sample_ids(
                rows, method, variant, base_seed
            )
            scenes = {manifest[sample_id] for sample_id in samples}
            cell_coverage.append(
                {
                    "method": method,
                    "variant": variant,
                    "base_seed": base_seed,
                    "success_count": len(samples),
                    "expected_count": len(manifest),
                    "sample_coverage": len(samples) / len(manifest),
                    "scene_count": len(scenes),
                    "expected_scene_count": len(manifest_scenes),
                    "scene_coverage": len(scenes) / len(manifest_scenes),
                }
            )
    coverage_pass = all(
        item["sample_coverage"] >= config["minimum_coverage"]
        and item["scene_coverage"] >= config["minimum_scene_coverage"]
        for item in cell_coverage
    )

    method_results = []
    method_per_test_alpha = (
        extension["family_alpha"] / extension["test_count"]
    )
    method_tail_alpha = method_per_test_alpha / 2.0
    for index, contrast in enumerate(extension["contrasts"]):
        method = contrast["method"]
        metric = contrast["metric"]
        reference = contrast["reference_variant"]
        candidate = contrast["candidate_variant"]
        effects: dict[int, dict[str, float]] = {}
        per_seed_common_samples: dict[str, int] = {}
        for base_seed in base_seeds:
            common = _cell_sample_ids(
                rows, method, reference, base_seed
            ) & _cell_sample_ids(rows, method, candidate, base_seed)
            per_seed_common_samples[str(base_seed)] = len(common)
            effects[base_seed] = _aggregate_scene_effects(
                sample_ids=common,
                manifest=manifest,
                value_for_sample=lambda sample_id, s=base_seed: (
                    rows[(method, candidate, s, sample_id)][metric]
                    - rows[(method, reference, s, sample_id)][metric]
                ),
            )
        bootstrap = _two_way_paired_bootstrap(
            effects,
            iterations=config["bootstrap_iterations"],
            seed=config["seed"] + 40000 + index,
            tail_alpha=method_tail_alpha,
            minimum_scenes=config["minimum_common_scenes"],
        )
        method_results.append(
            {
                **contrast,
                "effect_definition": "candidate_variant - reference_variant",
                "per_seed_common_sample_count": per_seed_common_samples,
                "two_way_cluster_unit": "base_seed x scene",
                "per_test_alpha": method_per_test_alpha,
                "tail_alpha": method_tail_alpha,
                "confidence_level": 1.0 - method_per_test_alpha,
                "estimate": bootstrap["estimate"],
                "multiplicity_adjusted_ci": bootstrap["ci"],
                "common_scene_count": bootstrap["common_scene_count"],
                "per_seed_estimates": bootstrap["per_seed_estimates"],
                "equivalence_supported": _equivalent(
                    bootstrap,
                    contrast["equivalence_margin"],
                ),
            }
        )

    primary_count = len(config["primary_contrasts"])
    if primary_count < 1:
        raise ValueError("No cross-method primary contrasts configured")
    ranking_test_count = 3 * primary_count
    ranking_per_test_alpha = min(
        config["families"][contrast["family"]]["alpha"]
        / ranking_test_count
        for contrast in config["primary_contrasts"]
    )
    ranking_tail_alpha = ranking_per_test_alpha / 2.0
    ranking_results = []
    for index, contrast in enumerate(config["primary_contrasts"]):
        method_a = contrast["method_a"]
        method_b = contrast["method_b"]
        metric = contrast["metric"]
        reference = contrast["reference_variant"]
        candidate = contrast["candidate_variant"]
        effects: dict[int, dict[str, float]] = {}
        reference_gaps: dict[int, dict[str, float]] = {}
        candidate_gaps: dict[int, dict[str, float]] = {}
        per_seed_common_samples: dict[str, int] = {}
        for base_seed in base_seeds:
            common = set(manifest)
            for method in (method_a, method_b):
                for variant in (reference, candidate):
                    common &= _cell_sample_ids(
                        rows, method, variant, base_seed
                    )
            per_seed_common_samples[str(base_seed)] = len(common)
            reference_gaps[base_seed] = _aggregate_scene_effects(
                sample_ids=common,
                manifest=manifest,
                value_for_sample=lambda sample_id, s=base_seed: (
                    rows[(method_a, reference, s, sample_id)][metric]
                    - rows[(method_b, reference, s, sample_id)][metric]
                ),
            )
            candidate_gaps[base_seed] = _aggregate_scene_effects(
                sample_ids=common,
                manifest=manifest,
                value_for_sample=lambda sample_id, s=base_seed: (
                    rows[(method_a, candidate, s, sample_id)][metric]
                    - rows[(method_b, candidate, s, sample_id)][metric]
                ),
            )
            effects[base_seed] = {
                scene: (
                    candidate_gaps[base_seed][scene]
                    - reference_gaps[base_seed][scene]
                )
                for scene in (
                    set(reference_gaps[base_seed])
                    & set(candidate_gaps[base_seed])
                )
            }
        bootstrap_seed = config["seed"] + 50000 + 3 * index
        reference_bootstrap = _two_way_paired_bootstrap(
            reference_gaps,
            iterations=config["bootstrap_iterations"],
            seed=bootstrap_seed,
            tail_alpha=ranking_tail_alpha,
            minimum_scenes=config["minimum_common_scenes"],
        )
        candidate_bootstrap = _two_way_paired_bootstrap(
            candidate_gaps,
            iterations=config["bootstrap_iterations"],
            seed=bootstrap_seed + 1,
            tail_alpha=ranking_tail_alpha,
            minimum_scenes=config["minimum_common_scenes"],
        )
        bootstrap = _two_way_paired_bootstrap(
            effects,
            iterations=config["bootstrap_iterations"],
            seed=bootstrap_seed + 2,
            tail_alpha=ranking_tail_alpha,
            minimum_scenes=config["minimum_common_scenes"],
        )
        if not (
            reference_bootstrap["common_scene_count"]
            == candidate_bootstrap["common_scene_count"]
            == bootstrap["common_scene_count"]
        ):
            raise ValueError("Ranking endpoint/DiD scene panels differ")
        reference_gap = reference_bootstrap["estimate"]
        candidate_gap = candidate_bootstrap["estimate"]
        same_nonzero_ordering = (
            reference_gap is not None
            and candidate_gap is not None
            and reference_gap != 0.0
            and candidate_gap != 0.0
            and (reference_gap > 0) == (candidate_gap > 0)
        )
        reference_sign_supported = _ci_supports_nonzero(
            reference_bootstrap
        )
        candidate_sign_supported = _ci_supports_nonzero(
            candidate_bootstrap
        )
        did_sign_supported = _ci_supports_nonzero(bootstrap)
        same_supported_ordering = (
            same_nonzero_ordering
            and reference_sign_supported
            and candidate_sign_supported
        )
        point_reversal = (
            reference_gap is not None
            and candidate_gap is not None
            and reference_gap * candidate_gap < 0.0
        )
        uncertainty_supported_reversal = (
            point_reversal
            and reference_sign_supported
            and candidate_sign_supported
            and did_sign_supported
        )
        equivalent = _equivalent(
            bootstrap,
            contrast["equivalence_margin"],
        )
        stability_supported = equivalent and same_supported_ordering
        gap_instability = not equivalent
        ordering_uncertain = (
            equivalent
            and not stability_supported
            and not uncertainty_supported_reversal
        )
        if uncertainty_supported_reversal:
            ordering_status = "UNCERTAINTY_SUPPORTED_REVERSAL"
        elif stability_supported:
            ordering_status = "SUPPORTED_STABILITY"
        elif point_reversal:
            ordering_status = "POINT_REVERSAL_UNSUPPORTED"
        elif gap_instability:
            ordering_status = "GAP_INSTABILITY"
        else:
            ordering_status = "ORDERING_UNCERTAIN"
        ranking_results.append(
            {
                **contrast,
                "effect_definition": (
                    "(method_a - method_b)_candidate - "
                    "(method_a - method_b)_reference"
                ),
                "per_seed_common_sample_count": per_seed_common_samples,
                "two_way_cluster_unit": "base_seed x scene",
                "per_test_alpha": ranking_per_test_alpha,
                "tail_alpha": ranking_tail_alpha,
                "confidence_level": 1.0 - ranking_per_test_alpha,
                "reference_gap_estimate": reference_gap,
                "reference_gap_multiplicity_adjusted_ci": (
                    reference_bootstrap["ci"]
                ),
                "reference_gap_sign_supported": (
                    reference_sign_supported
                ),
                "candidate_gap_estimate": candidate_gap,
                "candidate_gap_multiplicity_adjusted_ci": (
                    candidate_bootstrap["ci"]
                ),
                "candidate_gap_sign_supported": (
                    candidate_sign_supported
                ),
                "estimate": bootstrap["estimate"],
                "multiplicity_adjusted_ci": bootstrap["ci"],
                "did_sign_supported": did_sign_supported,
                "common_scene_count": bootstrap["common_scene_count"],
                "per_seed_estimates": bootstrap["per_seed_estimates"],
                "reference_per_seed_estimates": (
                    reference_bootstrap["per_seed_estimates"]
                ),
                "candidate_per_seed_estimates": (
                    candidate_bootstrap["per_seed_estimates"]
                ),
                "gap_equivalence_supported": equivalent,
                "same_nonzero_ordering": same_nonzero_ordering,
                "same_supported_ordering": same_supported_ordering,
                "point_reversal": point_reversal,
                "uncertainty_supported_reversal": (
                    uncertainty_supported_reversal
                ),
                "gap_instability": gap_instability,
                "ordering_uncertain": ordering_uncertain,
                "ordering_status": ordering_status,
                "ranking_stability_supported": stability_supported,
            }
        )

    method_equivalence = all(
        result["equivalence_supported"] for result in method_results
    )
    ranking_stability = all(
        result["ranking_stability_supported"] for result in ranking_results
    )
    any_point_reversal = any(
        result["point_reversal"] for result in ranking_results
    )
    any_uncertainty_supported_reversal = any(
        result["uncertainty_supported_reversal"]
        for result in ranking_results
    )
    any_gap_instability = any(
        result["gap_instability"] for result in ranking_results
    )
    any_ordering_uncertain = any(
        result["ordering_uncertain"] for result in ranking_results
    )
    joint = (
        ledger_complete
        and coverage_pass
        and method_equivalence
        and ranking_stability
    )
    if not ledger_complete or not coverage_pass:
        status = "PARTIAL"
    elif any_uncertainty_supported_reversal:
        status = "SEEDED_RANKING_REVERSAL_SUPPORTED"
    elif joint:
        status = "SEEDED_METHOD_AND_RANKING_EQUIVALENCE_SUPPORTED"
    else:
        status = "EQUIVALENCE_NOT_SUPPORTED"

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
            "seeded_metric_csv_sha256": input_sha,
            "expected_manifest_sha256": manifest_sha,
            "failure_ledger_sha256": failure_sha,
            "config_json_sha256": config_sha,
        },
        "configuration": {
            "experiment_id": EXPERIMENT_ID,
            "base_seeds": base_seeds,
            "seed_derivation": SEED_DERIVATION,
            "panel_rows_per_cell_seed": len(manifest),
            "expected_cell_seed_sample_count": len(expected_keys),
            "bootstrap_iterations": config["bootstrap_iterations"],
            "aggregation_order": (
                "paired samples -> mean within each base_seed x scene -> "
                "two-way paired bootstrap across base seeds and scenes"
            ),
        },
        "completeness": {
            "failure_ledger_complete": ledger_complete,
            "success_count": len(success_keys),
            "failure_count": len(failure_keys),
            "expected_count": len(expected_keys),
            "coverage_pass": coverage_pass,
            "cells": cell_coverage,
        },
        "method_score_equivalence": {
            "family_alpha": extension["family_alpha"],
            "multiplicity": extension["multiplicity"],
            "test_count": extension["test_count"],
            "per_test_alpha": method_per_test_alpha,
            "per_tail_alpha": method_tail_alpha,
            "contrasts": method_results,
        },
        "cross_method_ranking_gap": {
            "family_alpha": min(
                config["families"][contrast["family"]]["alpha"]
                for contrast in config["primary_contrasts"]
            ),
            "multiplicity": "bonferroni",
            "primary_contrast_count": primary_count,
            "tests_per_contrast": 3,
            "test_count": ranking_test_count,
            "per_test_alpha": ranking_per_test_alpha,
            "per_tail_alpha": ranking_tail_alpha,
            "contrasts": ranking_results,
        },
        "decision_flags": {
            "method_score_equivalence_supported": method_equivalence,
            "cross_method_ranking_stability_supported": ranking_stability,
            "any_point_reversal": any_point_reversal,
            "any_uncertainty_supported_reversal": (
                any_uncertainty_supported_reversal
            ),
            "any_gap_instability": any_gap_instability,
            "any_ordering_uncertain": any_ordering_uncertain,
            "joint_supported": joint,
        },
        "claim": {
            "status": status,
            "joint_supported": joint,
            "boundary": (
                "The decision is limited to GenStereo v2.1 and ZeroStereo, "
                "official_native versus common_input_512 (an explicit "
                "non-official model.cfg override for GenStereo v2.1 and a "
                "non-default, architecture-compatible common-input path for "
                "ZeroStereo), the three frozen sample-ID-derived seed "
                "panels, the 833-row frame-40 manifest, and the common 832x480 "
                "PSNR/SSIM scorer. It does not establish a pure causal effect "
                "of resolution or robustness at arbitrary resolutions."
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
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
        input_csv=args.input_csv,
        expected_manifest=args.expected_manifest,
        failure_ledger=args.failure_ledger,
        config_json=args.config_json,
        expected_input_sha256=args.expected_input_sha256,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_failure_sha256=args.expected_failure_sha256,
        expected_config_sha256=args.expected_config_sha256,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(file_sha256(args.output_json))


if __name__ == "__main__":
    main()
