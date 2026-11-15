"""Compare method rankings across complete resolution/preprocessing variants."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from analysis_core import bootstrap_mean_ci, file_sha256, mean, spearman


BASE_COLUMNS = {"method", "variant", "sample_id", "scene_label"}


def _expected_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "sample_id" not in set(reader.fieldnames or []):
            raise ValueError("Expected manifest is missing sample_id")
        values = [row["sample_id"].strip() for row in reader]
    if not values or any(not value for value in values):
        raise ValueError("Expected manifest has no rows or an empty sample_id")
    if len(values) != len(set(values)):
        raise ValueError("Expected manifest has duplicate sample_id values")
    return set(values)


def _ci_excludes_zero(low: float, high: float) -> bool:
    return low > 0 or high < 0


def analyze(
    input_csv: Path,
    metric: str,
    reference_variant: str,
    *,
    higher_is_better: bool,
    bootstrap_iterations: int,
    seed: int,
    expected_manifest_path: Path | None = None,
    allow_incomplete: bool = False,
) -> dict[str, object]:
    input_csv = input_csv.resolve()
    expected_path = (
        None if expected_manifest_path is None else expected_manifest_path.resolve()
    )
    expected = _expected_ids(expected_path)
    rows: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    sample_scenes: dict[str, str] = {}
    with input_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = (BASE_COLUMNS | {metric}) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            variant = row["variant"].strip()
            sample_id = row["sample_id"].strip()
            scene = row["scene_label"].strip()
            if not method or not variant or not sample_id or not scene:
                raise ValueError(f"Empty identifier at row {row_number}")
            if expected is not None and sample_id not in expected:
                raise ValueError(f"Unexpected sample_id at row {row_number}: {sample_id}")
            try:
                value = float(row[metric])
            except ValueError as error:
                raise ValueError(f"Invalid {metric} at row {row_number}") from error
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {metric} at row {row_number}")
            key = (method, variant)
            if sample_id in rows[key]:
                raise ValueError(
                    f"Duplicate method/variant/sample_id at row {row_number}"
                )
            prior_scene = sample_scenes.get(sample_id)
            if prior_scene is not None and prior_scene != scene:
                raise ValueError(f"Scene mismatch for sample_id {sample_id}")
            sample_scenes[sample_id] = scene
            rows[key][sample_id] = value
    if not rows:
        raise ValueError("Input CSV contains no metric rows")

    methods = sorted({key[0] for key in rows})
    variants = sorted({key[1] for key in rows})
    if reference_variant not in variants:
        raise ValueError(
            f"Reference variant {reference_variant!r} not present; found {variants}"
        )
    expected_keys = {(method, variant) for method in methods for variant in variants}
    missing_keys = expected_keys - set(rows)
    if missing_keys:
        raise ValueError(f"Missing method/variant combinations: {sorted(missing_keys)}")

    sample_sets = {key: set(values) for key, values in rows.items()}
    target_ids = expected if expected is not None else sample_sets[next(iter(rows))]
    incomplete = {
        f"{method}/{variant}": {
            "missing": len(target_ids - sample_sets[(method, variant)]),
            "extra": len(sample_sets[(method, variant)] - target_ids),
        }
        for method, variant in sorted(expected_keys)
        if sample_sets[(method, variant)] != target_ids
    }
    if incomplete and not allow_incomplete:
        raise ValueError(f"Unbalanced method/variant sample sets: {incomplete}")
    common_ids = set.intersection(*(sample_sets[key] for key in sorted(expected_keys)))
    if expected is not None:
        common_ids &= expected
    if not common_ids:
        raise ValueError("No common sample_id intersection")
    balanced_ids = sorted(common_ids)

    scene_values: dict[tuple[str, str, str], float] = {}
    for method, variant in sorted(expected_keys):
        grouped: dict[str, list[float]] = defaultdict(list)
        for sample_id in balanced_ids:
            grouped[sample_scenes[sample_id]].append(rows[(method, variant)][sample_id])
        for scene, values in grouped.items():
            scene_values[(method, variant, scene)] = mean(values)
    scenes = sorted({key[2] for key in scene_values})

    method_means: dict[str, dict[str, float]] = defaultdict(dict)
    for variant in variants:
        for method in methods:
            method_means[variant][method] = mean(
                scene_values[(method, variant, scene)] for scene in scenes
            )

    rankings: dict[str, list[dict[str, object]]] = {}
    for variant in variants:
        ordered = sorted(
            method_means[variant].items(),
            key=lambda item: item[1],
            reverse=higher_is_better,
        )
        rankings[variant] = [
            {"rank": index + 1, "method": method, "mean": value}
            for index, (method, value) in enumerate(ordered)
        ]

    reference_means = method_means[reference_variant]
    variant_comparisons: list[dict[str, object]] = []
    pairwise_ordering: list[dict[str, object]] = []
    paired_deltas: list[dict[str, object]] = []
    for variant_index, variant in enumerate(variants):
        if variant == reference_variant:
            continue
        rho = spearman(
            [reference_means[method] for method in methods],
            [method_means[variant][method] for method in methods],
            higher_is_better=higher_is_better,
        )
        variant_comparisons.append(
            {
                "reference_variant": reference_variant,
                "candidate_variant": variant,
                "method_count": len(methods),
                "spearman_rho": rho,
                "low_information_warning": len(methods) <= 2,
            }
        )
        for method_index, method in enumerate(methods):
            deltas = [
                scene_values[(method, variant, scene)]
                - scene_values[(method, reference_variant, scene)]
                for scene in scenes
            ]
            estimate, low, high = bootstrap_mean_ci(
                deltas,
                iterations=bootstrap_iterations,
                seed=seed + 100 * variant_index + method_index,
            )
            paired_deltas.append(
                {
                    "method": method,
                    "reference_variant": reference_variant,
                    "candidate_variant": variant,
                    "scene_count": len(scenes),
                    "candidate_minus_reference": estimate,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
        for pair_index, (method_a, method_b) in enumerate(
            itertools.combinations(methods, 2)
        ):
            ref_differences = [
                scene_values[(method_a, reference_variant, scene)]
                - scene_values[(method_b, reference_variant, scene)]
                for scene in scenes
            ]
            candidate_differences = [
                scene_values[(method_a, variant, scene)]
                - scene_values[(method_b, variant, scene)]
                for scene in scenes
            ]
            difference_in_differences = [
                candidate - reference
                for reference, candidate in zip(
                    ref_differences, candidate_differences
                )
            ]
            ref_mean, ref_low, ref_high = bootstrap_mean_ci(
                ref_differences,
                iterations=bootstrap_iterations,
                seed=seed + 10000 + 10 * variant_index + 3 * pair_index,
            )
            candidate_mean, candidate_low, candidate_high = bootstrap_mean_ci(
                candidate_differences,
                iterations=bootstrap_iterations,
                seed=seed + 10001 + 10 * variant_index + 3 * pair_index,
            )
            did, did_low, did_high = bootstrap_mean_ci(
                difference_in_differences,
                iterations=bootstrap_iterations,
                seed=seed + 10002 + 10 * variant_index + 3 * pair_index,
            )
            sign_flip = ref_mean * candidate_mean < 0
            pairwise_ordering.append(
                {
                    "candidate_variant": variant,
                    "method_a": method_a,
                    "method_b": method_b,
                    "reference_mean_difference": ref_mean,
                    "reference_ci95": [ref_low, ref_high],
                    "candidate_mean_difference": candidate_mean,
                    "candidate_ci95": [candidate_low, candidate_high],
                    "difference_in_differences": did,
                    "difference_in_differences_ci95": [did_low, did_high],
                    "point_estimate_ordering_flip": sign_flip,
                    "uncertainty_supported_ordering_flip": (
                        sign_flip
                        and _ci_excludes_zero(ref_low, ref_high)
                        and _ci_excludes_zero(candidate_low, candidate_high)
                    ),
                }
            )

    return {
        "status": "balanced resolution/preprocessing analysis; wrapper controls require review",
        "input_csv": str(input_csv),
        "input_csv_sha256": file_sha256(input_csv),
        "expected_manifest": None if expected_path is None else str(expected_path),
        "expected_manifest_sha256": (
            None if expected_path is None else file_sha256(expected_path)
        ),
        "metric": metric,
        "higher_is_better": higher_is_better,
        "reference_variant": reference_variant,
        "allow_incomplete": allow_incomplete,
        "incomplete_sets_before_intersection": incomplete,
        "balanced_sample_count": len(balanced_ids),
        "balanced_scene_count": len(scenes),
        "methods": methods,
        "variants": variants,
        "aggregation": (
            "same sample_id panel for every method/variant; samples averaged "
            "within scene; scenes are bootstrap units"
        ),
        "bootstrap_iterations": bootstrap_iterations,
        "seed": seed,
        "rankings": rankings,
        "variant_rank_correlations": variant_comparisons,
        "paired_method_deltas": paired_deltas,
        "paired_method_ordering_contrasts": pairwise_ordering,
    }


def render_markdown(report: dict[str, object]) -> str:
    lines = [
        f"# Resolution ranking analysis: {report['metric']}",
        "",
        f"- Reference variant: `{report['reference_variant']}`",
        f"- Input SHA-256: `{report['input_csv_sha256']}`",
        f"- Expected manifest SHA-256: `{report['expected_manifest_sha256']}`",
        f"- Balanced samples/scenes: {report['balanced_sample_count']}/"
        f"{report['balanced_scene_count']}",
        f"- Aggregation: {report['aggregation']}",
        "",
        "## Rankings",
        "",
    ]
    for variant, rows in report["rankings"].items():
        ranking_text = ", ".join(
            f"{row['rank']}. {row['method']} ({row['mean']:.6g})" for row in rows
        )
        lines.append(f"- `{variant}`: {ranking_text}")
    lines.extend(
        [
            "",
            "## Paired method deltas",
            "",
            "| Method | Candidate variant | Scenes | Candidate - reference | 95% bootstrap CI |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in report["paired_method_deltas"]:
        lines.append(
            f"| {row['method']} | {row['candidate_variant']} | "
            f"{row['scene_count']} | {row['candidate_minus_reference']:.6g} | "
            f"[{row['ci95_low']:.6g}, {row['ci95_high']:.6g}] |"
        )
    lines.extend(["", "## Paired method-ordering contrasts", ""])
    for row in report["paired_method_ordering_contrasts"]:
        lines.append(
            f"- `{row['candidate_variant']}`, {row['method_a']} - "
            f"{row['method_b']}: reference "
            f"{row['reference_mean_difference']:.6g}, candidate "
            f"{row['candidate_mean_difference']:.6g}, DiD "
            f"{row['difference_in_differences']:.6g} "
            f"[{row['difference_in_differences_ci95'][0]:.6g}, "
            f"{row['difference_in_differences_ci95'][1]:.6g}], "
            f"uncertainty-supported flip = "
            f"`{row['uncertainty_supported_ordering_flip']}`."
        )
    lines.extend(
        [
            "",
            "> With only two methods, Spearman correlation is necessarily coarse "
            "(typically +1 or -1). Use paired method contrasts and their scene-level "
            "uncertainty as the primary evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--reference-variant", required=True)
    parser.add_argument("--expected-manifest", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--lower-is-better", action="store_true")
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(
        args.input_csv,
        args.metric,
        args.reference_variant,
        higher_is_better=not args.lower_is_better,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
        expected_manifest_path=args.expected_manifest,
        allow_incomplete=args.allow_incomplete,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()

