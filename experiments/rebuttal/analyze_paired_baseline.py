"""Analyze same-scene baseline response from complete, paired model outputs."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from analysis_core import (
    bootstrap_mean_ci,
    file_sha256,
    linear_slope,
    mean,
    spearman,
)


BIN_ORDER = ["[1,10)", "[10,30)", "[30,60)", "[60,100)", "[100,150]"]
BASE_COLUMNS = {
    "method",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
}


def _load_expected_manifest(path: Path | None) -> dict[str, dict[str, str]] | None:
    if path is None:
        return None
    expected: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "sample_id",
            "pair_id",
            "scene_label",
            "frame_index",
            "baseline_cm",
            "baseline_bin_cm",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Expected manifest is missing columns: {sorted(missing)}"
            )
        for row in reader:
            sample_id = row["sample_id"].strip()
            if not sample_id or sample_id in expected:
                raise ValueError(f"Duplicate/empty sample_id in manifest: {sample_id!r}")
            expected[sample_id] = row
    if not expected:
        raise ValueError("Expected manifest contains no rows")
    return expected


def _validate_metadata(
    row: dict[str, str],
    expected: dict[str, str] | None,
    *,
    row_number: int,
) -> None:
    if expected is None:
        return
    for field in (
        "pair_id",
        "scene_label",
        "frame_index",
        "baseline_bin_cm",
    ):
        if row[field].strip() != expected[field].strip():
            raise ValueError(
                f"Manifest mismatch at metric row {row_number}, field {field}: "
                f"{row[field]!r} != {expected[field]!r}"
            )
    if abs(float(row["baseline_cm"]) - float(expected["baseline_cm"])) > 1e-7:
        raise ValueError(f"Manifest baseline mismatch at metric row {row_number}")


def _load_rows(
    input_csv: Path,
    metric: str,
    expected_manifest: dict[str, dict[str, str]] | None,
) -> tuple[
    dict[str, dict[str, dict[str, object]]],
    dict[str, dict[str, object]],
]:
    by_method: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    sample_metadata: dict[str, dict[str, object]] = {}
    with input_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = (BASE_COLUMNS | {metric}) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            method = row["method"].strip()
            sample_id = row["sample_id"].strip()
            if not method or not sample_id:
                raise ValueError(f"Empty method/sample_id at row {row_number}")
            if sample_id in by_method[method]:
                raise ValueError(
                    f"Duplicate method/sample_id at row {row_number}: "
                    f"{method}/{sample_id}"
                )
            try:
                value = float(row[metric])
                baseline = float(row["baseline_cm"])
                frame_index = int(row["frame_index"])
            except ValueError as error:
                raise ValueError(f"Invalid numeric value at row {row_number}") from error
            if not math.isfinite(value) or not math.isfinite(baseline):
                raise ValueError(f"Non-finite value at row {row_number}")
            bin_name = row["baseline_bin_cm"].strip()
            if bin_name not in BIN_ORDER:
                raise ValueError(f"Unknown baseline bin at row {row_number}: {bin_name}")
            expected = (
                None
                if expected_manifest is None
                else expected_manifest.get(sample_id)
            )
            if expected_manifest is not None and expected is None:
                raise ValueError(f"Unexpected sample_id at row {row_number}: {sample_id}")
            _validate_metadata(row, expected, row_number=row_number)
            metadata = {
                "pair_id": row["pair_id"].strip(),
                "scene": row["scene_label"].strip(),
                "frame_index": frame_index,
                "baseline": baseline,
                "bin": bin_name,
            }
            prior = sample_metadata.get(sample_id)
            if prior is not None and prior != metadata:
                raise ValueError(f"Cross-method metadata mismatch for {sample_id}")
            sample_metadata[sample_id] = metadata
            by_method[method][sample_id] = {"value": value, **metadata}
    if not by_method:
        raise ValueError("Input CSV contains no metric rows")
    return by_method, sample_metadata


def _complete_sample_set(
    by_method: dict[str, dict[str, dict[str, object]]],
    expected_manifest: dict[str, dict[str, str]] | None,
    *,
    allow_incomplete: bool,
) -> tuple[list[str], list[str], dict[str, int]]:
    methods = sorted(by_method)
    sample_sets = {method: set(by_method[method]) for method in methods}
    expected_ids = (
        set(expected_manifest) if expected_manifest is not None else None
    )
    completeness = {method: len(sample_sets[method]) for method in methods}
    if not allow_incomplete:
        reference = expected_ids if expected_ids is not None else sample_sets[methods[0]]
        failures = {
            method: {
                "missing": len(reference - sample_sets[method]),
                "extra": len(sample_sets[method] - reference),
            }
            for method in methods
            if sample_sets[method] != reference
        }
        if failures:
            raise ValueError(f"Incomplete method outputs: {failures}")
        return methods, sorted(reference), completeness

    common = set.intersection(*(sample_sets[method] for method in methods))
    if expected_ids is not None:
        common &= expected_ids
    if not common:
        raise ValueError("No common sample_id intersection across methods")
    return methods, sorted(common), completeness


def _pair_level_values(
    by_method: dict[str, dict[str, dict[str, object]]],
    methods: list[str],
    sample_ids: list[str],
) -> dict[str, dict[str, dict[str, object]]]:
    grouped: dict[
        tuple[str, str], dict[str, object]
    ] = {}
    for method in methods:
        for sample_id in sample_ids:
            row = by_method[method][sample_id]
            key = (method, str(row["pair_id"]))
            entry = grouped.setdefault(
                key,
                {
                    "scene": row["scene"],
                    "bin": row["bin"],
                    "baseline": row["baseline"],
                    "values": [],
                },
            )
            for field in ("scene", "bin", "baseline"):
                if entry[field] != row[field]:
                    raise ValueError(f"Inconsistent pair metadata for {key}")
            entry["values"].append(float(row["value"]))

    result: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for (method, pair_id), entry in grouped.items():
        result[method][pair_id] = {
            "scene": entry["scene"],
            "bin": entry["bin"],
            "baseline": entry["baseline"],
            "value": mean(entry["values"]),
            "frame_count": len(entry["values"]),
        }
    pair_sets = {method: set(result[method]) for method in methods}
    if len({frozenset(values) for values in pair_sets.values()}) != 1:
        raise ValueError("Pair-level method sets differ after sample balancing")
    return result


def _scene_bin_values(
    pair_values: dict[str, dict[str, dict[str, object]]],
    methods: list[str],
) -> dict[str, dict[tuple[str, str], float]]:
    result: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    for method in methods:
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in pair_values[method].values():
            grouped[(str(row["scene"]), str(row["bin"]))].append(float(row["value"]))
        result[method] = {key: mean(values) for key, values in grouped.items()}
    return result


def _ci_excludes_zero(low: float, high: float) -> bool:
    return low > 0 or high < 0


def analyze(
    input_csv: Path,
    metric: str,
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
    expected = _load_expected_manifest(expected_path)
    by_method, _sample_metadata = _load_rows(input_csv, metric, expected)
    methods, sample_ids, completeness = _complete_sample_set(
        by_method, expected, allow_incomplete=allow_incomplete
    )
    pair_values = _pair_level_values(by_method, methods, sample_ids)
    scene_bin = _scene_bin_values(pair_values, methods)

    bin_summaries: list[dict[str, object]] = []
    rankings: dict[str, list[dict[str, object]]] = {}
    for bin_index, bin_name in enumerate(BIN_ORDER):
        scene_sets = [
            {scene for scene, row_bin in scene_bin[method] if row_bin == bin_name}
            for method in methods
        ]
        common_scenes = set.intersection(*scene_sets) if scene_sets else set()
        method_means: dict[str, float] = {}
        for method_index, method in enumerate(methods):
            values = [
                scene_bin[method][(scene, bin_name)]
                for scene in sorted(common_scenes)
            ]
            if not values:
                continue
            estimate, low, high = bootstrap_mean_ci(
                values,
                iterations=bootstrap_iterations,
                seed=seed + 100 * bin_index + method_index,
            )
            method_means[method] = estimate
            bin_summaries.append(
                {
                    "method": method,
                    "bin": bin_name,
                    "scene_count": len(values),
                    "mean": estimate,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
        ordered = sorted(
            method_means.items(),
            key=lambda item: item[1],
            reverse=higher_is_better,
        )
        rankings[bin_name] = [
            {"rank": rank + 1, "method": method, "mean": value}
            for rank, (method, value) in enumerate(ordered)
        ]

    slope_summaries: list[dict[str, object]] = []
    for method_index, method in enumerate(methods):
        points_by_scene: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for row in pair_values[method].values():
            points_by_scene[str(row["scene"])].append(
                (float(row["baseline"]), float(row["value"]))
            )
        slopes = []
        for points in points_by_scene.values():
            if len({point[0] for point in points}) < 2:
                continue
            slopes.append(
                linear_slope(
                    [point[0] for point in points],
                    [point[1] for point in points],
                )
            )
        if slopes:
            estimate, low, high = bootstrap_mean_ci(
                slopes,
                iterations=bootstrap_iterations,
                seed=seed + 5000 + method_index,
            )
            slope_summaries.append(
                {
                    "method": method,
                    "scene_count": len(slopes),
                    "mean_metric_change_per_cm": estimate,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )

    balanced_bin_comparisons: list[dict[str, object]] = []
    for comparison_index, (bin_a, bin_b) in enumerate(
        itertools.combinations(BIN_ORDER, 2)
    ):
        common_scenes = set.intersection(
            *[
                {
                    scene
                    for scene, row_bin in scene_bin[method]
                    if row_bin in {bin_a, bin_b}
                    and (scene, bin_a) in scene_bin[method]
                    and (scene, bin_b) in scene_bin[method]
                }
                for method in methods
            ]
        )
        if not common_scenes:
            continue
        ordered_scenes = sorted(common_scenes)
        means_a = {
            method: mean(scene_bin[method][(scene, bin_a)] for scene in ordered_scenes)
            for method in methods
        }
        means_b = {
            method: mean(scene_bin[method][(scene, bin_b)] for scene in ordered_scenes)
            for method in methods
        }
        pairwise = []
        for pair_index, (method_a, method_b) in enumerate(
            itertools.combinations(methods, 2)
        ):
            differences_a = [
                scene_bin[method_a][(scene, bin_a)]
                - scene_bin[method_b][(scene, bin_a)]
                for scene in ordered_scenes
            ]
            differences_b = [
                scene_bin[method_a][(scene, bin_b)]
                - scene_bin[method_b][(scene, bin_b)]
                for scene in ordered_scenes
            ]
            difference_in_differences = [
                value_b - value_a
                for value_a, value_b in zip(differences_a, differences_b)
            ]
            mean_a, low_a, high_a = bootstrap_mean_ci(
                differences_a,
                iterations=bootstrap_iterations,
                seed=seed + 10000 + 100 * comparison_index + 3 * pair_index,
            )
            mean_b, low_b, high_b = bootstrap_mean_ci(
                differences_b,
                iterations=bootstrap_iterations,
                seed=seed + 10001 + 100 * comparison_index + 3 * pair_index,
            )
            did, did_low, did_high = bootstrap_mean_ci(
                difference_in_differences,
                iterations=bootstrap_iterations,
                seed=seed + 10002 + 100 * comparison_index + 3 * pair_index,
            )
            sign_flip = mean_a * mean_b < 0
            pairwise.append(
                {
                    "method_a": method_a,
                    "method_b": method_b,
                    "bin_a_mean_difference": mean_a,
                    "bin_a_ci95": [low_a, high_a],
                    "bin_b_mean_difference": mean_b,
                    "bin_b_ci95": [low_b, high_b],
                    "difference_in_differences": did,
                    "difference_in_differences_ci95": [did_low, did_high],
                    "point_estimate_sign_flip": sign_flip,
                    "uncertainty_supported_sign_flip": (
                        sign_flip
                        and _ci_excludes_zero(low_a, high_a)
                        and _ci_excludes_zero(low_b, high_b)
                    ),
                }
            )
        rho = spearman(
            [means_a[method] for method in methods],
            [means_b[method] for method in methods],
            higher_is_better=higher_is_better,
        )
        balanced_bin_comparisons.append(
            {
                "bin_a": bin_a,
                "bin_b": bin_b,
                "common_scene_count": len(ordered_scenes),
                "balanced_method_means_bin_a": means_a,
                "balanced_method_means_bin_b": means_b,
                "spearman_rho": rho,
                "pairwise_method_contrasts": pairwise,
            }
        )

    return {
        "status": "balanced model-result analysis; wrapper provenance still requires review",
        "input_csv": str(input_csv),
        "input_csv_sha256": file_sha256(input_csv),
        "expected_manifest": None if expected_path is None else str(expected_path),
        "expected_manifest_sha256": (
            None if expected_path is None else file_sha256(expected_path)
        ),
        "metric": metric,
        "higher_is_better": higher_is_better,
        "allow_incomplete": allow_incomplete,
        "method_input_row_counts": completeness,
        "balanced_sample_count": len(sample_ids),
        "methods": methods,
        "aggregation": (
            "frames -> pair -> scene/bin; all methods use the same sample set; "
            "scenes are bootstrap units"
        ),
        "bootstrap_iterations": bootstrap_iterations,
        "seed": seed,
        "balanced_bin_summaries": bin_summaries,
        "within_scene_pair_slope_summaries": slope_summaries,
        "rankings_within_each_balanced_bin": rankings,
        "balanced_cross_bin_comparisons": balanced_bin_comparisons,
    }


def render_markdown(report: dict[str, object]) -> str:
    lines = [
        f"# Paired baseline analysis: {report['metric']}",
        "",
        f"- Input SHA-256: `{report['input_csv_sha256']}`",
        f"- Expected manifest SHA-256: `{report['expected_manifest_sha256']}`",
        f"- Balanced samples: {report['balanced_sample_count']}",
        f"- Methods: {', '.join(report['methods'])}",
        f"- Aggregation: {report['aggregation']}",
        "",
        "## Balanced scene-clustered bin means",
        "",
        "| Method | Bin (cm) | Scenes | Mean | 95% bootstrap CI |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["balanced_bin_summaries"]:
        lines.append(
            f"| {row['method']} | {row['bin']} | {row['scene_count']} | "
            f"{row['mean']:.6g} | [{row['ci95_low']:.6g}, {row['ci95_high']:.6g}] |"
        )
    lines.extend(
        [
            "",
            "## Within-scene pair slopes",
            "",
            "| Method | Scenes | Mean metric change / cm | 95% bootstrap CI |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in report["within_scene_pair_slope_summaries"]:
        lines.append(
            f"| {row['method']} | {row['scene_count']} | "
            f"{row['mean_metric_change_per_cm']:.6g} | "
            f"[{row['ci95_low']:.6g}, {row['ci95_high']:.6g}] |"
        )
    lines.extend(["", "## Balanced cross-bin method contrasts", ""])
    for comparison in report["balanced_cross_bin_comparisons"]:
        lines.append(
            f"### {comparison['bin_a']} vs {comparison['bin_b']} "
            f"({comparison['common_scene_count']} common scenes)"
        )
        lines.append("")
        for row in comparison["pairwise_method_contrasts"]:
            lines.append(
                f"- {row['method_a']} - {row['method_b']}: "
                f"{comparison['bin_a']} {row['bin_a_mean_difference']:.6g}, "
                f"{comparison['bin_b']} {row['bin_b_mean_difference']:.6g}; "
                f"DiD {row['difference_in_differences']:.6g} "
                f"[{row['difference_in_differences_ci95'][0]:.6g}, "
                f"{row['difference_in_differences_ci95'][1]:.6g}]; "
                f"uncertainty-supported sign flip = "
                f"`{row['uncertainty_supported_sign_flip']}`."
            )
        lines.append("")
    lines.extend(
        [
            "> A point-estimate sign change is not sufficient. Use a ranking-change "
            "claim only when the frozen manifest is complete and the paired common-scene "
            "uncertainty supports the stated contrast.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--metric", required=True)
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

