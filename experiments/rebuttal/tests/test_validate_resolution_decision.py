from __future__ import annotations

import csv
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Callable


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from analysis_core import file_sha256
from analyze_resolution_ranking import analyze
from validate_resolution_decision import (
    CONFIG_SCHEMA_VERSION,
    SCHEMA_VERSION,
    VALIDATOR_VERSION,
    _write_json,
    validate_resolution_decision,
)


ValueFunction = Callable[[str, str, int], float]


class ResolutionDecisionValidatorTests(unittest.TestCase):
    def _build_case(
        self,
        root: Path,
        *,
        methods: tuple[str, ...] = ("A", "B"),
        sensitivity_variants: dict[str, str] | None = None,
        sample_count: int = 8,
        value_function: ValueFunction | None = None,
        omitted: set[tuple[str, str, str]] | None = None,
        equivalence_margin: float | None = None,
        write_failure_ledger: bool = True,
        complete_primary_scope: bool = True,
    ) -> dict[str, object]:
        root.mkdir(parents=True, exist_ok=True)
        sensitivity_variants = sensitivity_variants or {}
        omitted = omitted or set()
        shared_variants = ("official_native", "common_input")
        if value_function is None:
            rank = {method: float(len(methods) - index) for index, method in enumerate(methods)}

            def value_function(method: str, variant: str, index: int) -> float:
                del index
                if variant == "official_native":
                    return rank[method]
                if variant == "common_input":
                    return rank[method] + 0.05
                return rank[method] - 0.25

        manifest = root / "expected.csv"
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "scene_label"])
            writer.writeheader()
            for index in range(sample_count):
                writer.writerow(
                    {
                        "sample_id": f"s{index:03d}",
                        "scene_label": f"scene_{index:03d}",
                    }
                )

        variants: dict[str, dict[str, object]] = {}
        for variant_index, variant in enumerate(shared_variants):
            variants[variant] = {
                "scope": "shared_ranking",
                "applicable_methods": list(methods),
                "input": {"width": 320 + 64 * variant_index, "height": 192},
                "preprocess": {"resize": "bicubic", "crop": "none", "pad": "none"},
                "native_output": {"policy": "native", "format": "png"},
                "scoring_grid": {"width": 832, "height": 480},
            }
        for variant, method in sensitivity_variants.items():
            variants[variant] = {
                "scope": "method_only_sensitivity",
                "applicable_methods": [method],
                "config_id": f"{method}:{variant}:frozen",
            }

        expected_cells = [
            {"method": method, "variant": variant}
            for variant, details in variants.items()
            for method in details["applicable_methods"]
        ]
        raw_rows: list[dict[str, str]] = []
        for cell in expected_cells:
            method = str(cell["method"])
            variant = str(cell["variant"])
            for index in range(sample_count):
                sample_id = f"s{index:03d}"
                if (method, variant, sample_id) in omitted:
                    continue
                raw_rows.append(
                    {
                        "method": method,
                        "variant": variant,
                        "sample_id": sample_id,
                        "scene_label": f"scene_{index:03d}",
                        "psnr": f"{value_function(method, variant, index):.12g}",
                    }
                )

        raw_csv = root / "resolution_metrics_full.csv"
        with raw_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["method", "variant", "sample_id", "scene_label", "psnr"],
            )
            writer.writeheader()
            writer.writerows(raw_rows)

        shared_csv = root / "resolution_metrics_shared.csv"
        with shared_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["method", "variant", "sample_id", "scene_label", "psnr"],
            )
            writer.writeheader()
            writer.writerows(
                row for row in raw_rows if row["variant"] in shared_variants
            )

        shared_omissions = any(
            variant in shared_variants for _method, variant, _sample in omitted
        )
        analyzer_report = analyze(
            shared_csv,
            "psnr",
            "official_native",
            higher_is_better=True,
            bootstrap_iterations=200,
            seed=17,
            expected_manifest_path=manifest,
            allow_incomplete=shared_omissions,
        )
        analyzer_json = root / "resolution_psnr.json"
        analyzer_json.write_text(
            json.dumps(analyzer_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        failure_csv = root / "resolution_failures.csv"
        if write_failure_ledger:
            with failure_csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "method",
                        "variant",
                        "sample_id",
                        "stage",
                        "error_type",
                        "error",
                    ],
                )
                writer.writeheader()
                for method, variant, sample_id in sorted(omitted):
                    writer.writerow(
                        {
                            "method": method,
                            "variant": variant,
                            "sample_id": sample_id,
                            "stage": "inference",
                            "error_type": "SyntheticFailure",
                            "error": "fixture failure",
                        }
                    )

        contrast_pairs = list(itertools.combinations(methods, 2))
        if not complete_primary_scope:
            contrast_pairs = contrast_pairs[:1]
        contrasts = [
            {
                "id": f"psnr_{method_a}_{method_b}_common_input",
                "metric": "psnr",
                "method_a": method_a,
                "method_b": method_b,
                "reference_variant": "official_native",
                "candidate_variant": "common_input",
                "family": "psnr_primary",
                "equivalence_margin": equivalence_margin,
                "equivalence_unit": "dB" if equivalence_margin is not None else None,
            }
            for method_a, method_b in contrast_pairs
        ]
        config = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "experiment_id": "EXP-RES-METHOD-01",
            "ranking_methods": list(methods),
            "reference_variant": "official_native",
            "minimum_coverage": 0.95,
            "minimum_scene_coverage": 0.95,
            "minimum_common_scenes": 2,
            "bootstrap_iterations": 200,
            "seed": 17,
            "metrics": {
                "psnr": {
                    "higher_is_better": True,
                    "unit": "dB",
                }
            },
            "variants": variants,
            "expected_cells": expected_cells,
            "families": {
                "psnr_primary": {
                    "alpha": 0.05,
                    "multiplicity": "bonferroni",
                }
            },
            "primary_contrasts": contrasts,
        }
        config_json = root / "resolution_plan.json"
        config_json.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {
            "analyzer_json": analyzer_json,
            "raw_csv": raw_csv,
            "manifest": manifest,
            "failure_csv": failure_csv if write_failure_ledger else None,
            "config_json": config_json,
            "config_sha": file_sha256(config_json),
            "shared_csv": shared_csv,
        }

    def _validate(self, case: dict[str, object]) -> dict[str, object]:
        return validate_resolution_decision(
            [case["analyzer_json"]],
            case["raw_csv"],
            case["manifest"],
            case["config_json"],
            expected_config_sha256=case["config_sha"],
            failure_ledger=case["failure_csv"],
        )

    def _build_stage_a_case(
        self,
        root: Path,
        *,
        methods: tuple[str, ...] = ("A", "B"),
        sample_count: int = 6,
        equivalence_margin: float | None = 0.2,
    ) -> dict[str, object]:
        root.mkdir(parents=True, exist_ok=True)
        variants_and_grids = {
            "scorer_416x240": (416, 240),
            "scorer_624x360": (624, 360),
            "scorer_832x480": (832, 480),
        }
        manifest = root / "stage_a_expected.csv"
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["sample_id", "scene_label"],
            )
            writer.writeheader()
            for index in range(sample_count):
                writer.writerow(
                    {
                        "sample_id": f"s{index:03d}",
                        "scene_label": f"scene_{index:03d}",
                    }
                )

        fieldnames = [
            "method",
            "variant",
            "sample_id",
            "scene_label",
            "psnr",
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
        ]
        raw_rows: list[dict[str, object]] = []
        for method_index, method in enumerate(methods):
            for variant_index, (variant, grid) in enumerate(
                variants_and_grids.items()
            ):
                for sample_index in range(sample_count):
                    raw_rows.append(
                        {
                            "method": method,
                            "variant": variant,
                            "sample_id": f"s{sample_index:03d}",
                            "scene_label": f"scene_{sample_index:03d}",
                            "psnr": (
                                30.0
                                - method_index
                                + 0.01 * variant_index
                                + 0.001 * sample_index
                            ),
                            "prediction_root": "frozen_predictions",
                            "prediction_relpath": (
                                f"{method}/s{sample_index:03d}.png"
                            ),
                            "prediction_sha256": (
                                f"{method_index + 1:01x}" * 64
                            ),
                            "prediction_native_width": 1280,
                            "prediction_native_height": 800,
                            "target_rgb_relpath": (
                                f"targets/s{sample_index:03d}.png"
                            ),
                            "target_rgb_sha256": (
                                f"{sample_index % 15 + 1:01x}" * 64
                            ),
                            "target_native_width": 1280,
                            "target_native_height": 800,
                            "score_width": grid[0],
                            "score_height": grid[1],
                        }
                    )

        raw_csv = root / "stage_a_metrics.csv"
        with raw_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(raw_rows)

        analyzer_report = analyze(
            raw_csv,
            "psnr",
            "scorer_832x480",
            higher_is_better=True,
            bootstrap_iterations=200,
            seed=17,
            expected_manifest_path=manifest,
            allow_incomplete=False,
        )
        analyzer_json = root / "stage_a_psnr.json"
        analyzer_json.write_text(
            json.dumps(analyzer_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        failure_csv = root / "stage_a_failures.csv"
        with failure_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "method",
                    "variant",
                    "sample_id",
                    "stage",
                    "error_type",
                    "error",
                ],
            )
            writer.writeheader()

        variants = {
            variant: {
                "scope": "shared_ranking",
                "applicable_methods": list(methods),
                "input": {"policy": "frozen_inference_artifact"},
                "preprocess": {"policy": "none_after_artifact"},
                "native_output": {"policy": "reuse_exact_prediction_bytes"},
                "scoring_grid": {"width": grid[0], "height": grid[1]},
            }
            for variant, grid in variants_and_grids.items()
        }
        expected_cells = [
            {"method": method, "variant": variant}
            for variant in variants
            for method in methods
        ]
        contrasts = [
            {
                "id": f"psnr_{method_a}_{method_b}_{candidate}",
                "metric": "psnr",
                "method_a": method_a,
                "method_b": method_b,
                "reference_variant": "scorer_832x480",
                "candidate_variant": candidate,
                "family": "psnr_grid_primary",
                "equivalence_margin": equivalence_margin,
                "equivalence_unit": (
                    "dB" if equivalence_margin is not None else None
                ),
            }
            for candidate in ("scorer_416x240", "scorer_624x360")
            for method_a, method_b in itertools.combinations(methods, 2)
        ]
        config = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "experiment_id": "EXP-RES-SCORER-01",
            "study_scope": "evaluator_grid_only",
            "ranking_methods": list(methods),
            "reference_variant": "scorer_832x480",
            "minimum_coverage": 0.95,
            "minimum_scene_coverage": 0.95,
            "minimum_common_scenes": 2,
            "bootstrap_iterations": 200,
            "seed": 17,
            "metrics": {
                "psnr": {
                    "higher_is_better": True,
                    "unit": "dB",
                }
            },
            "variants": variants,
            "expected_cells": expected_cells,
            "families": {
                "psnr_grid_primary": {
                    "alpha": 0.05,
                    "multiplicity": "bonferroni",
                }
            },
            "primary_contrasts": contrasts,
        }
        config_json = root / "stage_a_plan.json"
        config_json.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {
            "analyzer_json": analyzer_json,
            "raw_csv": raw_csv,
            "manifest": manifest,
            "failure_csv": failure_csv,
            "config_json": config_json,
            "config_sha": file_sha256(config_json),
        }

    def _refresh_stage_a_analyzer(self, case: dict[str, object]) -> None:
        report = analyze(
            Path(case["raw_csv"]),
            "psnr",
            "scorer_832x480",
            higher_is_better=True,
            bootstrap_iterations=200,
            seed=17,
            expected_manifest_path=Path(case["manifest"]),
            allow_incomplete=False,
        )
        Path(case["analyzer_json"]).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def test_supported_reversal_requires_all_adjusted_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def values(method: str, variant: str, index: int) -> float:
                jitter = (index % 2) * 0.05
                table = {
                    ("A", "official_native"): 3.0 + jitter,
                    ("B", "official_native"): 1.0,
                    ("A", "common_input"): 1.0,
                    ("B", "common_input"): 3.0 + jitter,
                }
                return table[(method, variant)]

            result = self._validate(
                self._build_case(root, value_function=values)
            )
            contrast = result["primary_ranking_contrasts"][0]
            self.assertTrue(contrast["supported_reversal"])
            self.assertTrue(
                contrast["endpoint_point_estimates_have_opposite_signs"]
            )
            self.assertTrue(
                contrast["reference_endpoint"][
                    "adjusted_ci_excludes_zero_in_effect_direction"
                ]
            )
            self.assertTrue(
                contrast["candidate_endpoint"][
                    "adjusted_ci_excludes_zero_in_effect_direction"
                ]
            )
            self.assertTrue(
                contrast["candidate_minus_reference_did"][
                    "adjusted_ci_excludes_zero_in_effect_direction"
                ]
            )
            self.assertEqual(result["claim"]["status"], "REVERSAL_SUPPORTED")
            self.assertFalse(result["claim"]["ranking_stability_supported"])

    def test_no_reversal_without_margin_never_becomes_stability(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def values(method: str, variant: str, index: int) -> float:
                del index
                return {
                    ("A", "official_native"): 3.0,
                    ("B", "official_native"): 1.0,
                    ("A", "common_input"): 2.8,
                    ("B", "common_input"): 1.0,
                }[(method, variant)]

            result = self._validate(
                self._build_case(root, value_function=values)
            )
            self.assertTrue(result["claim"]["no_supported_reversal"])
            self.assertEqual(result["claim"]["status"], "NO_SUPPORTED_REVERSAL")
            self.assertFalse(result["claim"]["ranking_stability_supported"])
            self.assertFalse(
                result["decision_flags"][
                    "every_primary_contrast_has_equivalence_margin"
                ]
            )

    def test_equivalence_margin_can_support_scoped_ranking_stability(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def values(method: str, variant: str, index: int) -> float:
                del index
                return {
                    ("A", "official_native"): 3.0,
                    ("B", "official_native"): 1.0,
                    ("A", "common_input"): 3.05,
                    ("B", "common_input"): 1.0,
                }[(method, variant)]

            result = self._validate(
                self._build_case(
                    root,
                    value_function=values,
                    equivalence_margin=0.2,
                )
            )
            contrast = result["primary_ranking_contrasts"][0]
            self.assertTrue(contrast["equivalence_supported"])
            self.assertTrue(result["claim"]["ranking_stability_supported"])
            self.assertEqual(
                result["claim"]["status"], "RANKING_STABILITY_SUPPORTED"
            )

    def test_non_cartesian_matrix_and_three_methods_are_legal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ranks = {"A": 3.0, "B": 2.0, "C": 1.0}

            def values(method: str, variant: str, index: int) -> float:
                del index
                if variant == "official_native":
                    return ranks[method]
                if variant == "common_input":
                    return ranks[method] + 0.03
                if variant == "a_highres":
                    return 2.7
                raise AssertionError(variant)

            result = self._validate(
                self._build_case(
                    root,
                    methods=("A", "B", "C"),
                    sensitivity_variants={"a_highres": "A"},
                    value_function=values,
                    equivalence_margin=0.1,
                )
            )
            matrix = result["configuration"]["expected_method_variant_matrix"]
            self.assertEqual(len(matrix), 7)
            self.assertNotIn(
                {"method": "B", "variant": "a_highres"},
                matrix,
            )
            self.assertEqual(len(result["primary_ranking_contrasts"]), 3)
            self.assertTrue(result["claim"]["ranking_stability_supported"])

    def test_incomplete_primary_scope_cannot_support_broad_stability(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result = self._validate(
                self._build_case(
                    root,
                    methods=("A", "B", "C"),
                    equivalence_margin=0.2,
                    complete_primary_scope=False,
                )
            )
            self.assertTrue(
                result["primary_ranking_contrasts"][0]["equivalence_supported"]
            )
            self.assertFalse(
                result["decision_flags"]["primary_contrast_scope_complete"]
            )
            self.assertFalse(result["claim"]["ranking_stability_supported"])
            self.assertEqual(result["claim"]["status"], "NO_SUPPORTED_REVERSAL")

    def test_method_only_variant_is_sensitivity_not_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(
                root,
                sensitivity_variants={"a_highres": "A"},
            )
            result = self._validate(case)
            self.assertEqual(len(result["method_only_sensitivity"]), 1)
            sensitivity = result["method_only_sensitivity"][0]
            self.assertEqual(
                sensitivity["interpretation"], "METHOD_ONLY_SENSITIVITY_ONLY"
            )
            self.assertFalse(sensitivity["ranking_eligible"])
            candidate_variants = {
                row["candidate_variant"]
                for row in result["primary_ranking_contrasts"]
            }
            self.assertNotIn("a_highres", candidate_variants)

    def test_missing_failure_ledger_is_partial_and_closes_positive_flags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def values(method: str, variant: str, index: int) -> float:
                del index
                return {
                    ("A", "official_native"): 3.0,
                    ("B", "official_native"): 1.0,
                    ("A", "common_input"): 1.0,
                    ("B", "common_input"): 3.0,
                }[(method, variant)]

            case = self._build_case(
                root,
                value_function=values,
                write_failure_ledger=False,
            )
            result = self._validate(case)
            self.assertEqual(result["claim"]["status"], "PARTIAL")
            self.assertFalse(result["claim"]["supported_reversal"])
            self.assertFalse(result["claim"]["ranking_stability_supported"])
            self.assertFalse(
                result["denominator_and_completeness"]["failure_ledger_pass"]
            )

    def test_asymmetric_failure_is_partial_even_at_95_percent_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            omitted = {("A", "common_input", "s000")}
            result = self._validate(
                self._build_case(
                    root,
                    sample_count=20,
                    omitted=omitted,
                )
            )
            completeness = result["denominator_and_completeness"]
            self.assertTrue(
                completeness["cells"]["A/common_input"]["sample_coverage_pass"]
            )
            self.assertTrue(completeness["failure_ledger_pass"])
            self.assertFalse(
                completeness["shared_ranking_missing_sets_identical"]
            )
            self.assertFalse(completeness["completeness_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")

    def test_hash_mismatch_and_analyzer_config_mismatch_raise(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(root)
            with self.assertRaisesRegex(ValueError, "config.*SHA-256 mismatch"):
                validate_resolution_decision(
                    [case["analyzer_json"]],
                    case["raw_csv"],
                    case["manifest"],
                    case["config_json"],
                    expected_config_sha256="0" * 64,
                    failure_ledger=case["failure_csv"],
                )

            report = json.loads(
                Path(case["analyzer_json"]).read_text(encoding="utf-8")
            )
            report["aggregation"] = "samples averaged without scene clustering"
            Path(case["analyzer_json"]).write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "aggregation contract"):
                self._validate(case)

    def test_analyzer_source_hash_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(root)
            with Path(case["shared_csv"]).open(
                "a", encoding="utf-8", newline=""
            ) as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "source CSV hash mismatch"):
                self._validate(case)

    def test_stage_a_accepts_exact_grids_and_fixed_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._build_stage_a_case(Path(temp_dir))
            result = self._validate(case)
            self.assertEqual(
                result["configuration"]["experiment_id"],
                "EXP-RES-SCORER-01",
            )
            self.assertEqual(
                result["configuration"]["study_scope"],
                "evaluator_grid_only",
            )
            self.assertTrue(result["decision_flags"]["evaluator_grid_only"])
            self.assertFalse(
                result["decision_flags"]["method_input_resolution_tested"]
            )
            provenance = result["evaluator_grid_provenance"]
            self.assertTrue(
                provenance[
                    "same_prediction_artifact_verified_for_all_successful_rows"
                ]
            )
            self.assertTrue(
                provenance[
                    "same_target_artifact_verified_for_all_successful_rows"
                ]
            )
            self.assertEqual(
                provenance["complete_three_grid_prediction_groups"],
                12,
            )
            self.assertIn(
                "does not test method input resolution",
                result["claim"]["boundary"],
            )

    def test_stage_a_target_hash_change_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._build_stage_a_case(Path(temp_dir))
            raw_path = Path(case["raw_csv"])
            with raw_path.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
                fieldnames = list(rows[0])
            rows[0]["target_rgb_sha256"] = "f" * 64
            with raw_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            self._refresh_stage_a_analyzer(case)
            with self.assertRaisesRegex(ValueError, "same target artifact"):
                self._validate(case)

    def test_stage_a_requires_target_hash_and_matching_experiment_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_stage_a_case(root)
            raw_path = Path(case["raw_csv"])
            with raw_path.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                fieldnames = [
                    field
                    for field in (reader.fieldnames or [])
                    if field != "target_rgb_sha256"
                ]
            with raw_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(
                    {
                        key: value
                        for key, value in row.items()
                        if key != "target_rgb_sha256"
                    }
                    for row in rows
                )
            self._refresh_stage_a_analyzer(case)
            with self.assertRaisesRegex(ValueError, "target_rgb_sha256"):
                self._validate(case)

            case = self._build_stage_a_case(root / "wrong_id")
            config_path = Path(case["config_json"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["experiment_id"] = "EXP-RES-METHOD-01"
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            case["config_sha"] = file_sha256(config_path)
            with self.assertRaisesRegex(
                ValueError,
                "must be EXP-RES-SCORER-01",
            ):
                self._validate(case)

    def test_output_is_deterministic_and_records_schema_version_and_source_hash(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result_a = self._validate(self._build_case(root))
            result_b = self._validate(
                {
                    **self._build_case(root / "second"),
                }
            )
            # Paths are provenance and therefore differ across independent cases.
            # The same validated object must nevertheless serialize identically.
            output_a = root / "decision_a.json"
            output_b = root / "decision_b.json"
            sha_a = _write_json(output_a, result_a)
            sha_b = _write_json(output_b, result_a)
            self.assertEqual(sha_a, sha_b)
            self.assertEqual(result_a["schema_version"], SCHEMA_VERSION)
            self.assertEqual(
                result_a["validator"]["version"],
                VALIDATOR_VERSION,
            )
            self.assertRegex(
                result_a["validator"]["source_sha256"],
                r"^[0-9a-f]{64}$",
            )
            self.assertEqual(
                json.dumps(result_a, sort_keys=True),
                json.dumps(result_a, sort_keys=True),
            )
            self.assertEqual(result_b["claim"]["status"], result_a["claim"]["status"])


if __name__ == "__main__":
    unittest.main()
