from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from analyze_paired_baseline import analyze as analyze_paired
from analysis_core import file_sha256
from validate_pair_decision import (
    DECISION_CONFIG_FIELDS,
    DECISION_CONFIG_SCHEMA_VERSION,
    validate_pair_decision,
)


METHOD_A = "GenStereo"
METHOD_B = "ZeroStereo"
BIN_A = "[1,10)"
BIN_B = "[100,150]"


class PairDecisionValidatorTests(unittest.TestCase):
    def test_shipped_example_config_matches_schema(self) -> None:
        path = SCRIPT_DIR / "pair_decision_config.example.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(set(config), DECISION_CONFIG_FIELDS)
        self.assertEqual(
            config["schema_version"],
            DECISION_CONFIG_SCHEMA_VERSION,
        )

    def _write_case(
        self,
        root: Path,
        *,
        missing_by_method: dict[str, set[str]] | None = None,
        allow_incomplete: bool = False,
        scene_count: int = 4,
        slope_only_scene_count: int = 0,
        minimum_coverage: float = 0.95,
    ) -> tuple[Path, Path, Path, Path, Path, Path]:
        missing_by_method = missing_by_method or {
            METHOD_A: set(),
            METHOD_B: set(),
        }
        manifest = root / "manifest.csv"
        input_csv = root / "metrics.csv"
        analyzer_json = root / "analyzer.json"
        failure_a = root / "failures_a.csv"
        failure_b = root / "failures_b.csv"
        decision_config = root / "pair_decision_config.json"

        manifest_fields = [
            "sample_id",
            "pair_id",
            "scene_label",
            "frame_index",
            "baseline_cm",
            "baseline_bin_cm",
        ]
        metric_fields = ["method", *manifest_fields, "psnr"]
        manifest_rows: list[dict[str, object]] = []
        metric_rows: list[dict[str, object]] = []
        scene_specs = [
            (
                f"s{scene_index}",
                (("near", 5, BIN_A), ("far", 120, BIN_B)),
            )
            for scene_index in range(1, scene_count + 1)
        ]
        scene_specs.extend(
            (
                f"slope{scene_index}",
                (
                    ("midlow", 20, "[10,30)"),
                    ("midhigh", 45, "[30,60)"),
                ),
            )
            for scene_index in range(1, slope_only_scene_count + 1)
        )
        for scene, samples in scene_specs:
            for suffix, baseline, bin_name in samples:
                sample_id = f"{scene}_{suffix}"
                manifest_row = {
                    "sample_id": sample_id,
                    "pair_id": sample_id,
                    "scene_label": scene,
                    "frame_index": 40,
                    "baseline_cm": baseline,
                    "baseline_bin_cm": bin_name,
                }
                manifest_rows.append(manifest_row)
                for method in (METHOD_A, METHOD_B):
                    if sample_id in missing_by_method.get(method, set()):
                        continue
                    if method == METHOD_A:
                        value = 30.0 - (baseline - 5.0) * (10.0 / 115.0)
                    else:
                        value = 25.0 - (baseline - 5.0) * (1.0 / 115.0)
                    metric_rows.append(
                        {
                            "method": method,
                            **manifest_row,
                            "psnr": value,
                        }
                    )

        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=manifest_fields, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(manifest_rows)
        with input_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=metric_fields, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(metric_rows)

        for method, path in ((METHOD_A, failure_a), (METHOD_B, failure_b)):
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["sample_id", "stage", "error_type", "error"],
                    lineterminator="\n",
                )
                writer.writeheader()
                for sample_id in sorted(missing_by_method.get(method, set())):
                    writer.writerow(
                        {
                            "sample_id": sample_id,
                            "stage": "inference",
                            "error_type": "SyntheticFailure",
                            "error": "test fixture",
                        }
                    )

        report = analyze_paired(
            input_csv,
            "psnr",
            higher_is_better=True,
            bootstrap_iterations=200,
            seed=17,
            expected_manifest_path=manifest,
            allow_incomplete=allow_incomplete,
        )
        analyzer_json.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        decision_config.write_text(
            json.dumps(
                {
                    "schema_version": (
                        "stereogenbench-pair-decision-config-v1"
                    ),
                    "decision_rule_version": "EXP-PAIR-01-v1",
                    "metric": "psnr",
                    "higher_is_better": True,
                    "method_a": METHOD_A,
                    "method_b": METHOD_B,
                    "bin_a": BIN_A,
                    "bin_b": BIN_B,
                    "minimum_coverage": minimum_coverage,
                    "minimum_endpoint_scene_coverage": 0.95,
                    "minimum_slope_scene_coverage": 0.95,
                    "minimum_common_scenes": 2,
                    "slope_alternative": "two-sided",
                    "bootstrap_iterations": 200,
                    "seed": 17,
                    "allow_incomplete": allow_incomplete,
                    "confidence_level": 0.95,
                    "direct_slope_bootstrap_seed_offset": 20000,
                    "require_failure_ledgers": True,
                    "require_identical_missing_sets": True,
                    "require_no_extra_sample_ids": True,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return (
            analyzer_json,
            input_csv,
            manifest,
            failure_a,
            failure_b,
            decision_config,
        )

    def _frozen_config_kwargs(
        self,
        paths: tuple[Path, Path, Path, Path, Path, Path],
    ) -> dict[str, object]:
        return {
            "decision_config": paths[5],
            "expected_decision_config_sha256": file_sha256(paths[5]),
        }

    def test_complete_rule_and_direct_slope_difference_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            analyzer_json, input_csv, manifest, failure_a, failure_b, config = (
                self._write_case(root)
            )
            result = validate_pair_decision(
                analyzer_json,
                input_csv,
                manifest,
                metric="psnr",
                method_a=METHOD_A,
                method_b=METHOD_B,
                bin_a=BIN_A,
                bin_b=BIN_B,
                failure_csv_a=failure_a,
                failure_csv_b=failure_b,
                decision_config=config,
                expected_decision_config_sha256=file_sha256(config),
            )

            denominator = result["denominator_and_completeness"]
            self.assertEqual(denominator["n_expected"], 8)
            self.assertEqual(denominator["n_common"], 8)
            self.assertTrue(denominator["failure_ledger_pass"])
            self.assertTrue(denominator["completeness_pass"])
            scene_coverage = result["scene_evidence_coverage"]
            self.assertEqual(scene_coverage["endpoint"]["n_expected"], 4)
            self.assertEqual(scene_coverage["endpoint"]["n_actual"], 4)
            self.assertTrue(scene_coverage["endpoint"]["coverage_pass"])
            self.assertEqual(scene_coverage["slope"]["n_expected"], 4)
            self.assertEqual(scene_coverage["slope"]["n_actual"], 4)
            self.assertTrue(scene_coverage["slope"]["coverage_pass"])

            endpoint = result["endpoint_contrast"]
            self.assertEqual(endpoint["bin_a"]["sign"], "positive")
            self.assertEqual(endpoint["bin_b"]["sign"], "negative")
            self.assertAlmostEqual(
                endpoint["difference_in_differences"]["effect"], -9.0
            )

            slope = result["direct_paired_scene_slope_difference"]
            self.assertEqual(slope["scene_count"], 4)
            self.assertAlmostEqual(
                slope["effect_metric_per_cm"], -9.0 / 115.0
            )
            self.assertTrue(slope["decision_pass_with_completeness"])
            self.assertTrue(result["decision_flags"]["ordering_change_pass"])
            self.assertTrue(result["decision_flags"]["slope_difference_pass"])
            self.assertEqual(result["claim"]["status"], "VERIFIED_POSITIVE")
            self.assertEqual(result["claim"]["claimability"], "CLAIMABLE")
            self.assertTrue(
                result["inputs"]["decision_config"][
                    "frozen_sha256_verified"
                ]
            )
            self.assertEqual(
                result["schema_version"], "stereogenbench-pair-decision-v2"
            )

    def test_asymmetric_missing_sets_force_partial_decision(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(
                root,
                missing_by_method={
                    METHOD_A: {"s1_near"},
                    METHOD_B: {"s2_near"},
                },
                allow_incomplete=True,
                minimum_coverage=0.80,
            )
            result = validate_pair_decision(
                *paths[:3],
                metric="psnr",
                method_a=METHOD_A,
                method_b=METHOD_B,
                bin_a=BIN_A,
                bin_b=BIN_B,
                failure_csv_a=paths[3],
                failure_csv_b=paths[4],
                minimum_coverage=0.80,
                **self._frozen_config_kwargs(paths),
            )

            denominator = result["denominator_and_completeness"]
            self.assertTrue(all(denominator["coverage_pass"].values()))
            self.assertFalse(denominator["missing_sets_identical"])
            self.assertFalse(denominator["completeness_pass"])
            self.assertFalse(result["decision_flags"]["ordering_change_pass"])
            self.assertFalse(result["decision_flags"]["slope_difference_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")

    def test_selective_scene_loss_fails_despite_95_percent_sample_coverage(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            selectively_missing = {"s1_near", "s2_near"}
            paths = self._write_case(
                root,
                missing_by_method={
                    METHOD_A: selectively_missing,
                    METHOD_B: selectively_missing,
                },
                allow_incomplete=True,
                scene_count=20,
            )
            result = validate_pair_decision(
                *paths[:3],
                metric="psnr",
                method_a=METHOD_A,
                method_b=METHOD_B,
                bin_a=BIN_A,
                bin_b=BIN_B,
                failure_csv_a=paths[3],
                failure_csv_b=paths[4],
                **self._frozen_config_kwargs(paths),
            )

            denominator = result["denominator_and_completeness"]
            self.assertEqual(denominator["coverage"][METHOD_A], 0.95)
            self.assertEqual(denominator["coverage"][METHOD_B], 0.95)
            self.assertTrue(denominator["missing_sets_identical"])
            self.assertTrue(denominator["completeness_pass"])

            scene_coverage = result["scene_evidence_coverage"]
            self.assertEqual(scene_coverage["endpoint"]["n_expected"], 20)
            self.assertEqual(scene_coverage["endpoint"]["n_actual"], 18)
            self.assertEqual(scene_coverage["endpoint"]["coverage"], 0.90)
            self.assertFalse(scene_coverage["endpoint"]["coverage_pass"])
            self.assertEqual(scene_coverage["slope"]["n_expected"], 20)
            self.assertEqual(scene_coverage["slope"]["n_actual"], 18)
            self.assertEqual(scene_coverage["slope"]["coverage"], 0.90)
            self.assertFalse(scene_coverage["slope"]["coverage_pass"])
            self.assertFalse(result["decision_flags"]["ordering_change_pass"])
            self.assertFalse(result["decision_flags"]["slope_difference_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")

    def test_endpoint_coverage_pass_slope_coverage_fail_blocks_all_positive_flags(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            selectively_missing = {
                "slope1_midlow",
                "slope2_midlow",
                "slope3_midlow",
                "slope4_midlow",
            }
            paths = self._write_case(
                Path(temp_dir),
                missing_by_method={
                    METHOD_A: selectively_missing,
                    METHOD_B: selectively_missing,
                },
                allow_incomplete=True,
                scene_count=20,
                slope_only_scene_count=20,
            )
            result = validate_pair_decision(
                *paths[:3],
                metric="psnr",
                method_a=METHOD_A,
                method_b=METHOD_B,
                bin_a=BIN_A,
                bin_b=BIN_B,
                failure_csv_a=paths[3],
                failure_csv_b=paths[4],
                **self._frozen_config_kwargs(paths),
            )

            self.assertTrue(
                result["denominator_and_completeness"]["completeness_pass"]
            )
            scene_coverage = result["scene_evidence_coverage"]
            self.assertEqual(scene_coverage["endpoint"]["coverage"], 1.0)
            self.assertTrue(scene_coverage["endpoint"]["coverage_pass"])
            self.assertEqual(scene_coverage["slope"]["coverage"], 0.90)
            self.assertFalse(scene_coverage["slope"]["coverage_pass"])
            flags = result["decision_flags"]
            self.assertFalse(flags["all_positive_evidence_gates_pass"])
            self.assertFalse(flags["ordering_change_pass"])
            self.assertFalse(flags["slope_difference_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")
            self.assertFalse(result["claim"]["ordering_change_supported"])
            self.assertFalse(result["claim"]["slope_difference_supported"])

    def test_endpoint_coverage_fail_slope_coverage_pass_blocks_all_positive_flags(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            selectively_missing = {"s1_near", "s2_near"}
            paths = self._write_case(
                Path(temp_dir),
                missing_by_method={
                    METHOD_A: selectively_missing,
                    METHOD_B: selectively_missing,
                },
                allow_incomplete=True,
                scene_count=20,
                slope_only_scene_count=20,
            )
            result = validate_pair_decision(
                *paths[:3],
                metric="psnr",
                method_a=METHOD_A,
                method_b=METHOD_B,
                bin_a=BIN_A,
                bin_b=BIN_B,
                failure_csv_a=paths[3],
                failure_csv_b=paths[4],
                **self._frozen_config_kwargs(paths),
            )

            self.assertTrue(
                result["denominator_and_completeness"]["completeness_pass"]
            )
            scene_coverage = result["scene_evidence_coverage"]
            self.assertEqual(scene_coverage["endpoint"]["coverage"], 0.90)
            self.assertFalse(scene_coverage["endpoint"]["coverage_pass"])
            self.assertEqual(scene_coverage["slope"]["coverage"], 0.95)
            self.assertTrue(scene_coverage["slope"]["coverage_pass"])
            flags = result["decision_flags"]
            self.assertFalse(flags["all_positive_evidence_gates_pass"])
            self.assertFalse(flags["ordering_change_pass"])
            self.assertFalse(flags["slope_difference_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")
            self.assertFalse(result["claim"]["ordering_change_supported"])
            self.assertFalse(result["claim"]["slope_difference_supported"])

    def test_missing_failure_ledgers_cannot_pass_completeness(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = self._write_case(Path(temp_dir))
            result = validate_pair_decision(
                *paths[:3],
                metric="psnr",
                method_a=METHOD_A,
                method_b=METHOD_B,
                bin_a=BIN_A,
                bin_b=BIN_B,
                **self._frozen_config_kwargs(paths),
            )
            denominator = result["denominator_and_completeness"]
            self.assertFalse(denominator["both_failure_ledgers_provided"])
            self.assertFalse(denominator["completeness_pass"])
            self.assertFalse(result["decision_flags"]["ordering_change_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")

    def test_analyzer_input_hash_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(root)
            report = json.loads(paths[0].read_text(encoding="utf-8"))
            report["input_csv_sha256"] = "0" * 64
            paths[0].write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "input hash"):
                validate_pair_decision(
                    *paths[:3],
                    metric="psnr",
                    method_a=METHOD_A,
                    method_b=METHOD_B,
                    bin_a=BIN_A,
                    bin_b=BIN_B,
                    failure_csv_a=paths[3],
                    failure_csv_b=paths[4],
                    **self._frozen_config_kwargs(paths),
                )

    def test_strict_python_api_requires_frozen_decision_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = self._write_case(Path(temp_dir))
            with self.assertRaisesRegex(ValueError, "decision_config"):
                validate_pair_decision(
                    *paths[:3],
                    metric="psnr",
                    method_a=METHOD_A,
                    method_b=METHOD_B,
                    bin_a=BIN_A,
                    bin_b=BIN_B,
                    failure_csv_a=paths[3],
                    failure_csv_b=paths[4],
                )

    def test_decision_config_hash_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = self._write_case(Path(temp_dir))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_pair_decision(
                    *paths[:3],
                    metric="psnr",
                    method_a=METHOD_A,
                    method_b=METHOD_B,
                    bin_a=BIN_A,
                    bin_b=BIN_B,
                    failure_csv_a=paths[3],
                    failure_csv_b=paths[4],
                    decision_config=paths[5],
                    expected_decision_config_sha256="0" * 64,
                )

    def test_decision_config_parameter_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = self._write_case(Path(temp_dir))
            config = json.loads(paths[5].read_text(encoding="utf-8"))
            config["minimum_coverage"] = 0.90
            paths[5].write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "minimum_coverage mismatch"
            ):
                validate_pair_decision(
                    *paths[:3],
                    metric="psnr",
                    method_a=METHOD_A,
                    method_b=METHOD_B,
                    bin_a=BIN_A,
                    bin_b=BIN_B,
                    failure_csv_a=paths[3],
                    failure_csv_b=paths[4],
                    decision_config=paths[5],
                    expected_decision_config_sha256=file_sha256(paths[5]),
                )

    def test_unfrozen_diagnostic_is_not_claimable_and_all_flags_false(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = self._write_case(Path(temp_dir))
            result = validate_pair_decision(
                *paths[:3],
                metric="psnr",
                method_a=METHOD_A,
                method_b=METHOD_B,
                bin_a=BIN_A,
                bin_b=BIN_B,
                failure_csv_a=paths[3],
                failure_csv_b=paths[4],
                allow_unfrozen_decision_config=True,
            )
            self.assertEqual(result["claim"]["status"], "PARTIAL")
            self.assertEqual(
                result["claim"]["claimability"], "NOT_CLAIMABLE"
            )
            self.assertTrue(
                result["observed_evidence_flags"][
                    "endpoint_point_estimates_have_opposite_signs"
                ]
            )
            self.assertTrue(
                result["observed_evidence_flags"][
                    "ordering_change_evidence_pass"
                ]
            )
            self.assertFalse(any(result["decision_flags"].values()))

    def test_scientific_cli_requires_and_records_frozen_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(root)
            output = root / "decision.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "validate_pair_decision.py"),
                    "--analyzer-json",
                    str(paths[0]),
                    "--input-csv",
                    str(paths[1]),
                    "--expected-manifest",
                    str(paths[2]),
                    "--decision-config",
                    str(paths[5]),
                    "--expected-decision-config-sha256",
                    file_sha256(paths[5]),
                    "--metric",
                    "psnr",
                    "--method-a",
                    METHOD_A,
                    "--method-b",
                    METHOD_B,
                    "--bin-a",
                    BIN_A,
                    "--bin-b",
                    BIN_B,
                    "--failure-csv-a",
                    str(paths[3]),
                    "--failure-csv-b",
                    str(paths[4]),
                    "--output-json",
                    str(output),
                ],
                cwd=SCRIPT_DIR,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("SHA-256", completed.stdout)
            persisted = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(
                persisted["inputs"]["decision_config"][
                    "frozen_sha256_verified"
                ]
            )


if __name__ == "__main__":
    unittest.main()
