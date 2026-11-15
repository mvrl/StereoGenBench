from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from analysis_core import file_sha256
from validate_g1_adherence import (
    CONDITIONS,
    MAIN_CONTROLS,
    PERTURBATION_CONFIG_SCHEMA_VERSION,
    SCHEMA_VERSION,
    VALIDATOR_VERSION,
    _write_json,
    main,
    validate_g1_adherence,
)


class G1AdherenceValidatorTests(unittest.TestCase):
    def _write_case(
        self,
        root: Path,
        *,
        higher_is_better: bool = True,
        equivalence_margin: float | None = 0.2,
        neutral_control: str | None = None,
        product_effect_override: float | None = None,
        missing_by_condition: dict[str, set[str]] | None = None,
        ledger_omissions: set[tuple[str, str]] | None = None,
    ) -> tuple[Path, Path, Path, Path]:
        metric = "psnr" if higher_is_better else "mae"
        manifest_path = root / "manifest.csv"
        metric_path = root / "metrics.csv"
        failure_path = root / "failures.csv"
        config_path = root / "perturbation_config.json"
        missing_by_condition = missing_by_condition or {
            condition: set() for condition in CONDITIONS
        }
        ledger_omissions = ledger_omissions or set()

        manifest_rows = [
            {"sample_id": f"sample_{index:02d}", "scene_label": f"scene_{index:02d}"}
            for index in range(1, 9)
        ]
        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["sample_id", "scene_label"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        offsets = {
            "half_b": 2.0,
            "double_b": 1.75,
            "shuffled_b": 1.5,
            "wrong_fx": 1.0,
        }
        metric_rows: list[dict[str, object]] = []
        for index, manifest_row in enumerate(manifest_rows, start=1):
            sample_id = str(manifest_row["sample_id"])
            correct = (10.0 + index / 10.0) if higher_is_better else (
                1.0 + index / 100.0
            )
            product_effect = (
                product_effect_override
                if product_effect_override is not None
                else (0.05 if index % 2 else -0.05)
            )
            values = {"correct": correct}
            for control, offset in offsets.items():
                if control == neutral_control:
                    values[control] = correct
                elif higher_is_better:
                    values[control] = correct - offset
                else:
                    values[control] = correct + offset
            values["product_matched"] = correct - product_effect
            for condition in CONDITIONS:
                if sample_id in missing_by_condition.get(condition, set()):
                    continue
                metric_rows.append(
                    {
                        "condition": condition,
                        "sample_id": sample_id,
                        metric: values[condition],
                    }
                )
        with metric_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["condition", "sample_id", metric],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(metric_rows)

        with failure_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "condition",
                    "sample_id",
                    "stage",
                    "error_type",
                    "error",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            for condition in CONDITIONS:
                for sample_id in sorted(
                    missing_by_condition.get(condition, set())
                ):
                    if (condition, sample_id) in ledger_omissions:
                        continue
                    writer.writerow(
                        {
                            "condition": condition,
                            "sample_id": sample_id,
                            "stage": "inference",
                            "error_type": "SyntheticFailure",
                            "error": "test fixture",
                        }
                    )

        config = {
            "schema_version": PERTURBATION_CONFIG_SCHEMA_VERSION,
            "conditions": list(CONDITIONS),
            "main_controls": list(MAIN_CONTROLS),
            "product_condition": "product_matched",
            "direction_agreement_threshold": 0.8,
            "multiplicity": "bonferroni",
            "equivalence_margin": equivalence_margin,
            "family_alpha": 0.05,
            "metric": metric,
            "higher_is_better": higher_is_better,
            "perturbations": {
                "correct": {
                    "baseline": {"operation": "identity"},
                    "fx": {"operation": "identity"},
                },
                "half_b": {
                    "baseline": {"operation": "scale", "factor": 0.5},
                    "fx": {"operation": "identity"},
                },
                "double_b": {
                    "baseline": {"operation": "scale", "factor": 2.0},
                    "fx": {"operation": "identity"},
                },
                "shuffled_b": {
                    "baseline": {
                        "operation": "shuffle_across_samples",
                        "seed": 20260725,
                        "scope": "expected_manifest",
                        "derangement": True,
                    },
                    "fx": {"operation": "identity"},
                },
                "wrong_fx": {
                    "baseline": {"operation": "identity"},
                    "fx": {"operation": "scale", "factor": 0.5},
                },
                "product_matched": {
                    "baseline": {"operation": "scale", "factor": 2.0},
                    "fx": {"operation": "scale", "factor": 0.5},
                    "constraint": "preserve_b_times_fx",
                },
            },
        }
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest_path, metric_path, failure_path, config_path

    def _validate(
        self,
        manifest: Path,
        metrics: Path,
        failures: Path | None,
        config: Path,
        *,
        higher_is_better: bool = True,
        equivalence_margin: float | None = 0.2,
        **kwargs: object,
    ) -> dict[str, object]:
        kwargs.setdefault(
            "expected_perturbation_config_sha256",
            file_sha256(config),
        )
        return validate_g1_adherence(
            manifest,
            metrics,
            config,
            metric="psnr" if higher_is_better else "mae",
            higher_is_better=higher_is_better,
            failure_csv_path=failures,
            direction_agreement_threshold=0.8,
            multiplicity="bonferroni",
            equivalence_margin=equivalence_margin,
            bootstrap_iterations=600,
            seed=17,
            **kwargs,
        )

    def test_main_and_product_positive_with_bonferroni_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(root)
            result = self._validate(manifest, metrics, failures, config)

            self.assertEqual(result["schema_version"], SCHEMA_VERSION)
            self.assertEqual(result["validator"]["version"], VALIDATOR_VERSION)
            self.assertEqual(
                result["provenance"]["perturbation_config"]["sha256"],
                file_sha256(config),
            )
            self.assertTrue(
                result["perturbation_config"][
                    "critical_parameters_cross_checked"
                ]
            )
            self.assertEqual(
                result["perturbation_config"]["schema_version"],
                PERTURBATION_CONFIG_SCHEMA_VERSION,
            )
            self.assertEqual(
                result["perturbation_config"]["semantics"]["half_b"][
                    "baseline"
                ]["factor"],
                0.5,
            )
            self.assertEqual(
                result["perturbation_config"]["semantics"]["double_b"][
                    "baseline"
                ]["factor"],
                2.0,
            )
            self.assertAlmostEqual(
                result["multiplicity"]["per_comparison_alpha"],
                0.05 / 4.0,
            )
            self.assertEqual(result["multiplicity"]["family_size"], 4)
            denominator = result["denominator_and_completeness"]
            self.assertTrue(denominator["completeness_pass"])
            for condition in CONDITIONS:
                condition_summary = denominator["conditions"][condition]
                self.assertEqual(condition_summary["n_expected"], 8)
                self.assertEqual(condition_summary["n_success"], 8)
                self.assertEqual(condition_summary["n_failure_recorded"], 0)
                self.assertEqual(condition_summary["coverage"], 1.0)
            main = result["main_adherence"]
            self.assertEqual(main["included_controls"], list(MAIN_CONTROLS))
            self.assertEqual(main["excluded_condition"], "product_matched")
            self.assertIn("half_b", main["control_effects"])
            self.assertIn("double_b", main["control_effects"])
            for control in MAIN_CONTROLS:
                effect = main["control_effects"][control]
                self.assertGreater(effect["effect_correct_minus_control"], 0.0)
                self.assertEqual(len(effect["effect_correct_minus_control_ci_95"]), 2)
                self.assertGreater(effect["favorable_effect_ci"][0], 0.0)
                self.assertEqual(effect["direction_agreement_rate"], 1.0)
                self.assertTrue(effect["gate_pass"])
            self.assertTrue(
                result["decision_flags"]["main_adherence_gate_pass"]
            )
            self.assertTrue(
                result["decision_flags"][
                    "product_matched_equivalence_pass"
                ]
            )
            self.assertTrue(
                result["decision_flags"]["bfx_specificity_claim_supported"]
            )
            self.assertEqual(
                result["decision_statuses"]["main_adherence_status"],
                "VERIFIED_POSITIVE",
            )
            self.assertEqual(
                result["decision_statuses"]["product_equivalence_status"],
                "VERIFIED_POSITIVE",
            )
            self.assertEqual(
                result["decision_statuses"]["bfx_specificity_status"],
                "VERIFIED_POSITIVE",
            )
            self.assertEqual(
                result["main_adherence_status"], "VERIFIED_POSITIVE"
            )
            self.assertEqual(
                result["product_equivalence_status"], "VERIFIED_POSITIVE"
            )
            self.assertEqual(
                result["bfx_specificity_status"], "VERIFIED_POSITIVE"
            )
            self.assertEqual(result["claim"]["status"], "VERIFIED_POSITIVE")

    def test_main_gate_negative_when_one_control_does_not_degrade(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(
                root,
                neutral_control="half_b",
            )
            result = self._validate(manifest, metrics, failures, config)

            self.assertTrue(
                result["denominator_and_completeness"]["completeness_pass"]
            )
            half_b = result["main_adherence"]["control_effects"]["half_b"]
            self.assertEqual(half_b["direction_agreement_rate"], 0.0)
            self.assertFalse(half_b["statistical_pass"])
            self.assertFalse(
                result["decision_flags"]["main_adherence_gate_pass"]
            )
            self.assertTrue(
                result["decision_flags"][
                    "product_matched_equivalence_pass"
                ]
            )
            self.assertEqual(
                result["decision_statuses"]["main_adherence_status"],
                "VALID_NEGATIVE",
            )
            self.assertEqual(
                result["decision_statuses"]["product_equivalence_status"],
                "VERIFIED_POSITIVE",
            )
            self.assertEqual(
                result["decision_statuses"]["bfx_specificity_status"],
                "VALID_NEGATIVE",
            )
            self.assertEqual(result["claim"]["status"], "VALID_NEGATIVE")

    def test_main_positive_product_negative_statuses_are_independent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(
                root,
                product_effect_override=0.5,
            )
            result = self._validate(manifest, metrics, failures, config)

            self.assertTrue(
                result["decision_flags"]["main_adherence_gate_pass"]
            )
            self.assertFalse(
                result["decision_flags"][
                    "product_matched_equivalence_pass"
                ]
            )
            self.assertFalse(
                result["decision_flags"]["bfx_specificity_claim_supported"]
            )
            statuses = result["decision_statuses"]
            self.assertEqual(
                statuses["main_adherence_status"], "VERIFIED_POSITIVE"
            )
            self.assertEqual(
                statuses["product_equivalence_status"], "VALID_NEGATIVE"
            )
            self.assertEqual(
                statuses["bfx_specificity_status"], "VALID_NEGATIVE"
            )
            self.assertEqual(result["claim"]["status"], "VERIFIED_POSITIVE")

    def test_lower_is_better_uses_the_predeclared_favorable_direction(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(
                root,
                higher_is_better=False,
            )
            result = self._validate(
                manifest,
                metrics,
                failures,
                config,
                higher_is_better=False,
            )

            half_b = result["main_adherence"]["control_effects"]["half_b"]
            self.assertEqual(
                half_b["expected_correct_minus_control_sign"], "negative"
            )
            self.assertLess(half_b["effect_correct_minus_control"], 0.0)
            self.assertGreater(half_b["favorable_effect"], 0.0)
            self.assertTrue(
                result["decision_flags"]["main_adherence_gate_pass"]
            )

    def test_no_margin_never_produces_positive_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(
                root,
                equivalence_margin=None,
            )
            result = self._validate(
                manifest,
                metrics,
                failures,
                config,
                equivalence_margin=None,
            )

            self.assertTrue(
                result["decision_flags"]["main_adherence_gate_pass"]
            )
            product = result["product_matched_equivalence"]
            self.assertIsNone(product["equivalence_margin"])
            self.assertFalse(product["statistical_equivalence_pass"])
            self.assertFalse(product["equivalence_gate_pass"])
            self.assertFalse(
                result["decision_flags"]["bfx_specificity_claim_supported"]
            )
            self.assertEqual(
                result["decision_statuses"]["main_adherence_status"],
                "VERIFIED_POSITIVE",
            )
            self.assertEqual(
                result["decision_statuses"]["product_equivalence_status"],
                "NOT_TESTED",
            )
            self.assertEqual(
                result["decision_statuses"]["bfx_specificity_status"],
                "NOT_CLAIMABLE",
            )
            self.assertEqual(result["claim"]["status"], "VERIFIED_POSITIVE")

    def test_missing_failure_ledger_is_partial_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, _, config = self._write_case(root)
            result = self._validate(manifest, metrics, None, config)

            denominator = result["denominator_and_completeness"]
            self.assertFalse(denominator["failure_ledger_supplied"])
            self.assertFalse(denominator["failure_ledger_pass"])
            self.assertFalse(denominator["completeness_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")
            self.assertFalse(
                result["decision_flags"]["main_adherence_gate_pass"]
            )
            self.assertFalse(
                result["decision_flags"][
                    "product_matched_equivalence_pass"
                ]
            )
            self.assertEqual(
                result["decision_statuses"]["main_adherence_status"],
                "PARTIAL",
            )
            self.assertEqual(
                result["decision_statuses"]["product_equivalence_status"],
                "PARTIAL",
            )

    def test_asymmetric_failures_are_partial_even_with_complete_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            missing = {condition: set() for condition in CONDITIONS}
            missing["half_b"] = {"sample_01"}
            missing["shuffled_b"] = {"sample_02"}
            manifest, metrics, failures, config = self._write_case(
                root,
                missing_by_condition=missing,
            )
            result = self._validate(
                manifest,
                metrics,
                failures,
                config,
                minimum_coverage=0.8,
            )

            denominator = result["denominator_and_completeness"]
            self.assertTrue(denominator["failure_ledger_pass"])
            self.assertFalse(denominator["symmetric_missing_sets"])
            self.assertFalse(denominator["completeness_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")

    def test_incomplete_failure_ledger_is_partial(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            missing = {
                condition: {"sample_01"} for condition in CONDITIONS
            }
            manifest, metrics, failures, config = self._write_case(
                root,
                missing_by_condition=missing,
                ledger_omissions={("wrong_fx", "sample_01")},
            )
            result = self._validate(
                manifest,
                metrics,
                failures,
                config,
                minimum_coverage=0.8,
            )

            denominator = result["denominator_and_completeness"]
            self.assertTrue(denominator["symmetric_missing_sets"])
            self.assertFalse(denominator["failure_ledger_pass"])
            self.assertFalse(denominator["completeness_pass"])
            self.assertEqual(result["claim"]["status"], "PARTIAL")

    def test_hash_mismatch_and_metric_schema_mismatch_raise(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(root)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self._validate(
                    manifest,
                    metrics,
                    failures,
                    config,
                    expected_input_sha256="0" * 64,
                )

            malformed = root / "malformed.csv"
            malformed.write_text(
                "condition,sample_id\ncorrect,sample_01\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "missing columns"):
                self._validate(
                    manifest,
                    malformed,
                    failures,
                    config,
                )

    def test_perturbation_config_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(root)
            config_value = json.loads(config.read_text(encoding="utf-8"))
            config_value["direction_agreement_threshold"] = 0.9
            config.write_text(
                json.dumps(config_value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "direction_agreement_threshold disagrees",
            ):
                self._validate(manifest, metrics, failures, config)

    def test_missing_or_unexpected_semantic_config_keys_raise(self) -> None:
        for mutation, expected_message in (
            ("missing", "keys must exactly equal"),
            ("unexpected", "keys must exactly equal"),
        ):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                manifest, metrics, failures, config = self._write_case(root)
                config_value = json.loads(config.read_text(encoding="utf-8"))
                if mutation == "missing":
                    del config_value["perturbations"]
                else:
                    config_value["unvalidated_note"] = "must not be ignored"
                config.write_text(
                    json.dumps(config_value, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._validate(manifest, metrics, failures, config)

    def test_directional_baseline_semantics_are_exact(self) -> None:
        for condition, invalid_factor, expected_factor in (
            ("half_b", 0.6, "0.5"),
            ("double_b", 1.8, "2.0"),
        ):
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                manifest, metrics, failures, config = self._write_case(root)
                config_value = json.loads(config.read_text(encoding="utf-8"))
                config_value["perturbations"][condition]["baseline"][
                    "factor"
                ] = invalid_factor
                config.write_text(
                    json.dumps(config_value, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(
                    ValueError, f"factor must equal {expected_factor}"
                ):
                    self._validate(manifest, metrics, failures, config)

    def test_shuffle_wrong_fx_and_product_semantics_fail_closed(self) -> None:
        cases = (
            ("shuffle", "derangement must be true"),
            ("wrong_fx", "factor must differ from 1.0"),
            ("product", "must multiply to 1"),
        )
        for mutation, expected_message in cases:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                manifest, metrics, failures, config = self._write_case(root)
                config_value = json.loads(config.read_text(encoding="utf-8"))
                perturbations = config_value["perturbations"]
                if mutation == "shuffle":
                    perturbations["shuffled_b"]["baseline"][
                        "derangement"
                    ] = False
                elif mutation == "wrong_fx":
                    perturbations["wrong_fx"]["fx"]["factor"] = 1.0
                else:
                    perturbations["product_matched"]["fx"]["factor"] = 0.4
                config.write_text(
                    json.dumps(config_value, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._validate(manifest, metrics, failures, config)

    def test_sorted_serialization_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(root)
            result = self._validate(manifest, metrics, failures, config)
            first = root / "first.json"
            second = root / "second.json"
            first_hash = _write_json(first, result)
            second_hash = _write_json(second, result)
            self.assertEqual(first_hash, second_hash)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_function_and_cli_require_frozen_perturbation_config_hash(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(root)
            with self.assertRaisesRegex(
                ValueError,
                "expected_perturbation_config_sha256 is required",
            ):
                validate_g1_adherence(
                    manifest,
                    metrics,
                    config,
                    metric="psnr",
                    failure_csv_path=failures,
                    equivalence_margin=0.2,
                    bootstrap_iterations=100,
                )

            diagnostic = validate_g1_adherence(
                manifest,
                metrics,
                config,
                metric="psnr",
                failure_csv_path=failures,
                equivalence_margin=0.2,
                bootstrap_iterations=100,
                allow_unfrozen_perturbation_config=True,
            )
            self.assertEqual(diagnostic["claim"]["status"], "PARTIAL")
            self.assertFalse(
                diagnostic["perturbation_config"][
                    "frozen_sha256_verified"
                ]
            )
            self.assertFalse(
                diagnostic["decision_flags"]["main_adherence_gate_pass"]
            )

            output = root / "must_not_exist.json"
            argv = [
                "validate_g1_adherence.py",
                "--expected-manifest",
                str(manifest),
                "--input-csv",
                str(metrics),
                "--failure-csv",
                str(failures),
                "--perturbation-config",
                str(config),
                "--metric",
                "psnr",
                "--equivalence-margin",
                "0.2",
                "--output-json",
                str(output),
            ]
            with (
                patch.object(sys, "argv", argv),
                redirect_stdout(io.StringIO()),
                patch("sys.stderr", new=io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                main()
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse(output.exists())

    def test_cli_writes_sorted_json_and_prints_output_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest, metrics, failures, config = self._write_case(root)
            output = root / "decision.json"
            argv = [
                "validate_g1_adherence.py",
                "--expected-manifest",
                str(manifest),
                "--input-csv",
                str(metrics),
                "--failure-csv",
                str(failures),
                "--perturbation-config",
                str(config),
                "--expected-perturbation-config-sha256",
                file_sha256(config),
                "--metric",
                "psnr",
                "--higher-is-better",
                "--direction-agreement-threshold",
                "0.8",
                "--multiplicity",
                "bonferroni",
                "--equivalence-margin",
                "0.2",
                "--bootstrap-iterations",
                "100",
                "--seed",
                "17",
                "--output-json",
                str(output),
            ]
            captured = io.StringIO()
            with patch.object(sys, "argv", argv), redirect_stdout(captured):
                main()

            self.assertTrue(output.is_file())
            self.assertIn(
                f"output_sha256={file_sha256(output)}",
                captured.getvalue(),
            )
            decoded = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(list(decoded), sorted(decoded))


if __name__ == "__main__":
    unittest.main()
