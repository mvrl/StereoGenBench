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

from analysis_core import file_sha256
from analyze_resolution_ranking import analyze
from prepare_resolution_projection import (
    SCHEMA_VERSION,
    prepare_resolution_projection,
)
from validate_resolution_decision import CONFIG_SCHEMA_VERSION


class ResolutionProjectionTests(unittest.TestCase):
    def _build_case(self, root: Path) -> dict[str, Path | str]:
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / "expected.csv"
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["sample_id", "scene_label"]
            )
            writer.writeheader()
            for index in range(4):
                writer.writerow(
                    {
                        "sample_id": f"s{index}",
                        "scene_label": f"scene_{index}",
                    }
                )

        variants = {
            "official_native": {
                "scope": "shared_ranking",
                "applicable_methods": ["A", "B"],
                "input": {"width": 320, "height": 192},
                "preprocess": {"resize": "bicubic", "crop": "none"},
                "native_output": {"format": "png", "policy": "native"},
                "scoring_grid": {"width": 832, "height": 480},
            },
            "common_input": {
                "scope": "shared_ranking",
                "applicable_methods": ["A", "B"],
                "config_id": "common-input-frozen",
            },
            "a_highres": {
                "scope": "method_only_sensitivity",
                "applicable_methods": ["A"],
                "config_id": "a-highres-frozen",
            },
        }
        expected_cells = [
            {"method": method, "variant": variant}
            for variant, details in variants.items()
            for method in details["applicable_methods"]
        ]
        config = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "experiment_id": "EXP-RES-METHOD-01",
            "ranking_methods": ["A", "B"],
            "reference_variant": "official_native",
            "minimum_coverage": 0.95,
            "minimum_scene_coverage": 0.95,
            "minimum_common_scenes": 2,
            "bootstrap_iterations": 200,
            "seed": 17,
            "metrics": {
                "psnr": {"higher_is_better": True, "unit": "dB"},
                "ssim": {"higher_is_better": True, "unit": "unitless"},
            },
            "variants": variants,
            "expected_cells": expected_cells,
            "families": {
                "quality_primary": {
                    "alpha": 0.05,
                    "multiplicity": "bonferroni",
                }
            },
            "primary_contrasts": [
                {
                    "id": f"{metric}_a_b_common",
                    "metric": metric,
                    "method_a": "A",
                    "method_b": "B",
                    "reference_variant": "official_native",
                    "candidate_variant": "common_input",
                    "family": "quality_primary",
                    "equivalence_margin": None,
                    "equivalence_unit": None,
                }
                for metric in ("psnr", "ssim")
            ],
        }
        config_json = root / "resolution_plan.json"
        config_json.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        base_values = {
            ("A", "official_native"): (30.0, 0.90),
            ("B", "official_native"): (28.0, 0.85),
            ("A", "common_input"): (29.5, 0.89),
            ("B", "common_input"): (28.2, 0.86),
            ("A", "a_highres"): (30.2, 0.91),
        }
        raw_csv = root / "resolution_full.csv"
        with raw_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "method",
                    "variant",
                    "sample_id",
                    "scene_label",
                    "psnr",
                    "ssim",
                    "extra_provenance",
                ],
            )
            writer.writeheader()
            for cell in expected_cells:
                method = str(cell["method"])
                variant = str(cell["variant"])
                psnr, ssim = base_values[(method, variant)]
                for index in range(4):
                    writer.writerow(
                        {
                            "method": method,
                            "variant": variant,
                            "sample_id": f"s{index}",
                            "scene_label": f"scene_{index}",
                            "psnr": psnr + 0.01 * index,
                            "ssim": ssim + 0.001 * index,
                            "extra_provenance": "kept-in-full-only",
                        }
                    )
        return {
            "manifest": manifest,
            "manifest_sha": file_sha256(manifest),
            "config": config_json,
            "config_sha": file_sha256(config_json),
            "raw": raw_csv,
        }

    def _project(
        self,
        case: dict[str, Path | str],
        root: Path,
        *,
        overwrite: bool = False,
    ) -> tuple[dict[str, object], Path, Path]:
        output = root / "shared_psnr.csv"
        summary = root / "shared_psnr.summary.json"
        result = prepare_resolution_projection(
            case["raw"],
            case["manifest"],
            case["config"],
            output,
            summary,
            metric="psnr",
            expected_config_sha256=str(case["config_sha"]),
            expected_manifest_sha256=str(case["manifest_sha"]),
            expected_input_sha256=file_sha256(Path(case["raw"])),
            overwrite=overwrite,
        )
        return result, output, summary

    @staticmethod
    def _read_rows(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    @staticmethod
    def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_complete_projection_is_deterministic_and_analyzer_compatible(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(root / "case")
            result_a, output_a, summary_a = self._project(case, root / "first")
            result_b, output_b, _summary_b = self._project(case, root / "second")

            self.assertEqual(file_sha256(output_a), file_sha256(output_b))
            self.assertEqual(result_a["schema_version"], SCHEMA_VERSION)
            self.assertEqual(result_a["status"], "complete_projection")
            self.assertEqual(result_a["scientific_decision"], "NOT_EVALUATED")
            self.assertEqual(result_a["accounting"]["n_projection_rows"], 16)
            self.assertEqual(result_a["output"]["sha256"], file_sha256(output_a))
            self.assertTrue(summary_a.is_file())
            rows = self._read_rows(output_a)
            self.assertEqual(
                set(rows[0]),
                {"method", "variant", "sample_id", "scene_label", "psnr"},
            )
            self.assertNotIn("a_highres", {row["variant"] for row in rows})
            self.assertEqual(
                result_a["configuration"][
                    "method_only_cells_excluded_from_projection"
                ],
                [{"method": "A", "variant": "a_highres"}],
            )

            report = analyze(
                output_a,
                "psnr",
                "official_native",
                higher_is_better=True,
                bootstrap_iterations=200,
                seed=17,
                expected_manifest_path=Path(case["manifest"]),
                allow_incomplete=False,
            )
            self.assertEqual(report["methods"], ["A", "B"])
            self.assertEqual(
                report["variants"], ["common_input", "official_native"]
            )
            self.assertEqual(
                result_b["output"]["sha256"], result_a["output"]["sha256"]
            )

    def test_existing_outputs_are_not_silently_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(root / "case")
            _result, output, summary = self._project(case, root / "projection")
            original_hashes = (file_sha256(output), file_sha256(summary))
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                self._project(case, root / "projection")
            self.assertEqual(
                (file_sha256(output), file_sha256(summary)),
                original_hashes,
            )
            overwritten, _, _ = self._project(
                case, root / "projection", overwrite=True
            )
            self.assertEqual(overwritten["output"]["sha256"], original_hashes[0])

    def test_config_and_manifest_hash_mismatches_fail_without_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(root / "case")
            output = root / "out.csv"
            summary = root / "summary.json"
            with self.assertRaisesRegex(ValueError, "config.*SHA-256 mismatch"):
                prepare_resolution_projection(
                    case["raw"],
                    case["manifest"],
                    case["config"],
                    output,
                    summary,
                    metric="psnr",
                    expected_config_sha256="0" * 64,
                    expected_manifest_sha256=str(case["manifest_sha"]),
                )
            self.assertFalse(output.exists())
            self.assertFalse(summary.exists())

            with self.assertRaisesRegex(
                ValueError, "Expected manifest SHA-256 mismatch"
            ):
                prepare_resolution_projection(
                    case["raw"],
                    case["manifest"],
                    case["config"],
                    output,
                    summary,
                    metric="psnr",
                    expected_config_sha256=str(case["config_sha"]),
                    expected_manifest_sha256="0" * 64,
                )
            self.assertFalse(output.exists())
            self.assertFalse(summary.exists())

    def test_illegal_cell_duplicate_key_and_nonfinite_metric_fail_closed(
        self,
    ) -> None:
        mutations = ("illegal", "duplicate", "nonfinite")
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                case = self._build_case(root / "case")
                rows = self._read_rows(Path(case["raw"]))
                if mutation == "illegal":
                    rows[0]["method"] = "Unknown"
                    expected_error = "Illegal method/variant cell"
                elif mutation == "duplicate":
                    rows.append(dict(rows[0]))
                    expected_error = "Duplicate method/variant/sample_id"
                else:
                    rows[0]["psnr"] = "nan"
                    expected_error = "Non-finite psnr"
                self._write_rows(Path(case["raw"]), rows)
                with self.assertRaisesRegex(ValueError, expected_error):
                    self._project(case, root / "projection")
                self.assertFalse((root / "projection" / "shared_psnr.csv").exists())

    def test_manifest_scene_mismatch_and_empty_shared_cell_fail_closed(self) -> None:
        for mutation in ("scene", "empty_cell"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                case = self._build_case(root / "case")
                rows = self._read_rows(Path(case["raw"]))
                if mutation == "scene":
                    rows[0]["scene_label"] = "wrong_scene"
                    expected_error = "Manifest scene mismatch"
                else:
                    rows = [
                        row
                        for row in rows
                        if not (
                            row["method"] == "A"
                            and row["variant"] == "common_input"
                        )
                    ]
                    expected_error = "zero successful rows"
                self._write_rows(Path(case["raw"]), rows)
                with self.assertRaisesRegex(ValueError, expected_error):
                    self._project(case, root / "projection")

    def test_incomplete_shared_panel_is_explicit_in_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(root / "case")
            rows = self._read_rows(Path(case["raw"]))
            rows = [
                row
                for row in rows
                if not (
                    row["method"] == "A"
                    and row["variant"] == "common_input"
                    and row["sample_id"] == "s0"
                )
            ]
            self._write_rows(Path(case["raw"]), rows)
            result, output, _summary = self._project(case, root / "projection")
            self.assertEqual(result["status"], "incomplete_projection")
            self.assertEqual(result["scientific_decision"], "NOT_EVALUATED")
            self.assertTrue(
                result["accounting"]["requires_analyzer_allow_incomplete"]
            )
            self.assertFalse(
                result["accounting"]["shared_missing_sets_identical"]
            )
            report = analyze(
                output,
                "psnr",
                "official_native",
                higher_is_better=True,
                bootstrap_iterations=200,
                seed=17,
                expected_manifest_path=Path(case["manifest"]),
                allow_incomplete=True,
            )
            self.assertEqual(report["balanced_sample_count"], 3)

    def test_cli_prints_output_and_summary_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            case = self._build_case(root / "case")
            output = root / "cli_shared.csv"
            summary = root / "cli_summary.json"
            command = [
                sys.executable,
                str(SCRIPT_DIR / "prepare_resolution_projection.py"),
                "--input-csv",
                str(case["raw"]),
                "--expected-input-sha256",
                file_sha256(Path(case["raw"])),
                "--expected-manifest",
                str(case["manifest"]),
                "--expected-manifest-sha256",
                str(case["manifest_sha"]),
                "--config-json",
                str(case["config"]),
                "--expected-config-sha256",
                str(case["config_sha"]),
                "--metric",
                "psnr",
                "--output-csv",
                str(output),
                "--summary-json",
                str(summary),
            ]
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(f"output_sha256={file_sha256(output)}", completed.stdout)
            self.assertIn(
                f"summary_sha256={file_sha256(summary)}", completed.stdout
            )


if __name__ == "__main__":
    unittest.main()
