from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from analysis_core import file_sha256
from analyze_paired_baseline import analyze as analyze_paired
from merge_paired_metrics import merge_paired_metrics


METHOD_A = "GenStereo"
METHOD_B = "ZeroStereo"
VARIANT = "official_native"
BASE_FIELDS = [
    "method",
    "variant",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
    "prediction_relpath",
    "prediction_sha256",
    "target_rgb_relpath",
    "prediction_native_width",
    "prediction_native_height",
    "target_native_width",
    "target_native_height",
    "score_width",
    "score_height",
    "psnr",
    "ssim",
]
FAILURE_FIELDS = ["sample_id", "stage", "error_type", "error"]


class PairedMetricMergeTests(unittest.TestCase):
    def _write_csv(
        self,
        path: Path,
        fieldnames: list[str],
        rows: list[dict[str, object]],
    ) -> None:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=fieldnames,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)

    def _write_case(self, root: Path) -> dict[str, object]:
        manifest = root / "manifest.csv"
        metric_a = root / "metrics_a.csv"
        metric_b = root / "metrics_b.csv"
        failure_a = root / "failures_a.csv"
        failure_b = root / "failures_b.csv"
        output = root / "merged.csv"
        summary = root / "merged.summary.json"

        manifest_fields = [
            "sample_id",
            "pair_id",
            "scene_label",
            "frame_index",
            "baseline_cm",
            "baseline_bin_cm",
            "target_rgb_relpath",
        ]
        manifest_rows: list[dict[str, object]] = []
        rows_by_method: dict[str, list[dict[str, object]]] = {
            METHOD_A: [],
            METHOD_B: [],
        }
        for scene in ("s2", "s1", "s3"):
            for suffix, baseline, bin_name in (
                ("near", 5, "[1,10)"),
                ("far", 120, "[100,150]"),
            ):
                sample_id = f"{scene}_{suffix}"
                manifest_row = {
                    "sample_id": sample_id,
                    "pair_id": sample_id,
                    "scene_label": scene,
                    "frame_index": 40,
                    "baseline_cm": baseline,
                    "baseline_bin_cm": bin_name,
                    "target_rgb_relpath": f"targets/{sample_id}.mp4",
                }
                manifest_rows.append(manifest_row)
                for method in (METHOD_A, METHOD_B):
                    if method == METHOD_A:
                        psnr = 30.0 if suffix == "near" else 20.0
                        ssim = 0.95 if suffix == "near" else 0.75
                    else:
                        psnr = 25.0 if suffix == "near" else 24.0
                        ssim = 0.85 if suffix == "near" else 0.80
                    rows_by_method[method].append(
                        {
                            "method": method,
                            "variant": VARIANT,
                            **manifest_row,
                            "prediction_relpath": (
                                f"{method}/{sample_id}.png"
                            ),
                            "prediction_sha256": hashlib.sha256(
                                f"fixture:{method}/{sample_id}".encode()
                            ).hexdigest(),
                            "prediction_native_width": 1024,
                            "prediction_native_height": 576,
                            "target_native_width": 1024,
                            "target_native_height": 576,
                            "score_width": 512,
                            "score_height": 288,
                            "psnr": psnr,
                            "ssim": ssim,
                        }
                    )

        self._write_csv(manifest, manifest_fields, manifest_rows)
        self._write_csv(metric_a, BASE_FIELDS, rows_by_method[METHOD_A])
        self._write_csv(metric_b, BASE_FIELDS, rows_by_method[METHOD_B])
        self._write_csv(failure_a, FAILURE_FIELDS, [])
        self._write_csv(failure_b, FAILURE_FIELDS, [])
        return {
            "manifest": manifest,
            "metric_a": metric_a,
            "metric_b": metric_b,
            "failure_a": failure_a,
            "failure_b": failure_b,
            "output": output,
            "summary": summary,
            "rows_a": rows_by_method[METHOD_A],
            "rows_b": rows_by_method[METHOD_B],
        }

    def _merge(
        self,
        case: dict[str, object],
        *,
        allow_incomplete: bool = False,
        overwrite: bool = False,
    ) -> dict[str, object]:
        return merge_paired_metrics(
            case["manifest"],
            case["metric_a"],
            case["metric_b"],
            case["failure_a"],
            case["failure_b"],
            case["output"],
            case["summary"],
            expected_manifest_sha256=file_sha256(case["manifest"]),
            method_a=METHOD_A,
            method_b=METHOD_B,
            expected_variant=VARIANT,
            required_metrics=("psnr", "ssim"),
            allow_incomplete=allow_incomplete,
            overwrite=overwrite,
        )

    def _rewrite_metric(
        self,
        case: dict[str, object],
        method: str,
        rows: list[dict[str, object]],
    ) -> None:
        path = case["metric_a"] if method == METHOD_A else case["metric_b"]
        self._write_csv(path, BASE_FIELDS, rows)
        case["rows_a" if method == METHOD_A else "rows_b"] = rows

    def test_complete_merge_is_deterministic_and_analyzer_compatible(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = self._write_case(root)
            summary = self._merge(first)
            first_bytes = first["output"].read_bytes()

            second_root = root / "second"
            second_root.mkdir()
            second = self._write_case(second_root)
            self._merge(second)
            self.assertEqual(first_bytes, second["output"].read_bytes())

            with first["output"].open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(
                [(row["sample_id"], row["method"]) for row in rows[:4]],
                [
                    ("s2_near", METHOD_A),
                    ("s2_near", METHOD_B),
                    ("s2_far", METHOD_A),
                    ("s2_far", METHOD_B),
                ],
            )
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["accounting"]["n_output_rows"], 12)
            self.assertTrue(
                summary["provenance"]["expected_manifest"][
                    "frozen_sha256_verified"
                ]
            )
            analyzer = analyze_paired(
                first["output"],
                "psnr",
                higher_is_better=True,
                bootstrap_iterations=50,
                seed=7,
                expected_manifest_path=first["manifest"],
                allow_incomplete=False,
            )
            self.assertEqual(analyzer["balanced_sample_count"], 6)

    def test_duplicate_method_sample_key_fails_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            rows = list(case["rows_a"])
            rows.append(dict(rows[0]))
            self._rewrite_metric(case, METHOD_A, rows)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                self._merge(case)
            self.assertFalse(case["output"].exists())
            self.assertFalse(case["summary"].exists())

    def test_manifest_metadata_mismatch_fails_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            rows = [dict(row) for row in case["rows_a"]]
            rows[0]["baseline_cm"] = 6
            self._rewrite_metric(case, METHOD_A, rows)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                self._merge(case)
            self.assertFalse(case["output"].exists())

    def test_asymmetric_failure_sets_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            missing_id = case["rows_a"][0]["sample_id"]
            rows_a = [
                row
                for row in case["rows_a"]
                if row["sample_id"] != missing_id
            ]
            self._rewrite_metric(case, METHOD_A, rows_a)
            self._write_csv(
                case["failure_a"],
                FAILURE_FIELDS,
                [
                    {
                        "sample_id": missing_id,
                        "stage": "inference",
                        "error_type": "SyntheticFailure",
                        "error": "fixture",
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "Asymmetric"):
                self._merge(case, allow_incomplete=True)
            self.assertFalse(case["output"].exists())

    def test_symmetric_failures_require_explicit_incomplete_mode(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            missing_id = case["rows_a"][0]["sample_id"]
            for method in (METHOD_A, METHOD_B):
                key = "rows_a" if method == METHOD_A else "rows_b"
                rows = [
                    row
                    for row in case[key]
                    if row["sample_id"] != missing_id
                ]
                self._rewrite_metric(case, method, rows)
                failure_path = (
                    case["failure_a"]
                    if method == METHOD_A
                    else case["failure_b"]
                )
                self._write_csv(
                    failure_path,
                    FAILURE_FIELDS,
                    [
                        {
                            "sample_id": missing_id,
                            "stage": "inference",
                            "error_type": "SyntheticFailure",
                            "error": "fixture",
                        }
                    ],
                )
            with self.assertRaisesRegex(ValueError, "allow-incomplete"):
                self._merge(case)
            self.assertFalse(case["output"].exists())

            summary = self._merge(case, allow_incomplete=True)
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(
                summary["accounting"]["failure_sample_ids"],
                [missing_id],
            )
            self.assertEqual(summary["accounting"]["n_output_rows"], 10)

    def test_unaccounted_missing_sample_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            missing_id = case["rows_a"][0]["sample_id"]
            for method in (METHOD_A, METHOD_B):
                key = "rows_a" if method == METHOD_A else "rows_b"
                rows = [
                    row
                    for row in case[key]
                    if row["sample_id"] != missing_id
                ]
                self._rewrite_metric(case, method, rows)
            with self.assertRaisesRegex(ValueError, "do not exactly account"):
                self._merge(case, allow_incomplete=True)
            self.assertFalse(case["output"].exists())

    def test_manifest_hash_mismatch_fails_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                merge_paired_metrics(
                    case["manifest"],
                    case["metric_a"],
                    case["metric_b"],
                    case["failure_a"],
                    case["failure_b"],
                    case["output"],
                    case["summary"],
                    expected_manifest_sha256="0" * 64,
                    method_a=METHOD_A,
                    method_b=METHOD_B,
                    expected_variant=VARIANT,
                )
            self.assertFalse(case["output"].exists())

    def test_existing_outputs_are_not_silently_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            self._merge(case)
            original = case["output"].read_bytes()
            with self.assertRaises(FileExistsError):
                self._merge(case)
            self.assertEqual(case["output"].read_bytes(), original)
            overwritten = self._merge(case, overwrite=True)
            self.assertEqual(overwritten["status"], "complete")

    def test_summary_is_valid_json_and_matches_output_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            self._merge(case)
            persisted = json.loads(
                case["summary"].read_text(encoding="utf-8")
            )
            self.assertEqual(
                persisted["output"]["sha256"],
                file_sha256(case["output"]),
            )

    def test_scientific_cli_writes_both_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case = self._write_case(Path(temp_dir))
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "merge_paired_metrics.py"),
                    "--expected-manifest",
                    str(case["manifest"]),
                    "--expected-manifest-sha256",
                    file_sha256(case["manifest"]),
                    "--metric-csv-a",
                    str(case["metric_a"]),
                    "--metric-csv-b",
                    str(case["metric_b"]),
                    "--failure-csv-a",
                    str(case["failure_a"]),
                    "--failure-csv-b",
                    str(case["failure_b"]),
                    "--method-a",
                    METHOD_A,
                    "--method-b",
                    METHOD_B,
                    "--expected-variant",
                    VARIANT,
                    "--required-metrics",
                    "psnr",
                    "ssim",
                    "--output-csv",
                    str(case["output"]),
                    "--summary-json",
                    str(case["summary"]),
                ],
                cwd=SCRIPT_DIR,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("output_sha256=", completed.stdout)
            self.assertTrue(case["output"].is_file())
            self.assertTrue(case["summary"].is_file())


if __name__ == "__main__":
    unittest.main()
