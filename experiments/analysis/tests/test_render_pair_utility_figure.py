from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from analysis_core import file_sha256
from analyze_paired_baseline import analyze as analyze_paired
from render_pair_utility_figure import (
    _caption_branch,
    render_pair_utility_figure,
)
from validate_pair_decision import validate_pair_decision


HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
METHOD_A = "GenStereo"
METHOD_B = "ZeroStereo"
BIN_A = "[1,10)"
BIN_B = "[100,150]"


class PairUtilityFigureTests(unittest.TestCase):
    def _write_validated_case(
        self,
        root: Path,
    ) -> tuple[Path, Path]:
        manifest = root / "manifest.csv"
        metric_csv = root / "metrics.csv"
        analyzer_json = root / "paired_psnr.json"
        failure_a = root / "failures_a.csv"
        failure_b = root / "failures_b.csv"
        config = root / "pair_config.json"
        decision_json = root / "paired_psnr.decision.json"

        manifest_fields = [
            "sample_id",
            "pair_id",
            "scene_label",
            "frame_index",
            "baseline_cm",
            "baseline_bin_cm",
        ]
        metric_fields = ["method", "variant", *manifest_fields, "psnr"]
        bin_specs = [
            ("near", 5.0, "[1,10)", 30.0, 25.0),
            ("low", 20.0, "[10,30)", 28.0, 25.0),
            ("middle", 45.0, "[30,60)", 26.0, 25.0),
            ("high", 80.0, "[60,100)", 23.0, 24.0),
            ("far", 120.0, "[100,150]", 20.0, 24.0),
        ]
        manifest_rows: list[dict[str, object]] = []
        metric_rows: list[dict[str, object]] = []
        for scene_index in range(1, 5):
            scene = f"scene_{scene_index}"
            scene_offset = 0.1 * scene_index
            for suffix, baseline, bin_name, value_a, value_b in bin_specs:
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
                for method, base_value in (
                    (METHOD_A, value_a),
                    (METHOD_B, value_b),
                ):
                    metric_rows.append(
                        {
                            "method": method,
                            "variant": "official_frozen",
                            **manifest_row,
                            "psnr": base_value + scene_offset,
                        }
                    )

        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=manifest_fields,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(manifest_rows)
        with metric_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=metric_fields,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(metric_rows)
        for failure_path in (failure_a, failure_b):
            with failure_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["sample_id", "stage", "error_type", "error"],
                    lineterminator="\n",
                )
                writer.writeheader()

        report = analyze_paired(
            metric_csv,
            "psnr",
            higher_is_better=True,
            bootstrap_iterations=100,
            seed=23,
            expected_manifest_path=manifest,
        )
        analyzer_json.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        config.write_text(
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
                    "minimum_coverage": 0.95,
                    "minimum_endpoint_scene_coverage": 0.95,
                    "minimum_slope_scene_coverage": 0.95,
                    "minimum_common_scenes": 2,
                    "slope_alternative": "two-sided",
                    "bootstrap_iterations": 100,
                    "seed": 23,
                    "allow_incomplete": False,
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
        decision = validate_pair_decision(
            analyzer_json,
            metric_csv,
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
        self.assertTrue(decision["claim"]["ordering_change_supported"])
        decision_json.write_text(
            json.dumps(decision, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return metric_csv, decision_json

    def _outputs(
        self,
        root: Path,
        label: str,
    ) -> dict[str, Path]:
        output_root = root / label
        return {
            "output_plot_data_csv": output_root / "plot_data.csv",
            "output_png": output_root / "figure.png",
            "output_caption_txt": output_root / "caption.txt",
            "output_caption_json": output_root / "caption.json",
        }

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_renders_ordering_branch_with_n_coverage_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metric_csv, decision_json = self._write_validated_case(root)
            outputs = self._outputs(root, "render_a")
            metadata = render_pair_utility_figure(
                metric_csv,
                decision_json,
                **outputs,
            )

            self.assertEqual(metadata["caption_branch"], "ORDERING_SUPPORTED")
            self.assertEqual(metadata["comparison_scope"], "within_G0")
            self.assertEqual(metadata["methods"], [METHOD_A, METHOD_B])
            self.assertEqual(metadata["coverage"]["n_common_samples"], 20)
            self.assertEqual(
                metadata["source_hashes"]["metric_csv"],
                file_sha256(metric_csv),
            )
            self.assertIn(
                "comes from the validated decision JSON",
                outputs["output_caption_txt"].read_text(encoding="utf-8"),
            )
            for path in outputs.values():
                self.assertTrue(path.is_file())

            with outputs["output_plot_data_csv"].open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 10)
            self.assertEqual(
                {
                    float(row["realized_baseline_cm"])
                    for row in rows
                },
                {5.0, 20.0, 45.0, 80.0, 120.0},
            )
            self.assertTrue(all(row["n_scenes"] == "4" for row in rows))
            self.assertTrue(
                all(row["global_common_sample_coverage"] == "1" for row in rows)
            )

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_identical_inputs_render_identical_artifact_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metric_csv, decision_json = self._write_validated_case(root)
            first = render_pair_utility_figure(
                metric_csv,
                decision_json,
                **self._outputs(root, "first"),
            )
            second = render_pair_utility_figure(
                metric_csv,
                decision_json,
                **self._outputs(root, "second"),
            )
            self.assertEqual(first, second)
            self.assertEqual(
                first["artifact_hashes"],
                second["artifact_hashes"],
            )

    def test_caption_branch_never_infers_from_curves(self) -> None:
        self.assertEqual(
            _caption_branch(
                claim_status="VERIFIED_POSITIVE",
                ordering_supported=True,
                slope_supported=False,
            ),
            "ORDERING_SUPPORTED",
        )
        self.assertEqual(
            _caption_branch(
                claim_status="VERIFIED_POSITIVE",
                ordering_supported=False,
                slope_supported=True,
            ),
            "SLOPE_ONLY",
        )
        self.assertEqual(
            _caption_branch(
                claim_status="VALID_NEGATIVE",
                ordering_supported=False,
                slope_supported=False,
            ),
            "VALID_NEGATIVE",
        )
        self.assertEqual(
            _caption_branch(
                claim_status="PARTIAL",
                ordering_supported=False,
                slope_supported=False,
            ),
            "PARTIAL",
        )
        with self.assertRaisesRegex(ValueError, "must support"):
            _caption_branch(
                claim_status="VERIFIED_POSITIVE",
                ordering_supported=False,
                slope_supported=False,
            )

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_hash_mismatch_fails_before_outputs_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metric_csv, decision_json = self._write_validated_case(root)
            with metric_csv.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            outputs = self._outputs(root, "rejected")
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                render_pair_utility_figure(
                    metric_csv,
                    decision_json,
                    **outputs,
                )
            self.assertTrue(all(not path.exists() for path in outputs.values()))

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_rejects_any_method_outside_the_g0_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metric_csv, decision_json = self._write_validated_case(root)
            with metric_csv.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(
                    [
                        "OtherMethod",
                        "official_frozen",
                        "extra",
                        "extra",
                        "scene_extra",
                        40,
                        5,
                        "[1,10)",
                        10,
                    ]
                )
            decision = json.loads(decision_json.read_text(encoding="utf-8"))
            decision["inputs"]["metric_csv_sha256"] = file_sha256(metric_csv)
            decision_json.write_text(
                json.dumps(decision, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            outputs = self._outputs(root, "rejected_method")
            with self.assertRaisesRegex(ValueError, "permits only"):
                render_pair_utility_figure(
                    metric_csv,
                    decision_json,
                    **outputs,
                )


if __name__ == "__main__":
    unittest.main()
