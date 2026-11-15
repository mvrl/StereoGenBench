from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from analyze_paired_baseline import analyze as analyze_paired
from analyze_resolution_ranking import analyze as analyze_resolution
from prepare_paired_manifest import prepare_manifest
from score_frame_predictions import (
    load_manifest,
    prediction_path_for_row,
    score_images,
)


class ServerAnalysisTests(unittest.TestCase):
    def test_frame_scorer_metrics_are_tidy_and_finite(self) -> None:
        target = np.zeros((16, 16, 3), dtype=np.uint8)
        prediction = target.copy()
        prediction[4:12, 4:12] = 20
        values = score_images(
            prediction,
            target,
            ("psnr", "ssim"),
        )
        self.assertEqual(set(values), {"psnr", "ssim"})
        self.assertTrue(np.isfinite(values["psnr"]))
        self.assertTrue(np.isfinite(values["ssim"]))
        self.assertLess(values["ssim"], 1.0)

    def test_frame_scorer_rejects_prediction_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with self.assertRaisesRegex(ValueError, "escapes"):
                prediction_path_for_row(
                    root,
                    "../{sample_id}.png",
                    {"sample_id": "sample"},
                )

    def test_frame_scorer_rejects_duplicate_sample_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "manifest.csv"
            fieldnames = [
                "sample_id",
                "pair_id",
                "scene_label",
                "frame_index",
                "baseline_cm",
                "baseline_bin_cm",
                "target_rgb_relpath",
            ]
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for _ in range(2):
                    writer.writerow(
                        {
                            "sample_id": "duplicate",
                            "pair_id": "pair",
                            "scene_label": "scene",
                            "frame_index": 40,
                            "baseline_cm": 20,
                            "baseline_bin_cm": "[10,30)",
                            "target_rgb_relpath": "target.mp4",
                        }
                    )
            with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
                load_manifest(manifest)

    def test_prepare_manifest_expands_frames_and_checks_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_root = root / "dataset"
            scene_dir = dataset_root / "eval" / "Uniform" / "scene_000001"
            scene_dir.mkdir(parents=True)
            for name in (
                "cam_00_rgb.mp4",
                "cam_03_rgb.mp4",
                "cam_00_depth.mkv",
                "cam_03_depth.mkv",
                "trajectory.json",
            ):
                (scene_dir / name).write_bytes(b"x")
            (scene_dir / "baseline.json").write_text(
                json.dumps(
                    {
                        "camera_intrinsics": {
                            "focal_length_mm": 24.0,
                            "sensor_width_mm": 24.0,
                        },
                        "pairwise_pairs": [
                            {
                                "camera_index_a": 0,
                                "camera_index_b": 3,
                                "baseline_cm": 45.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            candidate_csv = root / "candidate.csv"
            with candidate_csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "scene_path",
                        "scene_label",
                        "scene_index",
                        "target_camera_index",
                        "baseline_cm",
                        "baseline_bin_cm",
                        "scene_bin_coverage",
                        "analysis_frames",
                    ],
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "scene_path": "eval/Uniform/scene_000001",
                        "scene_label": "scene_one",
                        "scene_index": "1",
                        "target_camera_index": "3",
                        "baseline_cm": "45",
                        "baseline_bin_cm": "[30,60)",
                        "scene_bin_coverage": "4",
                        "analysis_frames": "20;40",
                    }
                )

            output_csv = root / "manifest.csv"
            summary_json = root / "manifest.json"
            summary = prepare_manifest(
                candidate_csv,
                dataset_root,
                output_csv,
                summary_json,
                check_files=True,
            )
            self.assertEqual(summary["scene_count"], 1)
            self.assertEqual(summary["scene_pair_count"], 1)
            self.assertEqual(summary["frame_sample_count"], 2)
            with output_csv.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["frame_index"] for row in rows], ["20", "40"])
            self.assertTrue(all("c00_c03" in row["sample_id"] for row in rows))
            self.assertTrue(all(row["fx_px"] == "1280" for row in rows))
            self.assertTrue(all(row["baseline_m"] == "0.45" for row in rows))

    def test_prepare_all_candidate_manifest_accepts_frame_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            candidate_csv = root / "candidate.csv"
            with candidate_csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "scene_path",
                        "scene_label",
                        "scene_index",
                        "target_camera_index",
                        "baseline_cm",
                        "baseline_bin_cm",
                    ],
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "scene_path": "eval/Uniform/scene_000001",
                        "scene_label": "scene_one",
                        "scene_index": "1",
                        "target_camera_index": "2",
                        "baseline_cm": "25",
                        "baseline_bin_cm": "[10,30)",
                    }
                )
            summary = prepare_manifest(
                candidate_csv,
                root / "unused",
                root / "manifest.csv",
                root / "manifest.json",
                check_files=False,
                analysis_frames=(40,),
            )
            self.assertEqual(summary["frame_sample_count"], 1)
            self.assertEqual(summary["frames"], [40])

    def test_paired_analysis_detects_order_reversal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "paired.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "method",
                        "sample_id",
                        "pair_id",
                        "scene_label",
                        "frame_index",
                        "baseline_cm",
                        "baseline_bin_cm",
                        "psnr",
                    ],
                    lineterminator="\n",
                )
                writer.writeheader()
                for scene in ("s1", "s2"):
                    for frame in (20, 40):
                        for method, near, far in (
                            ("A", 30, 18),
                            ("B", 25, 22),
                        ):
                            writer.writerow(
                                {
                                    "method": method,
                                    "sample_id": f"{scene}_near_f{frame}",
                                    "pair_id": f"{scene}_near",
                                    "scene_label": scene,
                                    "frame_index": frame,
                                    "baseline_cm": 5,
                                    "baseline_bin_cm": "[1,10)",
                                    "psnr": near,
                                }
                            )
                            writer.writerow(
                                {
                                    "method": method,
                                    "sample_id": f"{scene}_far_f{frame}",
                                    "pair_id": f"{scene}_far",
                                    "scene_label": scene,
                                    "frame_index": frame,
                                    "baseline_cm": 120,
                                    "baseline_bin_cm": "[100,150]",
                                    "psnr": far,
                                }
                            )
            report = analyze_paired(
                path,
                "psnr",
                higher_is_better=True,
                bootstrap_iterations=100,
                seed=7,
            )
            comparisons = report["balanced_cross_bin_comparisons"]
            self.assertEqual(len(comparisons), 1)
            reversals = comparisons[0]["pairwise_method_contrasts"]
            self.assertEqual(len(reversals), 1)
            self.assertEqual(
                {reversals[0]["method_a"], reversals[0]["method_b"]}, {"A", "B"}
            )
            self.assertTrue(reversals[0]["uncertainty_supported_sign_flip"])

    def test_resolution_analysis_detects_flip_and_paired_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "resolution.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "method",
                        "variant",
                        "sample_id",
                        "scene_label",
                        "psnr",
                    ],
                    lineterminator="\n",
                )
                writer.writeheader()
                for scene in ("s1", "s2", "s3"):
                    for method, native, resized in (
                        ("A", 30, 20),
                        ("B", 25, 24),
                    ):
                        writer.writerow(
                            {
                                "method": method,
                                "variant": "native",
                                "sample_id": f"{scene}_f40",
                                "scene_label": scene,
                                "psnr": native,
                            }
                        )
                        writer.writerow(
                            {
                                "method": method,
                                "variant": "resized",
                                "sample_id": f"{scene}_f40",
                                "scene_label": scene,
                                "psnr": resized,
                            }
                        )
            report = analyze_resolution(
                path,
                "psnr",
                "native",
                higher_is_better=True,
                bootstrap_iterations=100,
                seed=11,
            )
            self.assertEqual(len(report["paired_method_ordering_contrasts"]), 1)
            self.assertTrue(
                report["paired_method_ordering_contrasts"][0][
                    "uncertainty_supported_ordering_flip"
                ]
            )
            self.assertEqual(len(report["paired_method_deltas"]), 2)
            self.assertAlmostEqual(
                report["variant_rank_correlations"][0]["spearman_rho"], -1.0
            )


if __name__ == "__main__":
    unittest.main()
