from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


EVALUATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVALUATION_ROOT / "metrics"))
sys.path.insert(0, str(EVALUATION_ROOT / "manifests"))

from build_primary_pair_manifest import build_rows, write_manifest  # noqa: E402
from metric_contracts import (  # noqa: E402
    EMATCH_DEFAULT_SCORE,
    aggregate_psnr,
    ematch_set_error,
    psnr_record_complete,
    psnr_uint8,
    requires_gt_disparity,
    resolve_dataset_path,
    ssim_uint8,
)
from release_io import (  # noqa: E402
    json_dumps,
    machine_provenance,
    safe_manifest_reference,
    safe_path_reference,
)


class MetricContractTests(unittest.TestCase):
    def test_psnr_uint8_known_values(self) -> None:
        black = np.zeros((8, 8, 3), dtype=np.uint8)
        white = np.full((8, 8, 3), 255, dtype=np.uint8)
        self.assertTrue(math.isinf(psnr_uint8(black, black)))
        self.assertAlmostEqual(psnr_uint8(black, white), 0.0, places=12)

    def test_all_perfect_psnr_aggregate_is_strict_json_safe(self) -> None:
        result = aggregate_psnr([float("inf"), float("inf")])
        self.assertIsNone(result["psnr"])
        self.assertIs(result["psnr_is_infinite"], True)
        self.assertEqual(result["psnr_infinite_frame_count"], 2)
        self.assertEqual(result["psnr_finite_frame_count"], 0)
        self.assertEqual(result["psnr_valid_frame_count"], 2)
        self.assertTrue(psnr_record_complete(result))
        payload = json_dumps(result, sort_keys=True)
        self.assertNotIn("Infinity", payload)
        self.assertNotIn("NaN", payload)
        self.assertEqual(json.loads(payload), result)

    def test_mixed_perfect_and_finite_psnr_aggregate_is_infinite(self) -> None:
        result = aggregate_psnr([float("inf"), 12.5, 20.0])
        self.assertIsNone(result["psnr"])
        self.assertIs(result["psnr_is_infinite"], True)
        self.assertEqual(result["psnr_infinite_frame_count"], 1)
        self.assertEqual(result["psnr_finite_frame_count"], 2)
        self.assertEqual(result["psnr_valid_frame_count"], 3)
        self.assertTrue(psnr_record_complete(result))

    def test_ssim_uint8_known_values(self) -> None:
        black = np.zeros((8, 8, 3), dtype=np.uint8)
        white = np.full((8, 8, 3), 255, dtype=np.uint8)
        self.assertAlmostEqual(ssim_uint8(black, black), 1.0, places=12)
        expected = (0.01 * 255.0) ** 2 / (
            255.0**2 + (0.01 * 255.0) ** 2
        )
        self.assertAlmostEqual(ssim_uint8(black, white), expected, places=12)

    def test_submitted_ematch_default_is_containment(self) -> None:
        self.assertEqual(EMATCH_DEFAULT_SCORE, "containment")
        containment = ematch_set_error({1, 2, 3, 4}, {3, 4, 5})
        self.assertAlmostEqual(containment["e_match"], 100.0 / 3.0)
        self.assertEqual(containment["e_match_denominator"], 3)

        jaccard = ematch_set_error(
            {1, 2, 3, 4}, {3, 4, 5}, score="jaccard"
        )
        self.assertAlmostEqual(jaccard["e_match"], 60.0)

    def test_ematch_empty_set_semantics(self) -> None:
        both_empty = ematch_set_error(set(), set())
        self.assertIsNone(both_empty["e_match"])
        self.assertEqual(both_empty["e_match_empty_set_case"], "both_empty")

        one_empty = ematch_set_error({1}, set())
        self.assertEqual(one_empty["e_match"], 100.0)
        self.assertEqual(one_empty["e_match_empty_set_case"], "one_empty")

    def test_disparity_is_required_only_for_sd_gt(self) -> None:
        self.assertFalse(requires_gt_disparity({"psnr", "ssim", "lpips"}))
        self.assertFalse(requires_gt_disparity({"ematch", "sd_fs"}))
        self.assertTrue(requires_gt_disparity({"sd_gt"}))
        with self.assertRaisesRegex(ValueError, "gt_disparity_npz.*empty"):
            resolve_dataset_path("", Path("dataset"), "gt_disparity_npz")
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "escapes DATASET_ROOT"):
                resolve_dataset_path(
                    "../outside.mp4", Path(temp), "source_rgb"
                )


class ManifestBuilderTests(unittest.TestCase):
    @staticmethod
    def _write_scene(
        root: Path, map_split: str, regime: str, map_name: str, scene_name: str
    ) -> None:
        scene = root / "eval" / map_split / regime / map_name / scene_name
        scene.mkdir(parents=True)
        (scene / "_scene_complete.json").write_text(
            json.dumps({"scene_label": f"{map_name}_source_scene_7"}),
            encoding="utf-8",
        )
        baseline = {
            "scene_label": f"{map_name}_source_scene_7",
            "primary_stereo_pair": {
                "left_camera": f"{map_name}_source_scene_7_Cam_00",
                "right_camera": f"{map_name}_source_scene_7_Cam_01",
            },
            "camera_intrinsics": {
                "focal_length_mm": 18.0,
                "sensor_width_mm": 24.0,
            },
            "pairwise_pairs": [
                {
                    "camera_index_a": 0,
                    "camera_index_b": 1,
                    "baseline_cm": 6.4,
                }
            ],
        }
        (scene / "baseline.json").write_text(
            json.dumps(baseline), encoding="utf-8"
        )
        (scene / "trajectory.json").write_text("{}", encoding="utf-8")
        for name in (
            "cam_00_rgb.mp4",
            "cam_01_rgb.mp4",
            "cam_00_depth.mkv",
            "cam_01_depth.mkv",
        ):
            (scene / name).touch()

    def test_manifest_is_sorted_relative_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for map_split, regime in (
                ("MapSeenInTrain", "IPD_Gaussian"),
                ("MapSeenInTrain", "Uniform"),
                ("MapUnseenInTrain", "IPD_Gaussian"),
                ("MapUnseenInTrain", "Uniform"),
            ):
                self._write_scene(root, map_split, regime, "Map_Z", "scene_000001")
            args = SimpleNamespace(
                skip_video_probe=True,
                frames=81,
                width=1280,
                height=1280,
                fps=15.0,
            )
            rows = build_rows(root, args)
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                [row["sample_view_id"] for row in rows],
                sorted(row["sample_view_id"] for row in rows),
            )
            for row in rows:
                self.assertFalse(Path(row["source_rgb"]).is_absolute())
                self.assertEqual(row["gt_disparity_npz"], "")
                self.assertEqual(row["frames"], 81)
                self.assertAlmostEqual(float(row["baseline_m"]), 0.064)
                self.assertAlmostEqual(float(row["fx_px"]), 960.0)

            first = root / "first.csv"
            second = root / "second.csv"
            write_manifest(first, rows)
            write_manifest(second, rows)
            self.assertEqual(first.read_bytes(), second.read_bytes())


class ReleasePrivacyTests(unittest.TestCase):
    def test_machine_provenance_requires_explicit_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            file_path = root / "nested" / "result.json"
            safe = safe_path_reference(file_path, root, "OUTPUT_ROOT")
            self.assertEqual(safe, "OUTPUT_ROOT/nested/result.json")
            self.assertNotIn(str(root), safe)

            external = safe_manifest_reference(str(root / "private.mp4"))
            self.assertIsNotNone(external)
            assert external is not None
            self.assertIn("EXTERNAL_REDACTED_", external)
            self.assertNotIn(str(root), external)

            default = machine_provenance(False, paths={"result": file_path})
            self.assertEqual(default, {"machine_provenance_included": False})
            self.assertNotIn("machine_provenance", default)

            opted_in = machine_provenance(
                True, paths={"result": file_path}
            )
            self.assertIs(opted_in["machine_provenance_included"], True)
            machine = opted_in["machine_provenance"]
            self.assertTrue(machine["host"])
            self.assertTrue(Path(machine["absolute_paths"]["result"]).is_absolute())


class EvaluatorIntegrationTests(unittest.TestCase):
    SAMPLE_VIEW_ID = "synthetic_sample__left"

    @staticmethod
    def _write_lossless_video(path: Path, frames: list[np.ndarray]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        container_path = path if path.suffix == ".mkv" else path.with_suffix(".mkv")
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(container_path),
            cv2.VideoWriter_fourcc(*"FFV1"),
            5.0,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("OpenCV FFV1 writer is unavailable")
        for frame in frames:
            writer.write(frame)
        writer.release()
        if container_path != path:
            container_path.replace(path)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"could not reopen synthetic video: {path.name}")
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(frames):
                raise RuntimeError("synthetic video frame count mismatch")
        finally:
            cap.release()

    @classmethod
    def _prepare_case(
        cls,
        root: Path,
        target_frames: list[np.ndarray],
        prediction_frames: list[np.ndarray] | None,
    ) -> tuple[Path, Path, Path, Path]:
        dataset_root = root / "dataset"
        pred_root = root / "predictions"
        output_root = root / "outputs"
        manifest = root / "manifest.csv"
        dataset_root.mkdir(parents=True)

        target_path = dataset_root / "target.mkv"
        source_path = dataset_root / "source.mkv"
        cls._write_lossless_video(target_path, target_frames)
        shutil.copy2(target_path, source_path)

        pred_path = (
            pred_root
            / cls.SAMPLE_VIEW_ID
            / "generated_right.mp4"
        )
        pred_path.parent.mkdir(parents=True)
        if prediction_frames is None:
            shutil.copy2(target_path, pred_path)
        else:
            cls._write_lossless_video(pred_path, prediction_frames)

        fieldnames = [
            "manifest_version",
            "group",
            "map_split",
            "regime",
            "map_name",
            "scene_name",
            "scene_label",
            "sample_id",
            "sample_view_id",
            "source_view",
            "target_view",
            "source_camera",
            "target_camera",
            "relative_scene_dir",
            "source_rgb",
            "target_rgb",
            "source_depth",
            "target_depth",
            "gt_disparity_npz",
            "baseline_json",
            "trajectory_json",
            "frames",
            "width",
            "height",
            "fps",
            "baseline_m",
            "fx_px",
        ]
        row = {key: "" for key in fieldnames}
        row.update(
            {
                "manifest_version": "integration-test-v1",
                "group": "seen_uniform",
                "map_split": "MapSeenInTrain",
                "regime": "Uniform",
                "map_name": "Synthetic",
                "scene_name": "scene_000000",
                "scene_label": "synthetic_scene",
                "sample_id": "synthetic_sample",
                "sample_view_id": cls.SAMPLE_VIEW_ID,
                "source_view": "left",
                "target_view": "right",
                "source_camera": "cam_00",
                "target_camera": "cam_01",
                "relative_scene_dir": ".",
                "source_rgb": "source.mkv",
                "target_rgb": "target.mkv",
                "frames": str(len(target_frames)),
                "width": str(target_frames[0].shape[1]),
                "height": str(target_frames[0].shape[0]),
                "fps": "5",
                "baseline_m": "0.064",
                "fx_px": "12",
            }
        )
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)
        return manifest, dataset_root, pred_root, output_root

    @classmethod
    def _run_evaluator(
        cls,
        manifest: Path,
        dataset_root: Path,
        pred_root: Path,
        output_root: Path,
        variant: str,
        *,
        skip_existing: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        command = [
            sys.executable,
            str(EVALUATION_ROOT / "metrics" / "evaluate_stereogenbench_metrics.py"),
            "--manifest",
            str(manifest),
            "--dataset-root",
            str(dataset_root),
            "--pred-root",
            str(pred_root),
            "--model-name",
            "integration_model",
            "--variant",
            variant,
            "--output-root",
            str(output_root),
            "--metrics",
            "psnr",
            "ssim",
            "--height",
            "16",
            "--width",
            "16",
            "--device",
            "cpu",
            "--fail-fast",
            "--save-frame-metrics",
        ]
        if skip_existing:
            command.append("--skip-existing")
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if completed.returncode:
            raise AssertionError(
                f"evaluator failed ({completed.returncode}): "
                f"{completed.stdout}\n{completed.stderr}"
            )
        return completed

    @staticmethod
    def _strict_json_load(path: Path) -> dict[str, object]:
        def reject_constant(value: str) -> None:
            raise ValueError(f"non-standard JSON constant: {value}")

        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
        )

    def test_all_perfect_cli_is_json_safe_private_and_skip_complete(self) -> None:
        black = np.zeros((16, 16, 3), dtype=np.uint8)
        white = np.full((16, 16, 3), 255, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            manifest, dataset, predictions, outputs = self._prepare_case(
                root, [black, white], None
            )
            self._run_evaluator(
                manifest, dataset, predictions, outputs, "all_perfect"
            )
            result_path = (
                outputs
                / "integration_model"
                / "all_perfect"
                / self.SAMPLE_VIEW_ID
                / "metrics.json"
            )
            record = self._strict_json_load(result_path)
            self.assertIsNone(record["psnr"])
            self.assertIs(record["psnr_is_infinite"], True)
            self.assertEqual(record["psnr_infinite_frame_count"], 2)
            self.assertEqual(record["psnr_finite_frame_count"], 0)
            self.assertEqual(record["psnr_valid_frame_count"], 2)
            self.assertEqual(record["ssim"], 1.0)
            self.assertIs(record["machine_provenance_included"], False)
            self.assertNotIn("machine_provenance", record)
            self.assertEqual(
                record["prediction"],
                f"PRED_ROOT/{self.SAMPLE_VIEW_ID}/generated_right.mp4",
            )
            self.assertEqual(record["left_rgb"], "DATASET_ROOT/source.mkv")
            self.assertEqual(record["target_rgb"], "DATASET_ROOT/target.mkv")
            raw_result = result_path.read_text(encoding="utf-8")
            self.assertNotIn(str(root), raw_result)
            self.assertNotIn("Infinity", raw_result)
            self.assertNotIn("NaN", raw_result)
            before = hashlib.sha256(result_path.read_bytes()).hexdigest()

            self._run_evaluator(
                manifest,
                dataset,
                predictions,
                outputs,
                "all_perfect",
                skip_existing=True,
            )
            after = hashlib.sha256(result_path.read_bytes()).hexdigest()
            self.assertEqual(before, after)
            status_path = (
                outputs
                / "integration_model"
                / "all_perfect"
                / "logs"
                / "status_shard_0.jsonl"
            )
            status_lines = [
                json.loads(line)
                for line in status_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(status_lines[-1]["status"], "skipped_existing")
            self.assertNotIn(str(root), status_path.read_text(encoding="utf-8"))

    def test_mixed_perfect_and_finite_cli_remains_infinite(self) -> None:
        black = np.zeros((16, 16, 3), dtype=np.uint8)
        white = np.full((16, 16, 3), 255, dtype=np.uint8)
        gray = np.full((16, 16, 3), 127, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            manifest, dataset, predictions, outputs = self._prepare_case(
                root, [black, white], [black, gray]
            )
            self._run_evaluator(
                manifest, dataset, predictions, outputs, "mixed"
            )
            result_path = (
                outputs
                / "integration_model"
                / "mixed"
                / self.SAMPLE_VIEW_ID
                / "metrics.json"
            )
            record = self._strict_json_load(result_path)
            self.assertIsNone(record["psnr"])
            self.assertIs(record["psnr_is_infinite"], True)
            self.assertEqual(record["psnr_infinite_frame_count"], 1)
            self.assertEqual(record["psnr_finite_frame_count"], 1)
            self.assertEqual(record["psnr_valid_frame_count"], 2)
            frames = record["frame_metrics"]
            self.assertIsNone(frames[0]["psnr"])
            self.assertIs(frames[0]["psnr_is_infinite"], True)
            self.assertIsInstance(frames[1]["psnr"], float)
            self.assertIs(frames[1]["psnr_is_infinite"], False)


if __name__ == "__main__":
    unittest.main()
