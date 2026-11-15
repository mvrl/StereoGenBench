from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "release_candidate"))

from g0_geometry import strict_zerostereo_warp_image
from prepare_g0_frame_inputs import (
    REQUIRED_COLUMNS,
    disparity_from_depth,
    load_geometry_contract,
    load_manifest,
    select_rows,
)
from stereogenbench_io.depth import decode_depth_codes


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class G0FrameInputTests(unittest.TestCase):
    def test_depth_boundaries_and_disparity_contract(self) -> None:
        codes = np.array([[0, 1, 65535]], dtype=np.uint16)
        depth, valid, floor, ceiling = decode_depth_codes(codes)
        self.assertTrue(np.isnan(depth[0, 0]))
        self.assertAlmostEqual(float(depth[0, 1]), 0.1, places=7)
        self.assertEqual(float(depth[0, 2]), 5000.0)
        np.testing.assert_array_equal(valid, [[False, True, True]])
        np.testing.assert_array_equal(floor, [[False, True, False]])
        np.testing.assert_array_equal(ceiling, [[False, False, True]])

        disparity = disparity_from_depth(depth, valid, baseline_m=0.1, fx_px=100.0)
        self.assertEqual(float(disparity[0, 0]), 0.0)
        self.assertAlmostEqual(float(disparity[0, 1]), 100.0, places=5)
        self.assertAlmostEqual(float(disparity[0, 2]), 0.002, places=7)

    def test_strict_warp_moves_positive_disparity_and_rejects_zero_identity(
        self,
    ) -> None:
        image = np.zeros((1, 8, 3), dtype=np.float32)
        marker = np.array([10, 20, 30], dtype=np.float32)
        invalid_marker = np.array([200, 201, 202], dtype=np.float32)
        image[0, 5] = marker
        image[0, 2] = invalid_marker
        disparity = np.zeros((1, 8), dtype=np.float32)
        disparity[0, 5] = 2
        warped, mask_nocc, mask_inpaint = strict_zerostereo_warp_image(
            image, disparity
        )
        np.testing.assert_allclose(warped[0, 3], marker, rtol=1e-6, atol=1e-6)
        self.assertFalse(np.any(np.all(warped == invalid_marker, axis=-1)))
        self.assertTrue(bool(mask_nocc[0, 5]))
        self.assertTrue(bool(mask_inpaint[0, 2]))

    def test_geometry_contract_is_hash_bound_and_exact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            contract = Path(temp_dir) / "geometry.json"
            payload = {
                "schema_version": "stereogenbench-g0-geometry-v1",
                "status": "PASS",
                "coordinate_contract": {
                    "source_view": "left",
                    "target_view": "right",
                    "rectification": "horizontal",
                    "left_to_right_equation": (
                        "x_target = x_source - disparity_px"
                    ),
                    "disparity_sign": "positive",
                    "canonical_unit": "source_pixels",
                    "invalid_disparity_sentinel": 0.0,
                },
            }
            contract.write_text(json.dumps(payload), encoding="utf-8")
            loaded, actual_hash = load_geometry_contract(contract, sha256(contract))
            self.assertEqual(loaded["status"], "PASS")
            self.assertEqual(actual_hash, sha256(contract))
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                load_geometry_contract(contract, "0" * 64)

    def test_manifest_selection_preserves_frozen_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "manifest.csv"
            fieldnames = sorted(REQUIRED_COLUMNS)
            base = {
                "manifest_version": "stereogenbench-paired-frame-v2",
                "pair_id": "pair",
                "frame_index": "40",
                "baseline_cm": "10",
                "baseline_m": "0.1",
                "fx_px": "100",
                "source_rgb_relpath": "source.mp4",
                "target_rgb_relpath": "target.mp4",
                "source_depth_relpath": "depth.mkv",
                "source_camera_index": "0",
                "target_camera_index": "1",
                "source_view": "left",
                "target_view": "right",
                "width": "8",
                "height": "8",
            }
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow({**base, "sample_id": "b"})
                writer.writerow({**base, "sample_id": "a"})
            rows, _ = load_manifest(manifest, sha256(manifest))
            selected = select_rows(rows, ["a", "b"], None)
            self.assertEqual(
                [row["sample_id"] for _, row in selected],
                ["b", "a"],
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                select_rows(rows, ["a", "a"], None)


if __name__ == "__main__":
    unittest.main()
