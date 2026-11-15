from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from stereogenbench_io import SceneReader


def test_real_released_scene_frame_when_configured() -> None:
    configured = os.environ.get("STEREOGENBENCH_REAL_SCENE")
    if not configured:
        pytest.skip("Set STEREOGENBENCH_REAL_SCENE to run the real-data smoke test.")

    scene_dir = Path(configured)
    reader = SceneReader(scene_dir)
    sample = reader.load_frame(camera_index=0, frame_index=20)

    assert reader.frame_count == 81
    assert reader.camera_indices == (0, 1, 2, 3, 4, 5)
    assert sample.frame_index == 20
    assert sample.camera_index == 0
    assert sample.depth.frame_index == 20
    assert sample.rgb is not None
    assert sample.rgb.dtype == np.uint8
    assert sample.rgb.shape[:2] == sample.depth.meters.shape
    assert sample.depth.codes.dtype == np.uint16
    assert np.any(sample.depth.valid_mask)
    assert np.all(
        sample.depth.valid_mask[sample.depth.floor_or_lower_clipped_mask]
    )
    assert np.all(
        sample.depth.valid_mask[sample.depth.ceiling_or_upper_clipped_mask]
    )
    assert sample.pose["camera_index"] == 0
