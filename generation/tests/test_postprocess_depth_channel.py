from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


RELEASE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = RELEASE_ROOT / "script"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SPEC = importlib.util.spec_from_file_location(
    "postprocess_scene_depth_channel_test",
    SCRIPT_DIR / "postprocess_scene.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakeChannel:
    def __init__(self, pixels: np.ndarray) -> None:
        self.pixels = pixels


def test_grouped_final_image_z_depth_selects_r_not_g() -> None:
    rgba = np.zeros((2, 3, 4), dtype=np.float32)
    rgba[..., 0] = 125.0
    rgba[..., 1] = 975.0

    selected = MODULE.select_openexr_channel(
        {"FinalImageZDepth": FakeChannel(rgba)}
    )

    np.testing.assert_array_equal(selected, rgba[..., 0])
    assert not np.array_equal(selected, rgba[..., 1])


def test_split_final_image_z_depth_selects_named_r_not_g() -> None:
    r = np.full((2, 3), 125.0, dtype=np.float32)
    g = np.full((2, 3), 975.0, dtype=np.float32)

    selected = MODULE.select_openexr_channel(
        {
            "FinalImageZDepth.G": FakeChannel(g),
            "FinalImageZDepth.R": FakeChannel(r),
        }
    )

    np.testing.assert_array_equal(selected, r)


def test_unnamed_reader_array_fails_closed() -> None:
    with pytest.raises(ValueError, match=r"FinalImageZDepth\.R cannot be proven"):
        MODULE.reject_unnamed_depth_array(
            np.zeros((2, 3, 4), dtype=np.float32),
            source_label="generic-reader",
        )


def test_unrelated_depth_like_layer_is_not_accepted() -> None:
    selected = MODULE.select_openexr_channel(
        {"WorldDepth": FakeChannel(np.ones((2, 3), dtype=np.float32))}
    )

    assert selected is None
