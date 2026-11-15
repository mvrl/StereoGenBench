from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


RELEASE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = RELEASE_ROOT / "script"
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SPEC = importlib.util.spec_from_file_location(
    "validate_geometry_logdepth_v2",
    SCRIPT_DIR / "validate_geometry_logdepth_v2.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_geometry_audit_decoder_uses_logarithmic_metric_depth() -> None:
    codes = np.asarray([0, 1, 32768, 65535], dtype=np.uint16)
    batch = MODULE.decode_depth_code_array(codes, saturated_policy="exclude")

    assert np.isnan(batch.meters[0])
    assert batch.meters[1] == np.float32(0.1)
    assert 20.0 < float(batch.meters[2]) < 23.0
    assert batch.meters[3] == np.float32(5000.0)
    np.testing.assert_array_equal(batch.valid_mask, [False, True, True, True])
    np.testing.assert_array_equal(batch.saturated_mask, [False, False, False, True])


def test_q1_and_q65535_remain_distinguishable_boundary_codes() -> None:
    codes = np.asarray([0, 1, 2, 65534, 65535], dtype=np.uint16)
    batch = MODULE.decode_depth_code_array(codes, saturated_policy="exclude")

    assert np.count_nonzero(batch.codes == 1) == 1
    assert np.count_nonzero(batch.codes == 65535) == 1
    assert batch.valid_mask[1]
    assert batch.valid_mask[-1]
    assert not batch.saturated_mask[1]
    assert batch.saturated_mask[-1]


def test_legacy_projection_adapter_returns_decoded_metres_not_codes() -> None:
    original_decode = MODULE.decode_selected_depth_batch
    synthetic = MODULE.DepthBatch(
        codes=np.asarray([[[1, 32768, 65535]]], dtype=np.uint16),
        meters=np.asarray([[[0.1, 22.36, 5000.0]]], dtype=np.float32),
        valid_mask=np.asarray([[[True, True, True]]]),
        saturated_mask=np.asarray([[[False, False, True]]]),
    )

    def fake_decode(**_kwargs):
        return synthetic

    try:
        MODULE.decode_selected_depth_batch = fake_decode
        MODULE.install_legacy_logdepth_adapter("exclude")
        values, scale, decoded_flag = MODULE.legacy.decode_selected_depth_frames_u16(
            depth_path=Path("unused.mkv"),
            frame_indices=[20],
            width=3,
            height=1,
            ffmpeg_path="unused",
            ffprobe_path="unused",
            default_meters_per_unit=0.1,
            output_size=None,
        )
    finally:
        MODULE.decode_selected_depth_batch = original_decode

    assert scale == 1.0
    assert decoded_flag
    np.testing.assert_allclose(values[0, 0, :2], [0.1, 22.36], rtol=1e-6)
    assert np.isnan(values[0, 0, 2])


def test_fixed_sample_contract_is_unique_and_has_expected_scope() -> None:
    sample = MODULE.load_sample_contract(MODULE.DEFAULT_SAMPLE_FILE)

    assert len(sample["scene_paths"]) == 50
    assert len(set(sample["scene_paths"])) == 50
    assert sample["frame_indices"] == [20, 40]
    assert sample["primary_pair"] == [0, 1]
    assert sample["long_pair"] == [0, 5]
