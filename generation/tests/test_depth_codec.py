from __future__ import annotations

import json

import numpy as np

from stereogenbench_io.depth import (
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    decode_depth_codes,
    encode_depth_meters,
    iter_depth_frames,
)
from tools.depth_npz_ffv1_roundtrip import EncodingConfig, convert_depth_file


def test_log_depth_contract_endpoints() -> None:
    codes = np.array([0, 1, 65535], dtype=np.uint16)
    depth_m, valid, lower_boundary, upper_boundary = decode_depth_codes(codes)

    assert np.isnan(depth_m[0])
    assert depth_m[1] == np.float32(DEPTH_MIN_M)
    assert depth_m[2] == np.float32(DEPTH_MAX_M)
    np.testing.assert_array_equal(valid, [False, True, True])
    np.testing.assert_array_equal(lower_boundary, [False, True, False])
    np.testing.assert_array_equal(upper_boundary, [False, False, True])


def test_log_depth_formula_for_interior_code() -> None:
    code = np.array([32768], dtype=np.uint16)
    depth_m, valid, lower_boundary, upper_boundary = decode_depth_codes(code)
    expected = 0.1 * 50000.0 ** ((32768.0 - 1.0) / 65534.0)

    assert valid.item()
    assert not lower_boundary.item()
    assert not upper_boundary.item()
    np.testing.assert_allclose(depth_m.item(), expected, rtol=2e-7)


def test_boundary_codes_do_not_prove_clipping() -> None:
    source_m = np.array([0.05, 0.1, 5000.0, 6000.0], dtype=np.float32)
    codes = encode_depth_meters(source_m)

    # Exact-boundary and clipped source values intentionally share a code.
    np.testing.assert_array_equal(codes, [1, 1, 65535, 65535])
    _, valid, lower_boundary, upper_boundary = decode_depth_codes(codes)
    np.testing.assert_array_equal(valid, [True, True, True, True])
    np.testing.assert_array_equal(lower_boundary, [True, True, False, False])
    np.testing.assert_array_equal(upper_boundary, [False, False, True, True])


def test_ffv1_uint16_roundtrip(tmp_path) -> None:
    values_m = np.array(
        [
            np.nan,
            -1.0,
            0.0,
            0.05,
            0.1,
            0.25,
            1.0,
            10.0,
            100.0,
            1000.0,
            4999.0,
            5000.0,
            6000.0,
            np.inf,
            2.5,
            25.0,
        ],
        dtype=np.float32,
    )
    frame_0_m = np.tile(values_m.reshape(4, 4), (2, 2))
    frame_1_m = np.flip(frame_0_m, axis=1).copy()
    depth_cm = np.stack([frame_0_m, frame_1_m]) * np.float32(100.0)
    frame_numbers = np.array([7, 8], dtype=np.int32)

    source_path = tmp_path / "source_depth_cm.npz"
    output_path = tmp_path / "depth.mkv"
    report_path = tmp_path / "report.json"
    np.savez(source_path, depth=depth_cm, frame_numbers=frame_numbers)

    report, returned_frame_numbers = convert_depth_file(
        source_path,
        array_key="depth",
        meters_per_unit=0.01,
        config=EncodingConfig(
            mode="log",
            log_min_depth_m=0.1,
            log_max_depth_m=5000.0,
        ),
        output_mkv=output_path,
        report_path=report_path,
        validation_mode="full",
    )

    decoded = list(iter_depth_frames(output_path))
    expected_codes = [
        encode_depth_meters(frame_0_m),
        encode_depth_meters(frame_1_m),
    ]

    assert report.codec == "ffv1"
    assert report.pixel_format == "gray16le"
    assert report.frame_count == 2
    assert report.decoded_frame_count == 2
    assert report.validated_frame_count == 2
    assert report.lossless_uint16_roundtrip is True
    assert report.invalid_pixels == 24
    assert len(decoded) == 2
    np.testing.assert_array_equal(decoded[0].codes, expected_codes[0])
    np.testing.assert_array_equal(decoded[1].codes, expected_codes[1])
    np.testing.assert_array_equal(returned_frame_numbers, frame_numbers)

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["encoding"] == "log"
    assert saved_report["min_depth_meters_supported"] == 0.1
    assert saved_report["max_depth_meters_supported"] == 5000.0
