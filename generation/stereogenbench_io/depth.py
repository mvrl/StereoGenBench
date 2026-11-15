"""Decode the metric-depth videos released with StereoGenBench.

The released ``*_depth.mkv`` files contain lossless FFV1 ``gray16le`` frames.
The uint16 values are logarithmic depth codes, not linear depth units:

    q == 0: invalid
    q > 0: 0.1 * 50000 ** ((q - 1) / 65534) metres

Code 1 is the lower-bound code and code 65535 is the upper-bound code. Either
can represent an exact boundary value or a source value clipped to that bound,
so neither boundary mask is proof that clipping occurred.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 5000.0
DEPTH_RATIO = DEPTH_MAX_M / DEPTH_MIN_M
UINT16_MAX = 65535
DEPTH_FLOOR_CODE = 1
DEPTH_CEILING_CODE = UINT16_MAX
LOG_VALID_LEVELS = UINT16_MAX - 1


@dataclass(frozen=True)
class DecodedDepthFrame:
    """One decoded depth frame and its validity masks.

    ``frame_index`` is the zero-based decoded-frame ordinal. It deliberately
    does not use container timestamps.
    """

    frame_index: int
    codes: np.ndarray
    meters: np.ndarray
    valid_mask: np.ndarray
    floor_or_lower_clipped_mask: np.ndarray
    ceiling_or_upper_clipped_mask: np.ndarray


def _validated_codes(codes: np.ndarray) -> np.ndarray:
    array = np.asarray(codes)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"Depth codes must have an integer dtype, got {array.dtype}.")
    if array.size:
        minimum = int(array.min())
        maximum = int(array.max())
        if minimum < 0 or maximum > UINT16_MAX:
            raise ValueError(
                f"Depth codes must be in [0, {UINT16_MAX}], got [{minimum}, {maximum}]."
            )
    return array.astype(np.uint16, copy=False)


def decode_depth_codes(
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode uint16 depth codes.

    Returns ``(depth_m, valid_mask, floor_or_lower_clipped_mask,
    ceiling_or_upper_clipped_mask)``. Invalid pixels are NaN in ``depth_m``.

    A boundary mask identifies the stored code only. Code 1 can mean exactly
    0.1 m or a lower-clipped source value; code 65535 can mean exactly 5000 m
    or an upper-clipped source value. The encoded file cannot distinguish
    those cases.
    """

    quantized = _validated_codes(codes)
    valid_mask = quantized > 0
    floor_or_lower_clipped_mask = quantized == DEPTH_FLOOR_CODE
    ceiling_or_upper_clipped_mask = quantized == DEPTH_CEILING_CODE
    depth_m = np.full(quantized.shape, np.nan, dtype=np.float32)
    if np.any(valid_mask):
        exponent = (
            quantized[valid_mask].astype(np.float64) - 1.0
        ) / float(LOG_VALID_LEVELS)
        depth_m[valid_mask] = (
            DEPTH_MIN_M * np.power(DEPTH_RATIO, exponent)
        ).astype(np.float32)
        depth_m[ceiling_or_upper_clipped_mask] = np.float32(DEPTH_MAX_M)
    return (
        depth_m,
        valid_mask,
        floor_or_lower_clipped_mask,
        ceiling_or_upper_clipped_mask,
    )


def encode_depth_meters(depth_m: np.ndarray) -> np.ndarray:
    """Apply the production logarithmic quantizer to metric depth.

    Non-finite and negative source values become code 0. Finite non-negative
    values are clipped to the supported [0.1, 5000] metre interval before
    quantization, matching the dataset-generation codec.
    """

    depth = np.asarray(depth_m, dtype=np.float64)
    codes = np.zeros(depth.shape, dtype=np.uint16)
    eligible = np.isfinite(depth) & (depth >= 0.0)
    if not np.any(eligible):
        return codes

    clipped = np.clip(depth[eligible], DEPTH_MIN_M, DEPTH_MAX_M)
    normalized = np.log(clipped / DEPTH_MIN_M) / np.log(DEPTH_RATIO)
    encoded = np.rint(normalized * LOG_VALID_LEVELS).astype(np.uint32) + 1
    codes[eligible] = np.clip(encoded, 1, UINT16_MAX).astype(np.uint16)
    return codes


def _require_av():
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise ImportError(
            "Reading StereoGenBench MKV files requires PyAV. Install it with "
            "`python -m pip install av`."
        ) from exc
    return av


def iter_depth_frames(path: str | Path) -> Iterator[DecodedDepthFrame]:
    """Yield all depth frames in decoded-frame order.

    Container PTS/time-base values are intentionally ignored. This is required
    because the released RGB and depth containers can advertise different
    frame-rate metadata while still containing the same 81 indexed frames.
    """

    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Depth video does not exist: {video_path}")

    av = _require_av()
    with av.open(str(video_path), mode="r") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in depth file: {video_path}")
        stream = container.streams.video[0]
        codec_name = str(stream.codec_context.name or "").lower()
        if codec_name != "ffv1":
            raise ValueError(
                f"Expected FFV1 depth video, found codec {codec_name!r}: {video_path}"
            )
        for frame_index, frame in enumerate(container.decode(stream)):
            codes = frame.to_ndarray(format="gray16le").astype(np.uint16, copy=False)
            (
                depth_m,
                valid_mask,
                floor_or_lower_clipped_mask,
                ceiling_or_upper_clipped_mask,
            ) = decode_depth_codes(codes)
            yield DecodedDepthFrame(
                frame_index=frame_index,
                codes=codes,
                meters=depth_m,
                valid_mask=valid_mask,
                floor_or_lower_clipped_mask=floor_or_lower_clipped_mask,
                ceiling_or_upper_clipped_mask=ceiling_or_upper_clipped_mask,
            )


def read_depth_frame(path: str | Path, frame_index: int) -> DecodedDepthFrame:
    """Read one zero-based frame by decode ordinal, never by timestamp."""

    if frame_index < 0:
        raise IndexError(f"frame_index must be non-negative, got {frame_index}.")
    decoded_count = 0
    for frame in iter_depth_frames(path):
        decoded_count += 1
        if frame.frame_index == frame_index:
            return frame
    raise IndexError(
        f"Depth frame {frame_index} is out of range; decoded {decoded_count} frame(s) "
        f"from {Path(path)}."
    )
