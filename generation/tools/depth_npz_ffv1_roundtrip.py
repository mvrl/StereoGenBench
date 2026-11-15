"""Convert source depth NPZ files to the released FFV1/gray16le format.

This is the self-contained release adaptation of the production round-trip
tool. The released dataset uses logarithmic uint16 codes with 0 reserved for
invalid depth, 0.1 m at code 1, and 5000 m at code 65535.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from stereogenbench_io.depth import (
        DEPTH_MAX_M,
        DEPTH_MIN_M,
        LOG_VALID_LEVELS,
        decode_depth_codes,
        encode_depth_meters,
        iter_depth_frames,
    )
except ModuleNotFoundError:
    # Keep direct execution (`python tools/depth_npz_ffv1_roundtrip.py ...`)
    # working without an editable package installation.
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from stereogenbench_io.depth import (
        DEPTH_MAX_M,
        DEPTH_MIN_M,
        LOG_VALID_LEVELS,
        decode_depth_codes,
        encode_depth_meters,
        iter_depth_frames,
    )


CODEC_NAME = "ffv1"
PIXEL_FORMAT = "gray16le"
FRAME_RATE = 30
UINT16_MAX = 65535
VALIDATION_MODES = ("full", "sample", "none")


@dataclass(frozen=True)
class EncodingConfig:
    mode: str = "log"
    scale_factor: float | None = None
    log_min_depth_m: float | None = DEPTH_MIN_M
    log_max_depth_m: float | None = DEPTH_MAX_M

    def validate_release_codec(self) -> None:
        if self.mode != "log":
            raise ValueError(
                "The public StereoGenBench release tool supports the released "
                "logarithmic codec only (mode='log')."
            )
        if self.log_min_depth_m != DEPTH_MIN_M or self.log_max_depth_m != DEPTH_MAX_M:
            raise ValueError(
                "The release codec is fixed to 0.1..5000 metres; received "
                f"{self.log_min_depth_m}..{self.log_max_depth_m}."
            )


@dataclass(frozen=True)
class RoundTripReport:
    frame_count: int
    frame_shape: tuple[int, int]
    array_key: str
    meters_per_unit: float
    encoding: str
    codec: str
    pixel_format: str
    source_size_bytes: int
    compressed_size_bytes: int
    compression_ratio: float
    min_depth_meters_supported: float
    max_depth_meters_supported: float
    approximate_relative_step_percent: float
    total_pixels: int
    non_finite_pixels: int
    negative_pixels: int
    invalid_pixels: int
    below_lower_bound_pixels: int
    above_upper_bound_pixels: int
    clipped_pixels: int
    clipped_percentage: float
    decoded_frame_count: int
    validation_mode: str
    validation_sample_count: int
    validated_frame_count: int
    validated_frame_indices: tuple[int, ...]
    lossless_uint16_roundtrip: bool | None
    representable_pixels: int
    mean_abs_error_representable_m: float
    max_abs_error_representable_m: float
    rmse_representable_m: float
    mean_rel_error_representable_pct: float
    max_rel_error_representable_pct: float
    output_mkv: str
    preview_png: str


def _require_av():
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise ImportError(
            "FFV1 conversion requires PyAV. Install it with `python -m pip install av`."
        ) from exc
    return av


def _load_depth_archive(
    npz_path: Path, array_key: str, meters_per_unit: float
) -> tuple[np.ndarray, np.ndarray | None]:
    if meters_per_unit <= 0.0:
        raise ValueError(f"meters_per_unit must be positive, got {meters_per_unit}.")
    with np.load(npz_path) as archive:
        if array_key not in archive:
            raise KeyError(
                f"Array key {array_key!r} not found; available keys: {archive.files}"
            )
        depth = np.asarray(archive[array_key], dtype=np.float32)
        frame_numbers = (
            np.asarray(archive["frame_numbers"]).copy()
            if "frame_numbers" in archive
            else None
        )
    if depth.ndim != 3:
        raise ValueError(
            f"Expected depth shaped (frames, height, width), got {depth.shape}."
        )
    if depth.shape[0] == 0:
        raise ValueError("Depth archive must contain at least one frame.")
    return depth * np.float32(meters_per_unit), frame_numbers


def _source_stats(depth_m: np.ndarray) -> dict[str, int]:
    finite = np.isfinite(depth_m)
    non_finite = ~finite
    negative = finite & (depth_m < 0.0)
    below = finite & (depth_m >= 0.0) & (depth_m < DEPTH_MIN_M)
    above = finite & (depth_m > DEPTH_MAX_M)
    return {
        "total_pixels": int(depth_m.size),
        "non_finite_pixels": int(non_finite.sum()),
        "negative_pixels": int(negative.sum()),
        "invalid_pixels": int(non_finite.sum() + negative.sum()),
        "below_lower_bound_pixels": int(below.sum()),
        "above_upper_bound_pixels": int(above.sum()),
        "clipped_pixels": int(below.sum() + above.sum()),
    }


def _encode_video(depth_m: np.ndarray, output_mkv: Path) -> None:
    av = _require_av()
    output_mkv.parent.mkdir(parents=True, exist_ok=True)
    if output_mkv.exists():
        output_mkv.unlink()

    _, height, width = depth_m.shape
    with av.open(str(output_mkv), mode="w") as container:
        stream = container.add_stream(CODEC_NAME, rate=FRAME_RATE)
        stream.width = int(width)
        stream.height = int(height)
        stream.pix_fmt = PIXEL_FORMAT
        for source_frame in depth_m:
            codes = encode_depth_meters(source_frame)
            frame = av.VideoFrame.from_ndarray(codes, format=PIXEL_FORMAT)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def _validation_indices(
    frame_count: int, mode: str, sample_count: int, frame_index: int
) -> tuple[int, ...]:
    if mode == "none":
        return ()
    if mode == "full":
        return tuple(range(frame_count))
    target = min(frame_count, max(0, int(sample_count)))
    if target == 0:
        return ()
    candidates = [0, frame_index, frame_count - 1]
    candidates.extend(
        int(round(float(value)))
        for value in np.linspace(0, frame_count - 1, num=target)
    )
    selected: list[int] = []
    for candidate in candidates:
        candidate = min(max(candidate, 0), frame_count - 1)
        if candidate not in selected:
            selected.append(candidate)
        if len(selected) == target:
            break
    if len(selected) < target:
        for candidate in range(frame_count):
            if candidate not in selected:
                selected.append(candidate)
            if len(selected) == target:
                break
    return tuple(sorted(selected))


def _validate_video(
    depth_m: np.ndarray,
    output_mkv: Path,
    selected: tuple[int, ...],
) -> dict[str, Any]:
    selected_set = set(selected)
    decoded_count = 0
    lossless = True
    representable_pixels = 0
    abs_sum = 0.0
    square_sum = 0.0
    rel_sum = 0.0
    max_abs = 0.0
    max_rel = 0.0

    for decoded in iter_depth_frames(output_mkv):
        decoded_count += 1
        index = decoded.frame_index
        if index >= depth_m.shape[0]:
            raise RuntimeError("Depth video contains more frames than the source archive.")
        if index not in selected_set:
            continue

        source = depth_m[index]
        expected_codes = encode_depth_meters(source)
        if not np.array_equal(decoded.codes, expected_codes):
            lossless = False

        representable = (
            np.isfinite(source)
            & (source >= DEPTH_MIN_M)
            & (source <= DEPTH_MAX_M)
        )
        if np.any(representable):
            absolute = np.abs(decoded.meters[representable] - source[representable])
            relative = absolute / np.maximum(source[representable], 1e-12)
            count = int(representable.sum())
            representable_pixels += count
            abs_sum += float(absolute.sum(dtype=np.float64))
            square_sum += float(np.square(absolute, dtype=np.float64).sum())
            rel_sum += float(relative.sum(dtype=np.float64))
            max_abs = max(max_abs, float(absolute.max()))
            max_rel = max(max_rel, float(relative.max()))

    if decoded_count != depth_m.shape[0]:
        raise RuntimeError(
            f"Depth frame-count mismatch: source={depth_m.shape[0]}, decoded={decoded_count}."
        )
    return {
        "decoded_frame_count": decoded_count,
        "validated_frame_count": len(selected),
        "lossless_uint16_roundtrip": lossless if selected else None,
        "representable_pixels": representable_pixels,
        "mean_abs_error_representable_m": (
            abs_sum / representable_pixels if representable_pixels else 0.0
        ),
        "max_abs_error_representable_m": max_abs,
        "rmse_representable_m": (
            (square_sum / representable_pixels) ** 0.5 if representable_pixels else 0.0
        ),
        "mean_rel_error_representable_pct": (
            100.0 * rel_sum / representable_pixels if representable_pixels else 0.0
        ),
        "max_rel_error_representable_pct": 100.0 * max_rel,
    }


def _render_preview(
    source: np.ndarray,
    decoded: np.ndarray,
    preview_path: Path,
    frame_index: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional user path
        raise ImportError(
            "Preview generation requires matplotlib; omit preview_path if it is unavailable."
        ) from exc

    valid = np.isfinite(source) & (source >= DEPTH_MIN_M) & (source <= DEPTH_MAX_M)
    error = np.full(source.shape, np.nan, dtype=np.float32)
    error[valid] = np.abs(decoded[valid] - source[valid])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, image, title in (
        (axes[0], source, f"Source frame {frame_index} (m)"),
        (axes[1], decoded, "Decoded (m)"),
        (axes[2], error, "Absolute error (m)"),
    ):
        rendered = axis.imshow(image, cmap="turbo")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(rendered, ax=axis, fraction=0.046, pad=0.04)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_path, dpi=150)
    plt.close(fig)


def convert_depth_file(
    npz_path: str | Path,
    *,
    array_key: str = "depth",
    meters_per_unit: float = 1.0,
    config: EncodingConfig,
    output_mkv: str | Path,
    preview_path: str | Path | None = None,
    report_path: str | Path | None = None,
    frame_index: int | None = None,
    validation_mode: str = "full",
    validation_sample_count: int = 3,
) -> tuple[RoundTripReport, np.ndarray | None]:
    """Convert, decode, and verify one source depth archive."""

    config.validate_release_codec()
    source_path = Path(npz_path).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Input depth archive does not exist: {source_path}")
    mode = str(validation_mode).strip().lower()
    if mode not in VALIDATION_MODES:
        raise ValueError(
            f"validation_mode must be one of {VALIDATION_MODES}, got {validation_mode!r}."
        )

    depth_m, frame_numbers = _load_depth_archive(
        source_path, array_key, meters_per_unit
    )
    selected_preview = depth_m.shape[0] // 2 if frame_index is None else int(frame_index)
    if not 0 <= selected_preview < depth_m.shape[0]:
        raise IndexError(
            f"Preview frame {selected_preview} is out of range for {depth_m.shape[0]} frames."
        )

    output_path = Path(output_mkv).resolve()
    _encode_video(depth_m, output_path)
    selected = _validation_indices(
        depth_m.shape[0], mode, validation_sample_count, selected_preview
    )
    validation = _validate_video(depth_m, output_path, selected)
    stats = _source_stats(depth_m)

    if preview_path is not None:
        preview = Path(preview_path).resolve()
        decoded_preview = next(
            frame.meters
            for frame in iter_depth_frames(output_path)
            if frame.frame_index == selected_preview
        )
        _render_preview(
            depth_m[selected_preview], decoded_preview, preview, selected_preview
        )
        preview_string = str(preview)
    else:
        preview_string = ""

    source_size = source_path.stat().st_size
    compressed_size = output_path.stat().st_size
    relative_step_percent = (
        np.exp(np.log(DEPTH_MAX_M / DEPTH_MIN_M) / LOG_VALID_LEVELS) - 1.0
    ) * 100.0
    report = RoundTripReport(
        frame_count=int(depth_m.shape[0]),
        frame_shape=(int(depth_m.shape[1]), int(depth_m.shape[2])),
        array_key=array_key,
        meters_per_unit=float(meters_per_unit),
        encoding=config.mode,
        codec=CODEC_NAME,
        pixel_format=PIXEL_FORMAT,
        source_size_bytes=source_size,
        compressed_size_bytes=compressed_size,
        compression_ratio=source_size / compressed_size if compressed_size else 0.0,
        min_depth_meters_supported=DEPTH_MIN_M,
        max_depth_meters_supported=DEPTH_MAX_M,
        approximate_relative_step_percent=float(relative_step_percent),
        total_pixels=stats["total_pixels"],
        non_finite_pixels=stats["non_finite_pixels"],
        negative_pixels=stats["negative_pixels"],
        invalid_pixels=stats["invalid_pixels"],
        below_lower_bound_pixels=stats["below_lower_bound_pixels"],
        above_upper_bound_pixels=stats["above_upper_bound_pixels"],
        clipped_pixels=stats["clipped_pixels"],
        clipped_percentage=(
            100.0 * stats["clipped_pixels"] / stats["total_pixels"]
            if stats["total_pixels"]
            else 0.0
        ),
        decoded_frame_count=validation["decoded_frame_count"],
        validation_mode=mode,
        validation_sample_count=max(0, int(validation_sample_count)),
        validated_frame_count=validation["validated_frame_count"],
        validated_frame_indices=selected,
        lossless_uint16_roundtrip=validation["lossless_uint16_roundtrip"],
        representable_pixels=validation["representable_pixels"],
        mean_abs_error_representable_m=validation[
            "mean_abs_error_representable_m"
        ],
        max_abs_error_representable_m=validation[
            "max_abs_error_representable_m"
        ],
        rmse_representable_m=validation["rmse_representable_m"],
        mean_rel_error_representable_pct=validation[
            "mean_rel_error_representable_pct"
        ],
        max_rel_error_representable_pct=validation[
            "max_rel_error_representable_pct"
        ],
        output_mkv=str(output_path),
        preview_png=preview_string,
    )

    if report_path is not None:
        destination = Path(report_path).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(asdict(report), indent=2), encoding="utf-8"
        )
    return report, frame_numbers


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz_path", type=Path)
    parser.add_argument("--array-key", default="depth")
    parser.add_argument("--meters-per-unit", type=float, default=1.0)
    parser.add_argument("--output-mkv", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--frame-index", type=int)
    parser.add_argument("--validation-mode", choices=VALIDATION_MODES, default="full")
    parser.add_argument("--validation-sample-count", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report, _ = convert_depth_file(
        args.npz_path,
        array_key=args.array_key,
        meters_per_unit=args.meters_per_unit,
        config=EncodingConfig(),
        output_mkv=args.output_mkv,
        preview_path=args.preview,
        report_path=args.report,
        frame_index=args.frame_index,
        validation_mode=args.validation_mode,
        validation_sample_count=args.validation_sample_count,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
