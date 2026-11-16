"""Preview sheet for released or generated scenes.

Each scene becomes one row: for every camera, the RGB frame and a colour-coded
depth map (blue near, red far, on a log scale shared by the row), in the
layout of the dataset viewer on the dataset page.

    python tools/preview_sheet.py /path/to/scene_000000 /path/to/scene_000001 \
        --output preview.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereogenbench_io import SceneReader  # noqa: E402

_MARGIN = 14
_GAP = 4
_CAMERA_GAP = 10
_BACKGROUND = (255, 255, 255)
_TEXT = (36, 41, 47)
_MUTED = (101, 109, 118)


def _jet(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB with the jet ramp."""
    channels = [np.clip(1.5 - np.abs(4.0 * values - centre), 0.0, 1.0) for centre in (3.0, 2.0, 1.0)]
    return (np.stack(channels, axis=-1) * 255.0).astype(np.uint8)


def _depth_range(samples) -> tuple[float, float]:
    """Log10 range covering the measured depth of all cameras in a scene."""
    measured = [
        np.log10(sample.depth.meters[_measured_mask(sample.depth)][::17]) for sample in samples
    ]
    measured = np.concatenate([values for values in measured if values.size] or [np.array([0.0, 1.0])])
    low, high = np.percentile(measured, [2.0, 98.0])
    return float(low), float(max(high, low + 1e-3))


def _measured_mask(depth) -> np.ndarray:
    return depth.valid_mask & ~depth.floor_or_lower_clipped_mask & ~depth.ceiling_or_upper_clipped_mask


def _depth_image(depth, low: float, high: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = (np.log10(depth.meters) - low) / (high - low)
    scaled = np.where(depth.ceiling_or_upper_clipped_mask, 1.0, np.clip(np.nan_to_num(scaled), 0.0, 1.0))
    image = _jet(scaled)
    image[~depth.valid_mask] = 0
    return image


def _caption(reader: SceneReader) -> str:
    baseline = reader.baseline
    pairs = [pair["baseline_cm"] for pair in baseline.get("pairwise_pairs", [])]
    parts = [str(baseline.get("scene_label", reader.scene_dir.name)), f"{len(list(reader.camera_indices))} cameras"]
    mode = baseline.get("baseline_sampling", {}).get("distribution_mode")
    if mode:
        parts.append(str(mode))
    if len(pairs) == 1:
        parts.append(f"camera pair {pairs[0]:.1f} cm")
    elif pairs:
        parts.append(f"camera pairs {min(pairs):.0f} to {max(pairs):.0f} cm")
    intrinsics = baseline.get("camera_intrinsics", {})
    if "focal_length_mm" in intrinsics:
        parts.append(f"{intrinsics['focal_length_mm']:g} mm")
    character = baseline.get("character", {})
    if character.get("mesh_asset_name"):
        parts.append(f"{character['mesh_asset_name']} / {character.get('animation_asset_name', '')}")
    return "  |  ".join(parts)


def _scene_row(scene_dir: Path, frame: int, height: int, caption: str | None):
    reader = SceneReader(scene_dir)
    cameras = list(reader.camera_indices)
    samples = [reader.load_frame(camera_index=camera, frame_index=frame) for camera in cameras]
    low, high = _depth_range(samples)
    source_height, source_width = samples[0].rgb.shape[:2]
    width = max(1, round(height * source_width / source_height))
    rgb_name, depth_name = ("first_frame", "depth_vis") if frame == 0 else (f"frame_{frame}", "depth_vis")
    cells = []
    for camera, sample in zip(cameras, samples):
        rgb = Image.fromarray(sample.rgb).resize((width, height), Image.LANCZOS)
        depth = Image.fromarray(_depth_image(sample.depth, low, high)).resize((width, height), Image.BILINEAR)
        cells.append((f"cam_{camera:02d}_{rgb_name}", rgb, f"cam_{camera:02d}_{depth_name}", depth))
    return caption or _caption(reader), cells, width


def build_sheet(scene_dirs, frame: int = 0, height: int = 150, captions=None) -> Image.Image:
    captions = list(captions or [])
    rows = [
        _scene_row(Path(scene_dir), frame, height, captions[index] if index < len(captions) else None)
        for index, scene_dir in enumerate(scene_dirs)
    ]
    caption_font = ImageFont.load_default(size=15)
    label_font = ImageFont.load_default(size=11)
    caption_height, label_height = 24, 16
    row_height = caption_height + label_height + height + _MARGIN
    row_widths = [
        len(cells) * (2 * width + _GAP) + (len(cells) - 1) * _CAMERA_GAP for _caption_text, cells, width in rows
    ]
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    caption_widths = [int(probe.textlength(caption_text, font=caption_font)) for caption_text, _cells, _width in rows]
    sheet = Image.new(
        "RGB",
        (2 * _MARGIN + max(row_widths + caption_widths), _MARGIN + len(rows) * row_height),
        _BACKGROUND,
    )
    draw = ImageDraw.Draw(sheet)
    for row_index, (caption_text, cells, width) in enumerate(rows):
        top = _MARGIN + row_index * row_height
        draw.text((_MARGIN, top), caption_text, fill=_TEXT, font=caption_font)
        left = _MARGIN
        for rgb_label, rgb, depth_label, depth in cells:
            for label, image in ((rgb_label, rgb), (depth_label, depth)):
                if draw.textlength(label, font=label_font) <= width:
                    draw.text((left, top + caption_height), label, fill=_MUTED, font=label_font)
                sheet.paste(image, (left, top + caption_height + label_height))
                left += width + _GAP
            left += _CAMERA_GAP - _GAP
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, nargs="+", help="Scene directories, one row each.")
    parser.add_argument("--output", type=Path, required=True, help="Image file to write (.jpg or .png).")
    parser.add_argument("--frame", type=int, default=0, help="Frame index shown for every camera.")
    parser.add_argument("--height", type=int, default=150, help="Thumbnail height in pixels.")
    parser.add_argument("--caption", action="append", default=[], help="Row caption; repeat once per scene.")
    args = parser.parse_args()
    sheet = build_sheet(args.scenes, frame=args.frame, height=args.height, captions=args.caption)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=90)
    print(f"Wrote {args.output} ({sheet.width} x {sheet.height})")


if __name__ == "__main__":
    main()
