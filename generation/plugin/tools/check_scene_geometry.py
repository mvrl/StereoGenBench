"""Depth and pose consistency check for one generated scene with any camera count.

Depth is reprojected with the stored poses and intrinsics and compared with
the depth and colour rendered at the target view. A pixel agrees when its
reprojected depth lies within the depth range of the 3 x 3 target
neighbourhood, widened by a fraction of the depth (1 percent by default). The
neighbourhood absorbs the one-pixel rounding of the reprojection, which
matters on surfaces seen at grazing angles. Pixels at the 0.1 m and 5000 m
codec bounds, such as sky, carry clipped depth and are left out.
Two kinds of pairs are checked: every ordered camera pair at each selected
frame, and each camera against itself between consecutive selected frames.
The second kind covers camera motion in all directions; the moving character
and surfaces that the motion hides lower its agreement.

Conventions follow docs/geometry_audit.md: Unreal local axes +X forward,
+Y right, +Z up, camera-to-world quaternions, a centred principal point, and
optical-axis depth.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stereogenbench_io import SceneReader  # noqa: E402


def _rotation(quaternion_xyzw) -> np.ndarray:
    x, y, z, w = (float(quaternion_xyzw[axis]) for axis in "xyzw")
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _translation_cm(pose) -> np.ndarray:
    return np.array([float(pose["translation_cm"][axis]) for axis in "xyz"])


def _neighbourhood_range(depth: np.ndarray):
    """Minimum and maximum of each pixel's 3 x 3 neighbourhood."""
    padded = np.pad(depth, 1, mode="edge")
    height, width = depth.shape
    windows = [padded[row : row + height, column : column + width] for row in range(3) for column in range(3)]
    return np.minimum.reduce(windows), np.maximum.reduce(windows)


def _metric_mask(depth) -> np.ndarray:
    """Pixels whose depth is a measured value inside the codec range."""
    return depth.valid_mask & ~depth.floor_or_lower_clipped_mask & ~depth.ceiling_or_upper_clipped_mask


def reproject(source, target, intrinsics, tolerance: float):
    """Return (in-view ratio, depth agreement ratio, median colour difference)."""
    height, width = source.depth.meters.shape
    fx = intrinsics["focal_length_mm"] / intrinsics["sensor_width_mm"] * width
    fy = intrinsics["focal_length_mm"] / intrinsics["sensor_height_mm"] * height
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    v, u = np.mgrid[0:height, 0:width].astype(np.float64)
    depth_cm = source.depth.meters.astype(np.float64) * 100.0
    local = np.stack([depth_cm, (u - cx) / fx * depth_cm, -(v - cy) / fy * depth_cm], axis=-1)
    world = local @ _rotation(source.pose["quaternion_xyzw"]).T + _translation_cm(source.pose)
    in_target = (world - _translation_cm(target.pose)) @ _rotation(target.pose["quaternion_xyzw"])
    with np.errstate(divide="ignore", invalid="ignore"):
        target_u = np.rint(cx + fx * in_target[..., 1] / in_target[..., 0])
        target_v = np.rint(cy - fy * in_target[..., 2] / in_target[..., 0])
    in_view = (
        _metric_mask(source.depth)
        & (in_target[..., 0] > 0)
        & (target_u >= 0)
        & (target_u < width)
        & (target_v >= 0)
        & (target_v < height)
    )
    rows, columns = target_v.astype(int), target_u.astype(int)
    in_view[in_view] = _metric_mask(target.depth)[rows[in_view], columns[in_view]]
    rows, columns = rows[in_view], columns[in_view]
    target_depth_cm = target.depth.meters.astype(np.float64) * 100.0
    nearest_cm, farthest_cm = _neighbourhood_range(target_depth_cm)
    expected_depth_cm = in_target[..., 0][in_view]
    agrees = (expected_depth_cm > nearest_cm[rows, columns] * (1.0 - tolerance)) & (
        expected_depth_cm < farthest_cm[rows, columns] * (1.0 + tolerance)
    )
    colour_difference = np.abs(target.rgb[rows, columns].astype(float) - source.rgb[in_view].astype(float)).mean(axis=1)
    return float(in_view.mean()), float(agrees.mean()), float(np.median(colour_difference[agrees]))


def check_scene(scene_dir: Path, frames, tolerance: float):
    """Print one line per checked pair; return (lowest cross-camera, median cross-time) agreement."""
    reader = SceneReader(scene_dir)
    intrinsics = reader.baseline["camera_intrinsics"]
    cameras = list(reader.camera_indices)
    frames = list(frames) or [reader.frame_indices[len(reader.frame_indices) // 2]]
    samples = {
        (camera, frame): reader.load_frame(camera_index=camera, frame_index=frame)
        for camera in cameras
        for frame in frames
    }

    lowest_cross_camera = 1.0
    for frame in frames:
        for source_camera, target_camera in itertools.permutations(cameras, 2):
            source, target = samples[source_camera, frame], samples[target_camera, frame]
            in_view, agreement, colour = reproject(source, target, intrinsics, tolerance)
            lowest_cross_camera = min(lowest_cross_camera, agreement)
            baseline_cm = float(np.linalg.norm(_translation_cm(source.pose) - _translation_cm(target.pose)))
            print(
                f"frame {frame:3d} camera {source_camera}->{target_camera} baseline {baseline_cm:7.2f} cm | "
                f"in view {in_view:.3f} | depth agrees {agreement:.3f} | median colour difference {colour:.1f}/255"
            )
    print(f"lowest cross-camera depth agreement: {lowest_cross_camera:.3f} (tolerance {tolerance:.1%} of depth)")

    cross_time = []
    for camera in cameras:
        for earlier, frame in zip(frames, frames[1:]):
            source, target = samples[camera, earlier], samples[camera, frame]
            in_view, agreement, colour = reproject(source, target, intrinsics, tolerance)
            cross_time.append(agreement)
            moved_cm = float(np.linalg.norm(_translation_cm(source.pose) - _translation_cm(target.pose)))
            print(
                f"camera {camera} frame {earlier:3d}->{frame:3d} moved {moved_cm:7.2f} cm | "
                f"in view {in_view:.3f} | depth agrees {agreement:.3f} | median colour difference {colour:.1f}/255"
            )
    if not cross_time:
        return lowest_cross_camera, None
    median_cross_time = float(np.median(cross_time))
    print(
        f"median cross-time depth agreement: {median_cross_time:.3f}, lowest {min(cross_time):.3f} "
        f"(tolerance {tolerance:.1%} of depth)"
    )
    return lowest_cross_camera, median_cross_time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene_dir", type=Path, help="One generated scene directory.")
    parser.add_argument(
        "--frames", type=int, nargs="*", default=[], help="Frame indices; defaults to the middle frame."
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.01, help="Depth agreement tolerance as a fraction of depth."
    )
    args = parser.parse_args()
    check_scene(args.scene_dir, args.frames, args.tolerance)


if __name__ == "__main__":
    main()
