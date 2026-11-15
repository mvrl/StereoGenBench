"""Load one synchronized StereoGenBench RGB/depth/pose frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from stereogenbench_io import SceneReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir", type=Path, help="Path to one released scene directory.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index. Defaults to 0.")
    parser.add_argument("--frame", type=int, default=0, help="Trajectory frame index. Defaults to 0.")
    parser.add_argument(
        "--depth-only",
        action="store_true",
        help="Skip RGB decoding when only metric depth and pose are needed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reader = SceneReader(args.scene_dir)
    sample = reader.load_frame(
        camera_index=args.camera,
        frame_index=args.frame,
        include_rgb=not args.depth_only,
    )

    valid_depth = sample.depth.meters[sample.depth.valid_mask]
    print(f"scene={reader.scene_dir}")
    print(f"camera={sample.camera_index} frame={sample.frame_index}")
    print(f"rgb_shape={None if sample.rgb is None else sample.rgb.shape}")
    print(f"depth_shape={sample.depth.meters.shape}")
    print(
        "valid_depth="
        f"{int(sample.depth.valid_mask.sum())}/{sample.depth.valid_mask.size}"
    )
    print(
        "floor_or_lower_clipped_depth="
        f"{int(sample.depth.floor_or_lower_clipped_mask.sum())}"
    )
    print(
        "ceiling_or_upper_clipped_depth="
        f"{int(sample.depth.ceiling_or_upper_clipped_mask.sum())}"
    )
    if valid_depth.size:
        print(
            "depth_range_m="
            f"{float(np.min(valid_depth)):.6f}..{float(np.max(valid_depth)):.6f}"
        )
    print(f"pose={dict(sample.pose)}")


if __name__ == "__main__":
    main()
