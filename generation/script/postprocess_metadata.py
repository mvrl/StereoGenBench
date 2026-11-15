import argparse
from pathlib import Path

import postprocess_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write scene-level trajectory and baseline metadata.")
    parser.add_argument("--scene-dir", required=True, help="Scene output directory.")
    parser.add_argument("--raw-pose", required=True, help="Raw pose JSON exported from UE.")
    parser.add_argument("--left-camera", required=True, help="Left camera directory name.")
    parser.add_argument("--right-camera", required=True, help="Right camera directory name.")
    parser.add_argument("--trajectory-name", default="trajectory.json", help="Trajectory JSON file name.")
    parser.add_argument("--baseline-name", default="baseline.json", help="Baseline JSON file name.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate metadata generation without writing outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    raw_pose_path = Path(args.raw_pose).resolve()
    postprocess_scene.configure_logging(scene_dir)

    raw_pose = postprocess_scene.load_raw_pose(raw_pose_path)
    camera_entries = postprocess_scene.get_camera_entries(raw_pose)
    postprocess_scene.write_metadata(
        raw_pose=raw_pose,
        camera_entries=camera_entries,
        left_camera_name=str(args.left_camera),
        right_camera_name=str(args.right_camera),
        trajectory_path=scene_dir / str(args.trajectory_name),
        baseline_path=scene_dir / str(args.baseline_name),
        dry_run=bool(args.dry_run),
    )
    postprocess_scene.LOGGER.info("Scene metadata ready: %s", scene_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
