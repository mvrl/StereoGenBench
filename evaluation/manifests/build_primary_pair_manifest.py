#!/usr/bin/env python3
"""Build a deterministic current-release primary-pair evaluation manifest.

The emitted media paths are POSIX-style paths relative to DATASET_ROOT.  The
CSV deliberately contains no generation timestamp, so an unchanged dataset
snapshot produces byte-identical output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


MANIFEST_VERSION = "stereogenbench-primary-pair-v2"
EXPECTED_COUNTS = {
    "seen_ipd": 265,
    "seen_uniform": 281,
    "unseen_ipd": 91,
    "unseen_uniform": 102,
}
SPLIT_LAYOUT = (
    ("MapSeenInTrain", "IPD_Gaussian", "seen_ipd"),
    ("MapSeenInTrain", "Uniform", "seen_uniform"),
    ("MapUnseenInTrain", "IPD_Gaussian", "unseen_ipd"),
    ("MapUnseenInTrain", "Uniform", "unseen_uniform"),
)
FIELDS = (
    "manifest_version",
    "group",
    "map_split",
    "regime",
    "map_name",
    "scene_name",
    "scene_label",
    "sample_id",
    "sample_view_id",
    "source_view",
    "target_view",
    "source_camera",
    "target_camera",
    "relative_scene_dir",
    "source_rgb",
    "target_rgb",
    "source_depth",
    "target_depth",
    "gt_disparity_npz",
    "baseline_json",
    "trajectory_json",
    "frames",
    "width",
    "height",
    "fps",
    "baseline_m",
    "fx_px",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the current StereoGenBench 739-scene primary-pair manifest."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument(
        "--skip-video-probe",
        action="store_true",
        help="Use --frames/--width/--height/--fps instead of inspecting every RGB video.",
    )
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument(
        "--no-enforce-release-counts",
        action="store_true",
        help="Allow a dataset snapshot whose four group counts differ from the current release.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def camera_index(camera_name: str) -> int:
    match = re.search(r"(?:Cam|cam)_(\d+)$", camera_name)
    if match is None:
        raise ValueError(f"cannot parse camera index from {camera_name!r}")
    return int(match.group(1))


def rel(dataset_root: Path, path: Path) -> str:
    return path.relative_to(dataset_root).as_posix()


def primary_baseline_m(
    baseline: dict[str, Any],
    source_index: int,
    target_index: int,
) -> float:
    for pair in baseline.get("pairwise_pairs") or []:
        indices = {int(pair["camera_index_a"]), int(pair["camera_index_b"])}
        if indices == {source_index, target_index}:
            return float(pair["baseline_cm"]) / 100.0
    adjacent = baseline.get("adjacent_baselines_cm") or []
    if target_index == source_index + 1 and source_index < len(adjacent):
        return float(adjacent[source_index]) / 100.0
    raise ValueError(
        f"primary pair ({source_index}, {target_index}) has no baseline entry"
    )


def probe_video(path: Path) -> dict[str, float | int]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for the default video validation; "
            "install opencv-python or pass --skip-video-probe"
        ) from exc
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open RGB video: {path}")
        return {
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        }
    finally:
        cap.release()


def scene_video_info(
    source_rgb: Path,
    target_rgb: Path,
    args: argparse.Namespace,
) -> dict[str, float | int]:
    if args.skip_video_probe:
        return {
            "frames": args.frames,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
        }
    source = probe_video(source_rgb)
    target = probe_video(target_rgb)
    for key in ("frames", "width", "height"):
        if int(source[key]) != int(target[key]):
            raise ValueError(
                f"primary-pair video mismatch for {key}: "
                f"{source_rgb}={source[key]}, {target_rgb}={target[key]}"
            )
    if not math.isclose(
        float(source["fps"]), float(target["fps"]), rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError(
            f"primary-pair video mismatch for fps: "
            f"{source_rgb}={source['fps']}, {target_rgb}={target['fps']}"
        )
    return source


def build_rows(dataset_root: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    eval_root = dataset_root / "eval"
    for map_split, regime, group in SPLIT_LAYOUT:
        group_root = eval_root / map_split / regime
        if not group_root.is_dir():
            raise FileNotFoundError(f"missing release group: {group_root}")
        map_dirs = sorted(
            (path for path in group_root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        )
        for map_dir in map_dirs:
            scene_dirs = sorted(
                (path for path in map_dir.iterdir() if path.is_dir()),
                key=lambda path: path.name,
            )
            for scene_dir in scene_dirs:
                complete_path = scene_dir / "_scene_complete.json"
                baseline_path = scene_dir / "baseline.json"
                trajectory_path = scene_dir / "trajectory.json"
                for required in (complete_path, baseline_path, trajectory_path):
                    if not required.is_file():
                        raise FileNotFoundError(f"incomplete release scene: {required}")

                complete = read_json(complete_path)
                baseline = read_json(baseline_path)
                pair = baseline.get("primary_stereo_pair") or {}
                source_index = camera_index(str(pair.get("left_camera", "")))
                target_index = camera_index(str(pair.get("right_camera", "")))
                source_camera = f"cam_{source_index:02d}"
                target_camera = f"cam_{target_index:02d}"
                source_rgb = scene_dir / f"{source_camera}_rgb.mp4"
                target_rgb = scene_dir / f"{target_camera}_rgb.mp4"
                source_depth = scene_dir / f"{source_camera}_depth.mkv"
                target_depth = scene_dir / f"{target_camera}_depth.mkv"
                for required in (
                    source_rgb,
                    target_rgb,
                    source_depth,
                    target_depth,
                ):
                    if not required.is_file():
                        raise FileNotFoundError(f"missing primary-pair payload: {required}")

                video = scene_video_info(source_rgb, target_rgb, args)
                intrinsics = baseline.get("camera_intrinsics") or {}
                focal_mm = float(intrinsics["focal_length_mm"])
                sensor_width_mm = float(intrinsics["sensor_width_mm"])
                fx_px = focal_mm / sensor_width_mm * int(video["width"])

                sample_id = (
                    f"{regime}__{map_split}__{map_dir.name}__{scene_dir.name}"
                )
                rows.append(
                    {
                        "manifest_version": MANIFEST_VERSION,
                        "group": group,
                        "map_split": map_split,
                        "regime": regime,
                        "map_name": map_dir.name,
                        "scene_name": scene_dir.name,
                        "scene_label": complete.get(
                            "scene_label", baseline.get("scene_label", "")
                        ),
                        "sample_id": sample_id,
                        "sample_view_id": f"{sample_id}__left",
                        "source_view": "left",
                        "target_view": "right",
                        "source_camera": source_camera,
                        "target_camera": target_camera,
                        "relative_scene_dir": rel(dataset_root, scene_dir),
                        "source_rgb": rel(dataset_root, source_rgb),
                        "target_rgb": rel(dataset_root, target_rgb),
                        "source_depth": rel(dataset_root, source_depth),
                        "target_depth": rel(dataset_root, target_depth),
                        # The release stores metric depth, not a precomputed
                        # disparity NPZ.  An explicit preparation step must
                        # populate this field before requesting sd_gt.
                        "gt_disparity_npz": "",
                        "baseline_json": rel(dataset_root, baseline_path),
                        "trajectory_json": rel(dataset_root, trajectory_path),
                        "frames": int(video["frames"]),
                        "width": int(video["width"]),
                        "height": int(video["height"]),
                        "fps": format(float(video["fps"]), ".12g"),
                        "baseline_m": format(
                            primary_baseline_m(
                                baseline, source_index, target_index
                            ),
                            ".12g",
                        ),
                        "fx_px": format(fx_px, ".12g"),
                    }
                )
    return sorted(rows, key=lambda row: row["sample_view_id"])


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    rows = build_rows(dataset_root, args)
    counts = Counter(str(row["group"]) for row in rows)
    if not args.no_enforce_release_counts and dict(counts) != EXPECTED_COUNTS:
        raise ValueError(
            f"current-release count mismatch: got {dict(counts)}, "
            f"expected {EXPECTED_COUNTS}"
        )
    if len({row["sample_view_id"] for row in rows}) != len(rows):
        raise ValueError("sample_view_id values are not unique")

    output = args.output.expanduser().resolve()
    write_manifest(output, rows)
    summary_path = (
        args.summary_output.expanduser().resolve()
        if args.summary_output is not None
        else output.with_suffix(".summary.json")
    )
    summary = {
        "manifest_version": MANIFEST_VERSION,
        "path_base": "DATASET_ROOT",
        "manifest_file": output.name,
        "manifest_sha256": sha256_file(output),
        "row_count": len(rows),
        "counts": {key: counts.get(key, 0) for key in EXPECTED_COUNTS},
        "expected_counts_enforced": not args.no_enforce_release_counts,
        "gt_disparity_npz_populated": False,
        "note": (
            "This manifest describes the current release tree. It is not the "
            "unrecovered manifest used to produce the submitted result tables."
        ),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
