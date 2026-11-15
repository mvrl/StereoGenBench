from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_DATASET_ROOT = Path(".")
DEFAULT_REPORT_DIR = Path("geometry_audit_results")
DEFAULT_SAMPLE_SCENES = 50
DEFAULT_FRAME_INDICES = (20, 40)
DEFAULT_SEED = 20260506
DEFAULT_DEPTH_METERS_PER_UNIT = 0.1
DEFAULT_AUDIT_SIZE = 320
DEFAULT_MAX_CONVENTION_SCENES = 12
DEFAULT_DEPTH_DIFF_ABS_CM = 20.0
DEFAULT_DEPTH_DIFF_REL = 0.05
UINT16_MAX = 65535
EPSILON = 1e-6


@dataclass(frozen=True)
class SceneRecord:
    scene_dir: Path
    relative_path: str
    split: str
    family: str
    map_name: str


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def scaled(self, new_width: int, new_height: int) -> "CameraIntrinsics":
        scale_x = float(new_width) / float(self.width)
        scale_y = float(new_height) / float(self.height)
        return CameraIntrinsics(
            width=new_width,
            height=new_height,
            fx=self.fx * scale_x,
            fy=self.fy * scale_y,
            cx=(new_width - 1) * 0.5,
            cy=(new_height - 1) * 0.5,
        )


@dataclass
class Pose:
    translation_cm: np.ndarray
    rotation_c2w: np.ndarray
    forward_world: np.ndarray
    right_world: np.ndarray
    up_world: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a sampled geometry audit over the StereoDataset snapshot."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(DEFAULT_DATASET_ROOT),
        help="Root directory of the released StereoDataset snapshot.",
    )
    parser.add_argument(
        "--report-dir",
        default=str(DEFAULT_REPORT_DIR),
        help="Directory to write JSON reports.",
    )
    parser.add_argument(
        "--sample-scenes",
        type=int,
        default=DEFAULT_SAMPLE_SCENES,
        help="How many complete scenes to sample from train/eval.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=list(DEFAULT_FRAME_INDICES),
        help="Frame indices to audit per scene.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Sampling RNG seed.",
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg executable.",
    )
    parser.add_argument(
        "--ffprobe",
        default="ffprobe",
        help="ffprobe executable.",
    )
    parser.add_argument(
        "--default-depth-meters-per-unit",
        type=float,
        default=DEFAULT_DEPTH_METERS_PER_UNIT,
        help="Fallback depth scale when MKV tags are missing.",
    )
    parser.add_argument(
        "--audit-size",
        type=int,
        default=DEFAULT_AUDIT_SIZE,
        help="Low-resolution square size for reprojection/oracle audit.",
    )
    parser.add_argument(
        "--max-convention-scenes",
        type=int,
        default=DEFAULT_MAX_CONVENTION_SCENES,
        help="How many sampled scenes to use for the depth-convention experiment.",
    )
    parser.add_argument(
        "--primary-pair-source-index",
        type=int,
        default=0,
        help="Primary pair source camera index. Default assumes cam_00 -> cam_01.",
    )
    parser.add_argument(
        "--primary-pair-target-index",
        type=int,
        default=1,
        help="Primary pair target camera index. Default assumes cam_00 -> cam_01.",
    )
    parser.add_argument(
        "--long-pair-source-index",
        type=int,
        default=0,
        help="Long-baseline pair source camera index.",
    )
    parser.add_argument(
        "--long-pair-target-index",
        type=int,
        default=5,
        help="Long-baseline pair target camera index.",
    )
    parser.add_argument(
        "--smoke-test-scenes",
        type=int,
        default=0,
        help="Optional override for a quick smoke test on only N sampled scenes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.perf_counter()
    print(
        f"[geometry_audit] Discovering complete scenes under {dataset_root} "
        f"(requested sample={args.sample_scenes}, frames={list(args.frames)})."
    )
    all_scenes = discover_complete_scenes(dataset_root)
    if not all_scenes:
        raise RuntimeError(f"No complete scenes found under {dataset_root}")

    requested_sample = int(args.smoke_test_scenes or args.sample_scenes)
    sampled_scenes = sample_scene_records(all_scenes, requested_sample, args.seed)
    print(
        f"[geometry_audit] Found {len(all_scenes)} complete scenes; "
        f"selected {len(sampled_scenes)} for the audit."
    )

    scene_infos = []
    for record in sampled_scenes:
        scene_infos.append(build_scene_info(record, args.ffprobe))

    print("[geometry_audit] Running metadata checks (intrinsics / pose-baseline).")
    intrinsics_summary = run_intrinsics_check(scene_infos)
    pose_summary = run_pose_baseline_check(scene_infos)

    print("[geometry_audit] Running depth-validity scan on sampled scenes.")
    depth_validity_summary = run_depth_validity_check(
        scene_infos=scene_infos,
        frame_indices=list(args.frames),
        ffmpeg_path=args.ffmpeg,
        ffprobe_path=args.ffprobe,
        default_depth_meters_per_unit=float(args.default_depth_meters_per_unit),
    )

    print("[geometry_audit] Running depth-convention experiment.")
    convention_summary = run_depth_convention_experiment(
        scene_infos=scene_infos[: max(1, min(args.max_convention_scenes, len(scene_infos)))],
        frame_indices=list(args.frames),
        ffmpeg_path=args.ffmpeg,
        ffprobe_path=args.ffprobe,
        default_depth_meters_per_unit=float(args.default_depth_meters_per_unit),
        audit_size=int(args.audit_size),
        primary_pair=(int(args.primary_pair_source_index), int(args.primary_pair_target_index)),
        long_pair=(int(args.long_pair_source_index), int(args.long_pair_target_index)),
    )
    chosen_convention = convention_summary["selected_depth_convention"]
    print(f"[geometry_audit] Selected depth convention: {chosen_convention}")

    print("[geometry_audit] Running reprojection / oracle warp audit on sampled scenes.")
    expensive_summary = run_expensive_audit(
        scene_infos=scene_infos,
        frame_indices=list(args.frames),
        ffmpeg_path=args.ffmpeg,
        ffprobe_path=args.ffprobe,
        default_depth_meters_per_unit=float(args.default_depth_meters_per_unit),
        audit_size=int(args.audit_size),
        depth_convention=chosen_convention,
        primary_pair=(int(args.primary_pair_source_index), int(args.primary_pair_target_index)),
        long_pair=(int(args.long_pair_source_index), int(args.long_pair_target_index)),
    )

    ended_at = time.perf_counter()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"geometry_validation_report_{timestamp}.json"
    report_payload = {
        "dataset_contract": {
            "dataset_root": str(dataset_root),
            "sampled_scene_count": len(sampled_scenes),
            "available_complete_scene_count": len(all_scenes),
            "sample_seed": int(args.seed),
            "frame_indices": [int(v) for v in args.frames],
            "audit_size": int(args.audit_size),
            "depth_convention": chosen_convention,
            "default_depth_meters_per_unit_if_missing_tag": float(args.default_depth_meters_per_unit),
            "primary_pair": {"source_camera_index": int(args.primary_pair_source_index), "target_camera_index": int(args.primary_pair_target_index)},
            "long_pair": {"source_camera_index": int(args.long_pair_source_index), "target_camera_index": int(args.long_pair_target_index)},
            "depth_validity_rule": {
                "valid_if_raw_u16_gt": 0,
                "valid_if_raw_u16_lt": UINT16_MAX,
                "clipped_value_raw_u16": UINT16_MAX,
            },
            "intrinsics_rule": (
                "fx = focal_length_mm / sensor_width_mm * W, "
                "fy = focal_length_mm / sensor_height_mm * H; "
                "cx = (W-1)/2, cy = (H-1)/2."
            ),
            "pose_projection_rule": (
                "UE local axes assumed as forward=+X, right=+Y, up=+Z. "
                "Image projection uses x=dot(P-C,right), y=-dot(P-C,up), z=dot(P-C,forward)."
            ),
            "sampled_scenes": [scene_info["record"]["relative_path"] for scene_info in scene_infos],
        },
        "cheap_full_scan": {
            "intrinsics": intrinsics_summary,
            "pose_baseline": pose_summary,
            "depth_validity": depth_validity_summary,
        },
        "expensive_audit_subset": {
            "depth_convention_experiment": convention_summary,
            "reprojection_and_oracle_warp": expensive_summary,
        },
        "runtime": {
            "started_at_local": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
            "elapsed_seconds": ended_at - started_at,
        },
    }

    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"[geometry_audit] Wrote report to {report_path}")


def discover_complete_scenes(dataset_root: Path) -> List[SceneRecord]:
    records: List[SceneRecord] = []
    for split_root in (dataset_root / "train", dataset_root / "eval"):
        if not split_root.is_dir():
            continue
        split_name = split_root.name
        for marker_path in sorted(split_root.rglob("_scene_complete.json")):
            scene_dir = marker_path.parent
            try:
                relative_parts = scene_dir.relative_to(dataset_root).parts
            except ValueError:
                continue
            if len(relative_parts) < 4:
                continue
            if not (scene_dir / "baseline.json").is_file():
                continue
            if not (scene_dir / "trajectory.json").is_file():
                continue
            if not (scene_dir / "cam_00_rgb.mp4").is_file():
                continue
            if not (scene_dir / "cam_00_depth.mkv").is_file():
                continue

            family = relative_parts[1]
            map_name = relative_parts[2]
            records.append(
                SceneRecord(
                    scene_dir=scene_dir,
                    relative_path=str(scene_dir.relative_to(dataset_root)).replace("\\", "/"),
                    split=split_name,
                    family=family,
                    map_name=map_name,
                )
            )
    return records


def sample_scene_records(records: Sequence[SceneRecord], sample_size: int, seed: int) -> List[SceneRecord]:
    rng = random.Random(seed)
    if sample_size >= len(records):
        sampled = list(records)
        rng.shuffle(sampled)
        return sampled
    sampled = list(records)
    rng.shuffle(sampled)
    return sampled[:sample_size]


def build_scene_info(record: SceneRecord, ffprobe_path: str) -> Dict[str, object]:
    baseline_path = record.scene_dir / "baseline.json"
    trajectory_path = record.scene_dir / "trajectory.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    rgb_info = probe_video_stream(record.scene_dir / "cam_00_rgb.mp4", ffprobe_path)
    if rgb_info["width"] <= 0 or rgb_info["height"] <= 0:
        raise RuntimeError(f"Could not read RGB resolution for {record.scene_dir}")

    intrinsics = derive_intrinsics(
        baseline=baseline,
        width=int(rgb_info["width"]),
        height=int(rgb_info["height"]),
    )
    frame_count = infer_frame_count(rgb_info=rgb_info, trajectory=trajectory)
    pose_by_frame = parse_trajectory_poses(trajectory)
    camera_order = trajectory.get("camera_order") or []
    output_stem_to_index = {
        str(entry["output_stem"]): int(entry["camera_index"])
        for entry in camera_order
    }
    output_stem_to_name = {
        str(entry["output_stem"]): str(entry["camera_name"])
        for entry in camera_order
    }

    return {
        "record": {
            "relative_path": record.relative_path,
            "split": record.split,
            "family": record.family,
            "map_name": record.map_name,
            "scene_dir": str(record.scene_dir),
        },
        "baseline": baseline,
        "trajectory": trajectory,
        "intrinsics": intrinsics,
        "frame_count": frame_count,
        "pose_by_frame": pose_by_frame,
        "output_stem_to_index": output_stem_to_index,
        "output_stem_to_name": output_stem_to_name,
    }


def probe_video_stream(video_path: Path, ffprobe_path: str) -> Dict[str, object]:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,pix_fmt,codec_name",
        "-of",
        "json",
        str(video_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {completed.stderr.strip()}")
    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe did not report a video stream for {video_path}")
    stream = streams[0]
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "nb_frames": int(stream.get("nb_frames") or 0) if str(stream.get("nb_frames") or "").strip().isdigit() else 0,
        "pix_fmt": str(stream.get("pix_fmt") or ""),
        "codec_name": str(stream.get("codec_name") or ""),
    }


def infer_frame_count(rgb_info: Dict[str, object], trajectory: Dict[str, object]) -> int:
    nb_frames = int(rgb_info.get("nb_frames") or 0)
    if nb_frames > 0:
        return nb_frames
    frames = trajectory.get("frames") or []
    return len(frames)


def derive_intrinsics(baseline: Dict[str, object], width: int, height: int) -> CameraIntrinsics:
    camera_intrinsics = baseline.get("camera_intrinsics") or {}
    focal_length_mm = float(camera_intrinsics["focal_length_mm"])
    sensor_width_mm = float(camera_intrinsics["sensor_width_mm"])
    sensor_height_mm = float(camera_intrinsics["sensor_height_mm"])
    fx = (focal_length_mm / sensor_width_mm) * float(width)
    fy = (focal_length_mm / sensor_height_mm) * float(height)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    return CameraIntrinsics(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)


def quaternion_xyzw_to_matrix(quaternion: Dict[str, object]) -> np.ndarray:
    x = float(quaternion["x"])
    y = float(quaternion["y"])
    z = float(quaternion["z"])
    w = float(quaternion["w"])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= EPSILON:
        raise RuntimeError("Encountered zero-length quaternion.")
    x /= n
    y /= n
    z /= n
    w /= n
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def parse_pose(camera_pose: Dict[str, object]) -> Pose:
    translation = camera_pose.get("translation_cm") or {}
    quaternion = camera_pose.get("quaternion_xyzw") or {}
    rotation_c2w = quaternion_xyzw_to_matrix(quaternion)
    forward_world = rotation_c2w @ np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    right_world = rotation_c2w @ np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    up_world = rotation_c2w @ np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    return Pose(
        translation_cm=np.asarray(
            [float(translation["x"]), float(translation["y"]), float(translation["z"])],
            dtype=np.float64,
        ),
        rotation_c2w=rotation_c2w,
        forward_world=forward_world,
        right_world=right_world,
        up_world=up_world,
    )


def parse_trajectory_poses(trajectory: Dict[str, object]) -> Dict[int, Dict[int, Pose]]:
    pose_by_frame: Dict[int, Dict[int, Pose]] = {}
    for frame_entry in trajectory.get("frames") or []:
        frame_index = int(frame_entry["frame"])
        poses: Dict[int, Pose] = {}
        for camera_pose in frame_entry.get("camera_poses") or []:
            camera_index = int(camera_pose["camera_index"])
            poses[camera_index] = parse_pose(camera_pose)
        pose_by_frame[frame_index] = poses
    return pose_by_frame


def run_intrinsics_check(scene_infos: Sequence[Dict[str, object]]) -> Dict[str, object]:
    derived_fx: List[float] = []
    derived_fy: List[float] = []
    scene_rows = []
    for scene_info in scene_infos:
        baseline = scene_info["baseline"]
        intrinsics: CameraIntrinsics = scene_info["intrinsics"]
        camera_intrinsics = baseline.get("camera_intrinsics") or {}
        recomputed = derive_intrinsics(
            baseline=baseline,
            width=intrinsics.width,
            height=intrinsics.height,
        )
        fx_delta = abs(recomputed.fx - intrinsics.fx)
        fy_delta = abs(recomputed.fy - intrinsics.fy)
        derived_fx.append(intrinsics.fx)
        derived_fy.append(intrinsics.fy)
        scene_rows.append(
            {
                "scene": scene_info["record"]["relative_path"],
                "width": intrinsics.width,
                "height": intrinsics.height,
                "focal_length_mm": float(camera_intrinsics["focal_length_mm"]),
                "sensor_width_mm": float(camera_intrinsics["sensor_width_mm"]),
                "sensor_height_mm": float(camera_intrinsics["sensor_height_mm"]),
                "fx": intrinsics.fx,
                "fy": intrinsics.fy,
                "fx_formula_delta": fx_delta,
                "fy_formula_delta": fy_delta,
            }
        )
    return {
        "scene_count": len(scene_infos),
        "max_fx_formula_delta_px": max((row["fx_formula_delta"] for row in scene_rows), default=0.0),
        "max_fy_formula_delta_px": max((row["fy_formula_delta"] for row in scene_rows), default=0.0),
        "fx_range_px": [min(derived_fx, default=0.0), max(derived_fx, default=0.0)],
        "fy_range_px": [min(derived_fy, default=0.0), max(derived_fy, default=0.0)],
        "note": (
            "Current metadata stores physical intrinsics only, so evaluator-side fx/fy are derived "
            "from focal length, sensor size, and the decoded frame size."
        ),
        "scene_rows": scene_rows,
    }


def run_pose_baseline_check(scene_infos: Sequence[Dict[str, object]]) -> Dict[str, object]:
    all_adjacent_errors = []
    all_pairwise_errors = []
    scene_rows = []

    for scene_info in scene_infos:
        baseline = scene_info["baseline"]
        poses = scene_info["pose_by_frame"].get(0)
        if not poses:
            raise RuntimeError(f"Missing frame-0 poses for {scene_info['record']['relative_path']}")

        adjacent_errors = []
        for pair_entry in baseline.get("adjacent_pairs") or []:
            a = int(pair_entry["camera_index_a"])
            b = int(pair_entry["camera_index_b"])
            expected = float(pair_entry["baseline_cm"])
            actual = float(np.linalg.norm(poses[a].translation_cm - poses[b].translation_cm))
            adjacent_errors.append(abs(actual - expected))
            all_adjacent_errors.append(abs(actual - expected))

        pairwise_errors = []
        for pair_entry in baseline.get("pairwise_pairs") or []:
            a = int(pair_entry["camera_index_a"])
            b = int(pair_entry["camera_index_b"])
            expected = float(pair_entry["baseline_cm"])
            actual = float(np.linalg.norm(poses[a].translation_cm - poses[b].translation_cm))
            pairwise_errors.append(abs(actual - expected))
            all_pairwise_errors.append(abs(actual - expected))

        scene_rows.append(
            {
                "scene": scene_info["record"]["relative_path"],
                "adjacent_pair_count": len(adjacent_errors),
                "pairwise_pair_count": len(pairwise_errors),
                "max_adjacent_abs_error_cm": max(adjacent_errors) if adjacent_errors else 0.0,
                "max_pairwise_abs_error_cm": max(pairwise_errors) if pairwise_errors else 0.0,
                "mean_adjacent_abs_error_cm": float(np.mean(adjacent_errors)) if adjacent_errors else 0.0,
                "mean_pairwise_abs_error_cm": float(np.mean(pairwise_errors)) if pairwise_errors else 0.0,
            }
        )

    return {
        "scene_count": len(scene_infos),
        "max_adjacent_abs_error_cm": max(all_adjacent_errors, default=0.0),
        "max_pairwise_abs_error_cm": max(all_pairwise_errors, default=0.0),
        "median_adjacent_abs_error_cm": percentile(all_adjacent_errors, 50.0),
        "median_pairwise_abs_error_cm": percentile(all_pairwise_errors, 50.0),
        "p95_adjacent_abs_error_cm": percentile(all_adjacent_errors, 95.0),
        "p95_pairwise_abs_error_cm": percentile(all_pairwise_errors, 95.0),
        "scene_rows": scene_rows,
    }


def run_depth_validity_check(
    scene_infos: Sequence[Dict[str, object]],
    frame_indices: Sequence[int],
    ffmpeg_path: str,
    ffprobe_path: str,
    default_depth_meters_per_unit: float,
) -> Dict[str, object]:
    ratios = []
    invalid_ratios = []
    clipped_ratios = []
    missing_scale_tag_count = 0
    scene_rows = []

    for scene_info in scene_infos:
        scene_dir = Path(scene_info["record"]["scene_dir"])
        intrinsics: CameraIntrinsics = scene_info["intrinsics"]
        scene_camera_stats = []
        for camera_index in range(6):
            stem = f"cam_{camera_index:02d}"
            depth_path = scene_dir / f"{stem}_depth.mkv"
            if not depth_path.is_file():
                continue
            raw_frames, meters_per_unit, scale_from_tag = decode_selected_depth_frames_u16(
                depth_path=depth_path,
                frame_indices=frame_indices,
                width=intrinsics.width,
                height=intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                ffprobe_path=ffprobe_path,
                default_meters_per_unit=default_depth_meters_per_unit,
                output_size=None,
            )
            if not scale_from_tag:
                missing_scale_tag_count += 1
            valid_mask = (raw_frames > 0) & (raw_frames < UINT16_MAX)
            invalid_mask = raw_frames == 0
            clipped_mask = raw_frames == UINT16_MAX
            valid_ratio = float(np.mean(valid_mask))
            invalid_ratio = float(np.mean(invalid_mask))
            clipped_ratio = float(np.mean(clipped_mask))
            ratios.append(valid_ratio)
            invalid_ratios.append(invalid_ratio)
            clipped_ratios.append(clipped_ratio)
            scene_camera_stats.append(
                {
                    "camera_index": camera_index,
                    "valid_ratio": valid_ratio,
                    "invalid_ratio": invalid_ratio,
                    "clipped_ratio": clipped_ratio,
                    "meters_per_unit": meters_per_unit,
                    "meters_per_unit_from_tag": bool(scale_from_tag),
                }
            )

        scene_rows.append(
            {
                "scene": scene_info["record"]["relative_path"],
                "camera_stats": scene_camera_stats,
                "mean_valid_ratio": float(np.mean([row["valid_ratio"] for row in scene_camera_stats]))
                if scene_camera_stats
                else 0.0,
            }
        )
        print(f"[geometry_audit] Depth validity: {scene_info['record']['relative_path']}")

    return {
        "scene_count": len(scene_infos),
        "frame_indices": [int(v) for v in frame_indices],
        "mean_valid_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "median_valid_ratio": percentile(ratios, 50.0),
        "p95_valid_ratio": percentile(ratios, 95.0),
        "mean_invalid_ratio": float(np.mean(invalid_ratios)) if invalid_ratios else 0.0,
        "mean_clipped_ratio": float(np.mean(clipped_ratios)) if clipped_ratios else 0.0,
        "missing_scale_tag_camera_count": missing_scale_tag_count,
        "scene_rows": scene_rows,
    }


def run_depth_convention_experiment(
    scene_infos: Sequence[Dict[str, object]],
    frame_indices: Sequence[int],
    ffmpeg_path: str,
    ffprobe_path: str,
    default_depth_meters_per_unit: float,
    audit_size: int,
    primary_pair: Tuple[int, int],
    long_pair: Tuple[int, int],
) -> Dict[str, object]:
    summary = {
        "pair_trials": [],
        "selected_depth_convention": "ray_range_cm",
        "aggregate_median_depth_residual_cm": {},
    }

    optical_residuals = []
    ray_residuals = []
    direction_signs = []

    for scene_info in scene_infos:
        scene_dir = Path(scene_info["record"]["scene_dir"])
        full_intrinsics: CameraIntrinsics = scene_info["intrinsics"]
        small_intrinsics = full_intrinsics.scaled(audit_size, audit_size)
        pair_specs = unique_pair_specs(primary_pair=primary_pair, long_pair=long_pair)

        for source_index, target_index, pair_label in pair_specs:
            source_rgb_path = scene_dir / f"cam_{source_index:02d}_rgb.mp4"
            target_rgb_path = scene_dir / f"cam_{target_index:02d}_rgb.mp4"
            source_depth_path = scene_dir / f"cam_{source_index:02d}_depth.mkv"
            target_depth_path = scene_dir / f"cam_{target_index:02d}_depth.mkv"
            if not (source_rgb_path.is_file() and target_rgb_path.is_file() and source_depth_path.is_file() and target_depth_path.is_file()):
                continue

            source_depth_raw, source_mpu, _ = decode_selected_depth_frames_u16(
                depth_path=source_depth_path,
                frame_indices=frame_indices,
                width=full_intrinsics.width,
                height=full_intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                ffprobe_path=ffprobe_path,
                default_meters_per_unit=default_depth_meters_per_unit,
                output_size=audit_size,
            )
            target_depth_raw, target_mpu, _ = decode_selected_depth_frames_u16(
                depth_path=target_depth_path,
                frame_indices=frame_indices,
                width=full_intrinsics.width,
                height=full_intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                ffprobe_path=ffprobe_path,
                default_meters_per_unit=default_depth_meters_per_unit,
                output_size=audit_size,
            )
            if abs(source_mpu - target_mpu) > 1e-6:
                raise RuntimeError(
                    f"Depth scale mismatch inside {scene_info['record']['relative_path']} "
                    f"for pair {source_index}->{target_index}: {source_mpu} vs {target_mpu}"
                )
            source_depth_cm = source_depth_raw.astype(np.float32) * float(source_mpu * 100.0)
            target_depth_cm = target_depth_raw.astype(np.float32) * float(target_mpu * 100.0)

            for frame_pos, frame_index in enumerate(frame_indices):
                source_pose = get_pose(scene_info, frame_index, source_index)
                target_pose = get_pose(scene_info, frame_index, target_index)
                optical_metrics = compute_pair_depth_consistency(
                    source_depth_cm=source_depth_cm[frame_pos],
                    target_depth_cm=target_depth_cm[frame_pos],
                    intrinsics=small_intrinsics,
                    source_pose=source_pose,
                    target_pose=target_pose,
                    convention="optical_axis_depth_cm",
                )
                ray_metrics = compute_pair_depth_consistency(
                    source_depth_cm=source_depth_cm[frame_pos],
                    target_depth_cm=target_depth_cm[frame_pos],
                    intrinsics=small_intrinsics,
                    source_pose=source_pose,
                    target_pose=target_pose,
                    convention="ray_range_cm",
                )
                optical_residuals.extend(optical_metrics["depth_residuals_cm"])
                ray_residuals.extend(ray_metrics["depth_residuals_cm"])
                direction_signs.append(optical_metrics["horizontal_shift_sign"])
                summary["pair_trials"].append(
                    {
                        "scene": scene_info["record"]["relative_path"],
                        "pair_label": pair_label,
                        "frame": int(frame_index),
                        "source_camera_index": int(source_index),
                        "target_camera_index": int(target_index),
                        "optical_axis_depth_cm": summarize_scalar_array(optical_metrics["depth_residuals_cm"]),
                        "ray_range_cm": summarize_scalar_array(ray_metrics["depth_residuals_cm"]),
                        "horizontal_shift_sign": optical_metrics["horizontal_shift_sign"],
                        "valid_projection_count": int(optical_metrics["valid_projection_count"]),
                    }
                )
        print(f"[geometry_audit] Depth convention experiment: {scene_info['record']['relative_path']}")

    optical_median = percentile(optical_residuals, 50.0)
    ray_median = percentile(ray_residuals, 50.0)
    chosen = "ray_range_cm" if ray_median <= optical_median else "optical_axis_depth_cm"
    summary["selected_depth_convention"] = chosen
    summary["aggregate_median_depth_residual_cm"] = {
        "optical_axis_depth_cm": optical_median,
        "ray_range_cm": ray_median,
    }
    summary["aggregate_p95_depth_residual_cm"] = {
        "optical_axis_depth_cm": percentile(optical_residuals, 95.0),
        "ray_range_cm": percentile(ray_residuals, 95.0),
    }
    summary["horizontal_shift_direction_counts"] = dict(Counter(direction_signs))
    summary["note"] = (
        "Convention selection is based on source-to-target depth consistency under the recorded full poses. "
        "A smaller median residual indicates the more plausible interpretation."
    )
    return summary


def run_expensive_audit(
    scene_infos: Sequence[Dict[str, object]],
    frame_indices: Sequence[int],
    ffmpeg_path: str,
    ffprobe_path: str,
    default_depth_meters_per_unit: float,
    audit_size: int,
    depth_convention: str,
    primary_pair: Tuple[int, int],
    long_pair: Tuple[int, int],
) -> Dict[str, object]:
    reprojection_errors = []
    oracle_psnr_values = []
    oracle_ssim_values = []
    scene_rows = []

    pair_specs = unique_pair_specs(primary_pair=primary_pair, long_pair=long_pair)
    for scene_info in scene_infos:
        scene_dir = Path(scene_info["record"]["scene_dir"])
        full_intrinsics: CameraIntrinsics = scene_info["intrinsics"]
        small_intrinsics = full_intrinsics.scaled(audit_size, audit_size)
        scene_pair_rows = []

        for source_index, target_index, pair_label in pair_specs:
            source_rgb_path = scene_dir / f"cam_{source_index:02d}_rgb.mp4"
            target_rgb_path = scene_dir / f"cam_{target_index:02d}_rgb.mp4"
            source_depth_path = scene_dir / f"cam_{source_index:02d}_depth.mkv"
            target_depth_path = scene_dir / f"cam_{target_index:02d}_depth.mkv"
            if not (source_rgb_path.is_file() and target_rgb_path.is_file() and source_depth_path.is_file() and target_depth_path.is_file()):
                continue

            source_rgb = decode_selected_rgb_frames(
                video_path=source_rgb_path,
                frame_indices=frame_indices,
                width=full_intrinsics.width,
                height=full_intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                output_size=audit_size,
            )
            target_rgb = decode_selected_rgb_frames(
                video_path=target_rgb_path,
                frame_indices=frame_indices,
                width=full_intrinsics.width,
                height=full_intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                output_size=audit_size,
            )
            source_depth_raw, source_mpu, _ = decode_selected_depth_frames_u16(
                depth_path=source_depth_path,
                frame_indices=frame_indices,
                width=full_intrinsics.width,
                height=full_intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                ffprobe_path=ffprobe_path,
                default_meters_per_unit=default_depth_meters_per_unit,
                output_size=audit_size,
            )
            target_depth_raw, target_mpu, _ = decode_selected_depth_frames_u16(
                depth_path=target_depth_path,
                frame_indices=frame_indices,
                width=full_intrinsics.width,
                height=full_intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                ffprobe_path=ffprobe_path,
                default_meters_per_unit=default_depth_meters_per_unit,
                output_size=audit_size,
            )
            if abs(source_mpu - target_mpu) > 1e-6:
                raise RuntimeError(
                    f"Depth scale mismatch inside {scene_info['record']['relative_path']} "
                    f"for pair {source_index}->{target_index}: {source_mpu} vs {target_mpu}"
                )
            source_depth_cm = source_depth_raw.astype(np.float32) * float(source_mpu * 100.0)
            target_depth_cm = target_depth_raw.astype(np.float32) * float(target_mpu * 100.0)

            pair_reprojection_errors = []
            pair_psnr_values = []
            pair_ssim_values = []
            valid_mask_ratios = []

            for frame_pos, frame_index in enumerate(frame_indices):
                source_pose = get_pose(scene_info, frame_index, source_index)
                target_pose = get_pose(scene_info, frame_index, target_index)
                frame_result = build_oracle_warp_and_reprojection_metrics(
                    source_rgb=source_rgb[frame_pos],
                    target_rgb=target_rgb[frame_pos],
                    source_depth_cm=source_depth_cm[frame_pos],
                    target_depth_cm=target_depth_cm[frame_pos],
                    intrinsics=small_intrinsics,
                    source_pose=source_pose,
                    target_pose=target_pose,
                    convention=depth_convention,
                )
                pair_reprojection_errors.extend(frame_result["reprojection_errors_px"])
                valid_mask_ratios.append(frame_result["valid_mask_ratio"])
                if frame_result["oracle_metrics"] is not None:
                    pair_psnr_values.append(frame_result["oracle_metrics"]["psnr"])
                    pair_ssim_values.append(frame_result["oracle_metrics"]["ssim"])

            reprojection_errors.extend(pair_reprojection_errors)
            oracle_psnr_values.extend(pair_psnr_values)
            oracle_ssim_values.extend(pair_ssim_values)
            scene_pair_rows.append(
                {
                    "pair_label": pair_label,
                    "source_camera_index": int(source_index),
                    "target_camera_index": int(target_index),
                    "median_reprojection_error_px": percentile(pair_reprojection_errors, 50.0),
                    "p95_reprojection_error_px": percentile(pair_reprojection_errors, 95.0),
                    "mean_valid_mask_ratio": float(np.mean(valid_mask_ratios)) if valid_mask_ratios else 0.0,
                    "mean_oracle_psnr": float(np.mean(pair_psnr_values)) if pair_psnr_values else 0.0,
                    "mean_oracle_ssim": float(np.mean(pair_ssim_values)) if pair_ssim_values else 0.0,
                }
            )

        scene_rows.append(
            {
                "scene": scene_info["record"]["relative_path"],
                "pairs": scene_pair_rows,
            }
        )
        print(f"[geometry_audit] Expensive audit: {scene_info['record']['relative_path']}")

    return {
        "scene_count": len(scene_infos),
        "depth_convention": depth_convention,
        "median_reprojection_error_px": percentile(reprojection_errors, 50.0),
        "p95_reprojection_error_px": percentile(reprojection_errors, 95.0),
        "mean_oracle_psnr": float(np.mean(oracle_psnr_values)) if oracle_psnr_values else 0.0,
        "mean_oracle_ssim": float(np.mean(oracle_ssim_values)) if oracle_ssim_values else 0.0,
        "scene_rows": scene_rows,
        "note": (
            "Oracle-warp metrics are computed on non-occluded target pixels after z-buffered forward warping "
            f"at a reduced audit size of {audit_size}x{audit_size}."
        ),
    }


def unique_pair_specs(
    primary_pair: Tuple[int, int],
    long_pair: Tuple[int, int],
) -> List[Tuple[int, int, str]]:
    pairs = [(primary_pair[0], primary_pair[1], "primary")]
    if long_pair != primary_pair:
        pairs.append((long_pair[0], long_pair[1], "long_baseline"))
    return pairs


def get_pose(scene_info: Dict[str, object], frame_index: int, camera_index: int) -> Pose:
    pose_by_frame = scene_info["pose_by_frame"]
    if frame_index not in pose_by_frame:
        raise RuntimeError(f"Missing frame {frame_index} in {scene_info['record']['relative_path']}")
    if camera_index not in pose_by_frame[frame_index]:
        raise RuntimeError(
            f"Missing camera {camera_index} for frame {frame_index} in {scene_info['record']['relative_path']}"
        )
    return pose_by_frame[frame_index][camera_index]


def decode_selected_rgb_frames(
    video_path: Path,
    frame_indices: Sequence[int],
    width: int,
    height: int,
    ffmpeg_path: str,
    output_size: Optional[int],
) -> np.ndarray:
    filter_parts = [build_select_filter(frame_indices)]
    if output_size:
        filter_parts.append(f"scale={output_size}:{output_size}")
    filter_parts.append("format=rgb24")
    command = [
        ffmpeg_path,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        ",".join(filter_parts),
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg failed for {video_path}: {stderr.strip()}")

    out_w = output_size or width
    out_h = output_size or height
    frame_pixels = out_w * out_h * 3
    if len(completed.stdout) % frame_pixels != 0:
        raise RuntimeError(
            f"RGB payload for {video_path} was not divisible by expected frame size "
            f"{out_w}x{out_h}x3"
        )
    frames = np.frombuffer(completed.stdout, dtype=np.uint8).reshape(-1, out_h, out_w, 3)
    if frames.shape[0] != len(frame_indices):
        raise RuntimeError(
            f"Expected {len(frame_indices)} RGB frames from {video_path}, got {frames.shape[0]}"
        )
    return frames


def decode_selected_depth_frames_u16(
    depth_path: Path,
    frame_indices: Sequence[int],
    width: int,
    height: int,
    ffmpeg_path: str,
    ffprobe_path: str,
    default_meters_per_unit: float,
    output_size: Optional[int],
) -> Tuple[np.ndarray, float, bool]:
    meters_per_unit, from_tag = read_depth_meters_per_unit(
        depth_path=depth_path,
        ffprobe_path=ffprobe_path,
        default_meters_per_unit=default_meters_per_unit,
    )
    filter_parts = [build_select_filter(frame_indices)]
    if output_size:
        filter_parts.append(f"scale={output_size}:{output_size}:flags=neighbor")
    filter_parts.append("format=gray16le")
    command = [
        ffmpeg_path,
        "-v",
        "error",
        "-i",
        str(depth_path),
        "-vf",
        ",".join(filter_parts),
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray16le",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg failed for {depth_path}: {stderr.strip()}")

    out_w = output_size or width
    out_h = output_size or height
    frame_pixels = out_w * out_h
    bytes_per_frame = frame_pixels * 2
    if len(completed.stdout) % bytes_per_frame != 0:
        raise RuntimeError(
            f"Depth payload for {depth_path} was not divisible by expected frame size "
            f"{out_w}x{out_h}x2"
        )
    frames = np.frombuffer(completed.stdout, dtype=np.uint16).reshape(-1, out_h, out_w)
    if frames.shape[0] != len(frame_indices):
        raise RuntimeError(
            f"Expected {len(frame_indices)} depth frames from {depth_path}, got {frames.shape[0]}"
        )
    return frames, meters_per_unit, from_tag


def read_depth_meters_per_unit(
    depth_path: Path,
    ffprobe_path: str,
    default_meters_per_unit: float,
) -> Tuple[float, bool]:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream_tags=depth_meters_per_unit",
        "-of",
        "json",
        str(depth_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {depth_path}: {completed.stderr.strip()}")
    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe did not report a video stream for {depth_path}")
    tags = streams[0].get("tags") or {}
    raw_value = str(tags.get("DEPTH_METERS_PER_UNIT", tags.get("depth_meters_per_unit", ""))).strip()
    if not raw_value:
        return float(default_meters_per_unit), False
    return float(raw_value), True


def build_select_filter(frame_indices: Sequence[int]) -> str:
    terms = [f"eq(n\\,{int(index)})" for index in frame_indices]
    return "select='" + "+".join(terms) + "'"


def compute_pair_depth_consistency(
    source_depth_cm: np.ndarray,
    target_depth_cm: np.ndarray,
    intrinsics: CameraIntrinsics,
    source_pose: Pose,
    target_pose: Pose,
    convention: str,
) -> Dict[str, object]:
    height, width = source_depth_cm.shape
    step = max(1, int(round(width / 64)))
    ys = np.arange(0, height, step, dtype=np.int32)
    xs = np.arange(0, width, step, dtype=np.int32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    sampled_depth = source_depth_cm[grid_y, grid_x]
    valid_source = np.isfinite(sampled_depth) & (sampled_depth > 0.0) & (sampled_depth < (UINT16_MAX * 10.0))
    if not np.any(valid_source):
        return {"depth_residuals_cm": [], "horizontal_shift_sign": "no_valid_source", "valid_projection_count": 0}

    u_src = grid_x.astype(np.float64)[valid_source] + 0.5
    v_src = grid_y.astype(np.float64)[valid_source] + 0.5
    d_src = sampled_depth.astype(np.float64)[valid_source]
    world_points = backproject_pixels_to_world(
        u=u_src,
        v=v_src,
        depth_values_cm=d_src,
        intrinsics=intrinsics,
        pose=source_pose,
        convention=convention,
    )
    projected = project_world_points_to_camera(world_points, intrinsics, target_pose, convention)
    valid_proj = projected["valid_mask"]
    if not np.any(valid_proj):
        return {"depth_residuals_cm": [], "horizontal_shift_sign": "no_valid_projection", "valid_projection_count": 0}

    u_t = projected["u"][valid_proj]
    v_t = projected["v"][valid_proj]
    expected_depth_cm = projected["depth_quantity_cm"][valid_proj]
    u_t_int = np.floor(u_t).astype(np.int32)
    v_t_int = np.floor(v_t).astype(np.int32)
    observed_depth_cm = target_depth_cm[v_t_int, u_t_int].astype(np.float64)
    observed_valid = np.isfinite(observed_depth_cm) & (observed_depth_cm > 0.0) & (observed_depth_cm < (UINT16_MAX * 10.0))
    if not np.any(observed_valid):
        return {"depth_residuals_cm": [], "horizontal_shift_sign": "no_target_depth", "valid_projection_count": 0}

    residuals = np.abs(observed_depth_cm[observed_valid] - expected_depth_cm[observed_valid])
    mean_delta_u = float(np.mean(u_t[observed_valid] - u_src[valid_proj][observed_valid]))
    if abs(mean_delta_u) < 1e-6:
        shift_sign = "zero"
    else:
        shift_sign = "positive" if mean_delta_u > 0.0 else "negative"
    return {
        "depth_residuals_cm": residuals.tolist(),
        "horizontal_shift_sign": shift_sign,
        "valid_projection_count": int(observed_valid.sum()),
    }


def build_oracle_warp_and_reprojection_metrics(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    source_depth_cm: np.ndarray,
    target_depth_cm: np.ndarray,
    intrinsics: CameraIntrinsics,
    source_pose: Pose,
    target_pose: Pose,
    convention: str,
) -> Dict[str, object]:
    height, width = source_depth_cm.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64), indexing="xy")
    u_src = (grid_x + 0.5).reshape(-1)
    v_src = (grid_y + 0.5).reshape(-1)
    depth_values_cm = source_depth_cm.reshape(-1).astype(np.float64)
    valid_source = np.isfinite(depth_values_cm) & (depth_values_cm > 0.0) & (depth_values_cm < (UINT16_MAX * 10.0))
    if not np.any(valid_source):
        return {"reprojection_errors_px": [], "valid_mask_ratio": 0.0, "oracle_metrics": None}

    u_src = u_src[valid_source]
    v_src = v_src[valid_source]
    depth_values_cm = depth_values_cm[valid_source]
    rgb_src = source_rgb.reshape(-1, 3)[valid_source]

    world_points = backproject_pixels_to_world(
        u=u_src,
        v=v_src,
        depth_values_cm=depth_values_cm,
        intrinsics=intrinsics,
        pose=source_pose,
        convention=convention,
    )
    projected = project_world_points_to_camera(world_points, intrinsics, target_pose, convention)
    valid_proj = projected["valid_mask"]
    if not np.any(valid_proj):
        return {"reprojection_errors_px": [], "valid_mask_ratio": 0.0, "oracle_metrics": None}

    u_t = projected["u"][valid_proj]
    v_t = projected["v"][valid_proj]
    expected_depth_cm = projected["depth_quantity_cm"][valid_proj]
    u_t_int = np.floor(u_t).astype(np.int32)
    v_t_int = np.floor(v_t).astype(np.int32)
    observed_depth_cm = target_depth_cm[v_t_int, u_t_int].astype(np.float64)
    target_valid = np.isfinite(observed_depth_cm) & (observed_depth_cm > 0.0) & (observed_depth_cm < (UINT16_MAX * 10.0))
    depth_error_cm = np.abs(observed_depth_cm - expected_depth_cm)
    occlusion_threshold_cm = np.maximum(DEFAULT_DEPTH_DIFF_ABS_CM, DEFAULT_DEPTH_DIFF_REL * np.maximum(observed_depth_cm, expected_depth_cm))
    non_occluded = target_valid & (depth_error_cm <= occlusion_threshold_cm)
    if not np.any(non_occluded):
        return {"reprojection_errors_px": [], "valid_mask_ratio": 0.0, "oracle_metrics": None}

    u_src_valid = u_src[valid_proj][non_occluded]
    v_src_valid = v_src[valid_proj][non_occluded]
    u_t_valid = u_t[non_occluded]
    v_t_valid = v_t[non_occluded]
    u_t_int_valid = u_t_int[non_occluded]
    v_t_int_valid = v_t_int[non_occluded]
    observed_depth_valid = observed_depth_cm[non_occluded]
    rgb_src_valid = rgb_src[valid_proj][non_occluded]
    expected_depth_valid = expected_depth_cm[non_occluded]

    target_world_points = backproject_pixels_to_world(
        u=u_t_valid,
        v=v_t_valid,
        depth_values_cm=observed_depth_valid,
        intrinsics=intrinsics,
        pose=target_pose,
        convention=convention,
    )
    back_projected = project_world_points_to_camera(target_world_points, intrinsics, source_pose, convention)
    reproj_mask = back_projected["valid_mask"]
    reprojection_errors = np.sqrt(
        ((back_projected["u"][reproj_mask] - u_src_valid[reproj_mask]) ** 2)
        + ((back_projected["v"][reproj_mask] - v_src_valid[reproj_mask]) ** 2)
    )

    warp_rgb = np.zeros_like(target_rgb, dtype=np.float32)
    warp_valid = np.zeros((height, width), dtype=bool)
    z_buffer = np.full((height, width), np.inf, dtype=np.float32)
    target_depth_quantity = expected_depth_valid.astype(np.float32)
    rgb_src_float = rgb_src_valid.astype(np.float32) / 255.0
    target_rgb_float = target_rgb.astype(np.float32) / 255.0

    for idx in range(u_t_int_valid.shape[0]):
        px = int(u_t_int_valid[idx])
        py = int(v_t_int_valid[idx])
        candidate_depth = float(target_depth_quantity[idx])
        if candidate_depth < float(z_buffer[py, px]):
            z_buffer[py, px] = candidate_depth
            warp_rgb[py, px] = rgb_src_float[idx]
            warp_valid[py, px] = True

    valid_ratio = float(np.mean(warp_valid))
    oracle_metrics = None
    if np.any(warp_valid):
        oracle_metrics = {
            "psnr": masked_psnr(warp_rgb, target_rgb_float, warp_valid),
            "ssim": masked_global_ssim(warp_rgb, target_rgb_float, warp_valid),
        }

    return {
        "reprojection_errors_px": reprojection_errors.tolist(),
        "valid_mask_ratio": valid_ratio,
        "oracle_metrics": oracle_metrics,
    }


def backproject_pixels_to_world(
    u: np.ndarray,
    v: np.ndarray,
    depth_values_cm: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: Pose,
    convention: str,
) -> np.ndarray:
    x_norm = (u - intrinsics.cx) / intrinsics.fx
    y_norm = (v - intrinsics.cy) / intrinsics.fy

    if convention == "optical_axis_depth_cm":
        x_cam = x_norm * depth_values_cm
        y_cam = y_norm * depth_values_cm
        world_points = (
            pose.translation_cm.reshape(1, 3)
            + np.outer(x_cam, pose.right_world)
            - np.outer(y_cam, pose.up_world)
            + np.outer(depth_values_cm, pose.forward_world)
        )
        return world_points

    if convention == "ray_range_cm":
        dirs = (
            np.outer(x_norm, pose.right_world)
            - np.outer(y_norm, pose.up_world)
            + np.outer(np.ones_like(x_norm), pose.forward_world)
        )
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.clip(norms, EPSILON, None)
        return pose.translation_cm.reshape(1, 3) + dirs * depth_values_cm.reshape(-1, 1)

    raise ValueError(f"Unsupported depth convention: {convention}")


def project_world_points_to_camera(
    world_points: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: Pose,
    convention: str,
) -> Dict[str, np.ndarray]:
    deltas = world_points - pose.translation_cm.reshape(1, 3)
    x_cam = deltas @ pose.right_world
    y_cam = -(deltas @ pose.up_world)
    z_cam = deltas @ pose.forward_world
    valid = z_cam > EPSILON
    u = np.full_like(z_cam, np.nan, dtype=np.float64)
    v = np.full_like(z_cam, np.nan, dtype=np.float64)
    if np.any(valid):
        u[valid] = (intrinsics.fx * (x_cam[valid] / z_cam[valid])) + intrinsics.cx
        v[valid] = (intrinsics.fy * (y_cam[valid] / z_cam[valid])) + intrinsics.cy
    in_bounds = (
        valid
        & (u >= 0.0)
        & (u < intrinsics.width - 1)
        & (v >= 0.0)
        & (v < intrinsics.height - 1)
    )
    if convention == "optical_axis_depth_cm":
        depth_quantity = z_cam
    elif convention == "ray_range_cm":
        depth_quantity = np.linalg.norm(deltas, axis=1)
    else:
        raise ValueError(f"Unsupported depth convention: {convention}")
    return {
        "u": u,
        "v": v,
        "valid_mask": in_bounds,
        "depth_quantity_cm": depth_quantity,
    }


def masked_psnr(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    diff = pred[mask] - target[mask]
    if diff.size == 0:
        return 0.0
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def masked_global_ssim(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    values = []
    c1 = (0.01 ** 2)
    c2 = (0.03 ** 2)
    for channel in range(pred.shape[2]):
        x = pred[..., channel][mask].astype(np.float64)
        y = target[..., channel][mask].astype(np.float64)
        if x.size == 0 or y.size == 0:
            continue
        mu_x = float(np.mean(x))
        mu_y = float(np.mean(y))
        sigma_x = float(np.var(x))
        sigma_y = float(np.var(y))
        sigma_xy = float(np.mean((x - mu_x) * (y - mu_y)))
        numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
        values.append(numerator / max(denominator, EPSILON))
    if not values:
        return 0.0
    return float(np.mean(values))


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_scalar_array(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "median": 0.0, "p95": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "median": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "mean": float(np.mean(arr)),
    }


if __name__ == "__main__":
    main()
