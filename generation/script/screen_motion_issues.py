import argparse
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from depth_archive_utils import load_depth_archive


SMALL_FRAME_SIZE = 96
RGB_CROP_FRACTION = 0.5
DEPTH_BAND_CM_MIN = 60.0
DEPTH_BAND_CM_RATIO = 0.18
MIN_SUBJECT_MASK_AREA = 0.0025
EPSILON = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Screen rendered scenes for likely flicker or clipping issues.")
    parser.add_argument("--output-root", required=True, help="Root directory that contains per-map scene folders.")
    parser.add_argument(
        "--report-dir",
        default=None,
        help="Directory for CSV reports and copied suspect videos. Defaults to <output-root>/_motion_issue_screening.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable.")
    parser.add_argument("--ffprobe", default="ffprobe", help="ffprobe executable.")
    parser.add_argument("--top-suspects", type=int, default=120, help="How many suspect videos to copy for review.")
    parser.add_argument("--max-scenes", type=int, default=0, help="Optional cap for debugging.")
    return parser.parse_args()


def discover_scene_dirs(output_root: Path) -> List[Path]:
    scene_dirs = []
    for rgb_path in sorted(output_root.rglob("left_rgb.mp4")):
        scene_dir = rgb_path.parent
        relative_parts = scene_dir.relative_to(output_root).parts
        if any(part.startswith("_") for part in relative_parts):
            continue
        scene_dirs.append(scene_dir)
    return scene_dirs


def decode_grayscale_frames(video_path: Path, ffmpeg_executable: str, size: int) -> np.ndarray:
    command = [
        ffmpeg_executable,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={size}:{size},format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg failed for {video_path}: {stderr.strip()}")

    frame_pixels = size * size
    if not completed.stdout:
        raise RuntimeError(f"ffmpeg returned no frames for {video_path}")
    if len(completed.stdout) % frame_pixels != 0:
        raise RuntimeError(
            f"Decoded frame payload for {video_path} was not divisible by frame size {size}x{size}"
        )

    frames = np.frombuffer(completed.stdout, dtype=np.uint8).reshape(-1, size, size).astype(np.float32) / 255.0
    if frames.shape[0] < 3:
        raise RuntimeError(f"Not enough frames decoded for {video_path}: {frames.shape[0]}")
    return frames


def load_depth_frames(depth_path: Path, size: int, ffmpeg_executable: str, ffprobe_executable: str) -> np.ndarray:
    if depth_path.suffix.lower() == ".mkv":
        return decode_depth_video_frames(depth_path, ffmpeg_executable, ffprobe_executable, size)

    depth, _metadata = load_depth_archive(depth_path, output_unit="cm")
    if depth.ndim != 3 or depth.shape[0] < 3:
        raise RuntimeError(f"Unexpected depth shape in {depth_path}: {depth.shape}")

    step_y = max(1, depth.shape[1] // size)
    step_x = max(1, depth.shape[2] // size)
    depth_small = depth[:, ::step_y, ::step_x]
    return depth_small[:, :size, :size]


def decode_depth_video_frames(
    depth_video_path: Path,
    ffmpeg_executable: str,
    ffprobe_executable: str,
    size: int,
) -> np.ndarray:
    meters_per_unit = read_depth_video_meters_per_unit(depth_video_path, ffprobe_executable)
    command = [
        ffmpeg_executable,
        "-v",
        "error",
        "-i",
        str(depth_video_path),
        "-vf",
        f"scale={size}:{size}:flags=neighbor,format=gray16le",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray16le",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg failed for {depth_video_path}: {stderr.strip()}")

    frame_pixels = size * size
    bytes_per_frame = frame_pixels * 2
    if not completed.stdout:
        raise RuntimeError(f"ffmpeg returned no frames for {depth_video_path}")
    if len(completed.stdout) % bytes_per_frame != 0:
        raise RuntimeError(
            f"Decoded depth payload for {depth_video_path} was not divisible by frame size {size}x{size}"
        )

    frames_u16 = np.frombuffer(completed.stdout, dtype=np.uint16).reshape(-1, size, size)
    if frames_u16.shape[0] < 3:
        raise RuntimeError(f"Not enough frames decoded for {depth_video_path}: {frames_u16.shape[0]}")
    return frames_u16.astype(np.float32) * float(meters_per_unit * 100.0)


def read_depth_video_meters_per_unit(depth_video_path: Path, ffprobe_executable: str) -> float:
    command = [
        ffprobe_executable,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream_tags=depth_meters_per_unit",
        "-of",
        "json",
        str(depth_video_path),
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
        raise RuntimeError(f"ffprobe failed for {depth_video_path}: {completed.stderr.strip()}")

    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe did not report a video stream for {depth_video_path}")

    tags = streams[0].get("tags") or {}
    raw_value = str(tags.get("DEPTH_METERS_PER_UNIT", tags.get("depth_meters_per_unit", ""))).strip()
    if not raw_value:
        raise RuntimeError(f"Depth MKV is missing depth_meters_per_unit metadata: {depth_video_path}")
    return float(raw_value)


def resolve_depth_archive_path(scene_dir: Path) -> Path:
    for file_name in ("left_depth.npz", "left_depth.mkv"):
        candidate = scene_dir / file_name
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"Missing supported depth archive under {scene_dir}")


def load_focus_depths(raw_pose_path: Path) -> np.ndarray:
    payload = json.loads(raw_pose_path.read_text(encoding="utf-8"))
    stereo_pair = payload.get("stereo_pair") or {}
    left_camera_name = stereo_pair.get("left_camera")
    cameras = payload.get("cameras") or {}
    if not left_camera_name or left_camera_name not in cameras:
        raise RuntimeError(f"Could not resolve left camera in {raw_pose_path}")

    frames = cameras[left_camera_name].get("frames") or []
    if len(frames) < 3:
        raise RuntimeError(f"Not enough camera poses in {raw_pose_path}")

    focus_depths = []
    for frame in frames:
        location = frame.get("location_cm") or {}
        focus_point = frame.get("focus_point_cm") or {}
        delta_x = float(focus_point.get("x", 0.0)) - float(location.get("x", 0.0))
        delta_y = float(focus_point.get("y", 0.0)) - float(location.get("y", 0.0))
        delta_z = float(focus_point.get("z", 0.0)) - float(location.get("z", 0.0))
        focus_depths.append(math.sqrt((delta_x * delta_x) + (delta_y * delta_y) + (delta_z * delta_z)))
    return np.asarray(focus_depths, dtype=np.float32)


def center_crop(frames: np.ndarray, fraction: float) -> np.ndarray:
    height = frames.shape[1]
    width = frames.shape[2]
    crop_height = max(8, int(round(height * fraction)))
    crop_width = max(8, int(round(width * fraction)))
    start_y = max(0, (height - crop_height) // 2)
    start_x = max(0, (width - crop_width) // 2)
    return frames[:, start_y : start_y + crop_height, start_x : start_x + crop_width]


def first_second_diff_stats(frames: np.ndarray) -> Tuple[float, float, float]:
    first_diff = np.abs(np.diff(frames, axis=0))
    second_diff = np.abs(frames[2:] - (2.0 * frames[1:-1]) + frames[:-2])
    first_mean = float(np.mean(first_diff))
    second_mean = float(np.mean(second_diff))
    jitter_ratio = second_mean / max(first_mean, EPSILON)
    return first_mean, second_mean, jitter_ratio


def first_second_diff_1d(values: np.ndarray) -> Tuple[float, float, float]:
    if values.size < 3:
        return 0.0, 0.0, 0.0
    first_diff = np.abs(np.diff(values))
    second_diff = np.abs(values[2:] - (2.0 * values[1:-1]) + values[:-2])
    first_mean = float(np.mean(first_diff))
    second_mean = float(np.mean(second_diff))
    jitter_ratio = second_mean / max(first_mean, EPSILON)
    return first_mean, second_mean, jitter_ratio


def build_subject_proxy_metrics(depth_crop: np.ndarray, focus_depths: np.ndarray) -> Dict[str, float]:
    frame_count = min(depth_crop.shape[0], focus_depths.shape[0])
    if frame_count < 3:
        raise RuntimeError("Not enough shared frames for subject proxy metrics")

    depth_crop = depth_crop[:frame_count]
    focus_depths = focus_depths[:frame_count]

    area_series: List[float] = []
    bottom_series: List[float] = []
    centroid_y_series: List[float] = []
    valid_mask_frames = 0
    height = depth_crop.shape[1]
    width = depth_crop.shape[2]

    for frame_index in range(frame_count):
        frame = depth_crop[frame_index]
        focus_depth = float(focus_depths[frame_index])
        depth_band = max(DEPTH_BAND_CM_MIN, focus_depth * DEPTH_BAND_CM_RATIO)
        mask = np.abs(frame - focus_depth) <= depth_band
        area_ratio = float(np.mean(mask))
        area_series.append(area_ratio)

        if area_ratio >= MIN_SUBJECT_MASK_AREA:
            valid_mask_frames += 1
            rows, cols = np.nonzero(mask)
            bottom_series.append(float(np.max(rows)) / max(1, height - 1))
            centroid_y_series.append(float(np.mean(rows)) / max(1, height - 1))
        else:
            bottom_series.append(float("nan"))
            centroid_y_series.append(float("nan"))

    area_values = np.asarray(area_series, dtype=np.float32)
    bottom_values = interpolate_nans(np.asarray(bottom_series, dtype=np.float32))
    centroid_y_values = interpolate_nans(np.asarray(centroid_y_series, dtype=np.float32))

    area_first, area_second, area_jitter = first_second_diff_1d(area_values)
    bottom_first, bottom_second, bottom_jitter = first_second_diff_1d(bottom_values)
    centroid_first, centroid_second, centroid_jitter = first_second_diff_1d(centroid_y_values)

    return {
        "subject_mask_presence_ratio": float(valid_mask_frames) / float(frame_count),
        "subject_area_mean": float(np.mean(area_values)),
        "subject_area_first_diff": area_first,
        "subject_area_second_diff": area_second,
        "subject_area_jitter_ratio": area_jitter,
        "subject_bottom_first_diff": bottom_first,
        "subject_bottom_second_diff": bottom_second,
        "subject_bottom_jitter_ratio": bottom_jitter,
        "subject_centroid_first_diff": centroid_first,
        "subject_centroid_second_diff": centroid_second,
        "subject_centroid_jitter_ratio": centroid_jitter,
        "subject_focus_depth_mean_cm": float(np.mean(focus_depths)),
        "subject_focus_depth_std_cm": float(np.std(focus_depths)),
        "subject_proxy_width": float(width),
    }


def interpolate_nans(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    result = values.copy()
    valid_mask = np.isfinite(result)
    if valid_mask.all():
        return result
    if not valid_mask.any():
        return np.zeros_like(result)

    valid_indices = np.flatnonzero(valid_mask)
    missing_indices = np.flatnonzero(~valid_mask)
    result[missing_indices] = np.interp(missing_indices, valid_indices, result[valid_indices])
    return result


def analyze_scene(scene_dir: Path, ffmpeg_executable: str, ffprobe_executable: str) -> Dict[str, object]:
    video_path = scene_dir / "left_rgb.mp4"
    depth_path = resolve_depth_archive_path(scene_dir)
    raw_pose_path = scene_dir / "raw_pose_data.json"

    if not video_path.is_file():
        raise RuntimeError(f"Missing video: {video_path}")
    if not raw_pose_path.is_file():
        raise RuntimeError(f"Missing raw pose data: {raw_pose_path}")

    rgb_frames = decode_grayscale_frames(video_path, ffmpeg_executable, SMALL_FRAME_SIZE)
    rgb_crop = center_crop(rgb_frames, RGB_CROP_FRACTION)
    depth_frames = load_depth_frames(depth_path, SMALL_FRAME_SIZE, ffmpeg_executable, ffprobe_executable)
    depth_crop = center_crop(depth_frames, RGB_CROP_FRACTION)
    focus_depths = load_focus_depths(raw_pose_path)

    shared_frame_count = min(rgb_crop.shape[0], depth_crop.shape[0], focus_depths.shape[0])
    rgb_frames = rgb_frames[:shared_frame_count]
    rgb_crop = rgb_crop[:shared_frame_count]
    depth_crop = depth_crop[:shared_frame_count]
    focus_depths = focus_depths[:shared_frame_count]

    rgb_full_first, rgb_full_second, rgb_full_jitter = first_second_diff_stats(rgb_frames)
    rgb_center_first, rgb_center_second, rgb_center_jitter = first_second_diff_stats(rgb_crop)
    depth_center_first, depth_center_second, depth_center_jitter = first_second_diff_stats(depth_crop)

    mean_luma = np.mean(rgb_crop, axis=(1, 2)).astype(np.float32)
    mean_luma_first, mean_luma_second, mean_luma_jitter = first_second_diff_1d(mean_luma)
    subject_proxy_metrics = build_subject_proxy_metrics(depth_crop, focus_depths)

    map_name = scene_dir.parent.name
    scene_name = scene_dir.name
    scene_id = f"{map_name}__{scene_name}"

    metrics: Dict[str, object] = {
        "map_name": map_name,
        "scene_name": scene_name,
        "scene_id": scene_id,
        "scene_dir": str(scene_dir),
        "video_path": str(video_path),
        "frame_count": int(shared_frame_count),
        "duration_seconds": float(shared_frame_count) / 15.0,
        "rgb_full_first_diff": rgb_full_first,
        "rgb_full_second_diff": rgb_full_second,
        "rgb_full_jitter_ratio": rgb_full_jitter,
        "rgb_center_first_diff": rgb_center_first,
        "rgb_center_second_diff": rgb_center_second,
        "rgb_center_jitter_ratio": rgb_center_jitter,
        "depth_center_first_diff": depth_center_first,
        "depth_center_second_diff": depth_center_second,
        "depth_center_jitter_ratio": depth_center_jitter,
        "mean_luma_mean": float(np.mean(mean_luma)),
        "mean_luma_std": float(np.std(mean_luma)),
        "mean_luma_first_diff": mean_luma_first,
        "mean_luma_second_diff": mean_luma_second,
        "mean_luma_jitter_ratio": mean_luma_jitter,
        "rgb_depth_jitter_gap": float(max(0.0, rgb_center_jitter - depth_center_jitter)),
    }
    metrics.update(subject_proxy_metrics)
    return metrics


def percentile_rank(values: Sequence[float], value: float) -> float:
    sorted_values = np.sort(np.asarray(values, dtype=np.float32))
    if sorted_values.size == 0:
        return 0.0
    index = np.searchsorted(sorted_values, float(value), side="right")
    return float(index) / float(sorted_values.size)


def annotate_scores(rows: List[Dict[str, object]]) -> None:
    flicker_keys = (
        "rgb_center_jitter_ratio",
        "mean_luma_jitter_ratio",
        "rgb_depth_jitter_gap",
        "rgb_full_jitter_ratio",
    )
    clip_keys = (
        "subject_area_jitter_ratio",
        "subject_bottom_second_diff",
        "subject_centroid_jitter_ratio",
    )

    value_buckets: Dict[str, List[float]] = {}
    for key in set(flicker_keys + clip_keys):
        value_buckets[key] = [float(row.get(key, 0.0)) for row in rows]

    presence_values = [1.0 - float(row.get("subject_mask_presence_ratio", 0.0)) for row in rows]

    for row in rows:
        flicker_components = [percentile_rank(value_buckets[key], float(row.get(key, 0.0))) for key in flicker_keys]
        clip_components = [percentile_rank(value_buckets[key], float(row.get(key, 0.0))) for key in clip_keys]
        clip_components.append(percentile_rank(presence_values, 1.0 - float(row.get("subject_mask_presence_ratio", 0.0))))

        flicker_score = float(sum(flicker_components) / max(1, len(flicker_components)))
        clip_score = float(sum(clip_components) / max(1, len(clip_components)))
        combined_score = (0.6 * flicker_score) + (0.4 * clip_score)

        flags = []
        if flicker_score >= 0.90:
            flags.append("possible_flicker")
        if clip_score >= 0.90:
            flags.append("possible_clipping")
        if combined_score >= 0.92:
            flags.append("priority_review")

        row["flicker_score"] = flicker_score
        row["clip_score"] = clip_score
        row["combined_score"] = combined_score
        row["flags"] = ";".join(flags)


def write_csv(rows: List[Dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scene_id",
        "map_name",
        "scene_name",
        "scene_dir",
        "video_path",
        "frame_count",
        "duration_seconds",
        "flicker_score",
        "clip_score",
        "combined_score",
        "flags",
        "rgb_center_jitter_ratio",
        "mean_luma_jitter_ratio",
        "rgb_depth_jitter_gap",
        "depth_center_jitter_ratio",
        "subject_mask_presence_ratio",
        "subject_area_mean",
        "subject_area_jitter_ratio",
        "subject_bottom_second_diff",
        "subject_bottom_jitter_ratio",
        "subject_centroid_jitter_ratio",
        "subject_focus_depth_mean_cm",
        "subject_focus_depth_std_cm",
        "mean_luma_mean",
        "mean_luma_std",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def copy_suspect_videos(rows: List[Dict[str, object]], report_dir: Path, top_suspects: int) -> None:
    suspect_dir = report_dir / "suspect_left_videos"
    suspect_dir.mkdir(parents=True, exist_ok=True)

    for existing_file in suspect_dir.glob("*.mp4"):
        existing_file.unlink()

    ranked_rows = sorted(rows, key=lambda item: float(item.get("combined_score", 0.0)), reverse=True)
    for row in ranked_rows[: max(0, int(top_suspects))]:
        source_path = Path(str(row["video_path"]))
        destination_path = suspect_dir / f"{row['scene_id']}.mp4"
        shutil.copy2(source_path, destination_path)


def write_summary(rows: List[Dict[str, object]], summary_path: Path) -> None:
    ranked_rows = sorted(rows, key=lambda item: float(item.get("combined_score", 0.0)), reverse=True)
    lines = [
        f"scene_count={len(rows)}",
        "",
        "top_30_suspects:",
    ]
    for row in ranked_rows[:30]:
        lines.append(
            f"{row['scene_id']} | combined={float(row['combined_score']):.4f} | "
            f"flicker={float(row['flicker_score']):.4f} | "
            f"clip={float(row['clip_score']):.4f} | "
            f"flags={row['flags']}"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    report_dir = (
        Path(args.report_dir).resolve()
        if args.report_dir
        else (output_root / "_motion_issue_screening").resolve()
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = discover_scene_dirs(output_root)
    if args.max_scenes and int(args.max_scenes) > 0:
        scene_dirs = scene_dirs[: int(args.max_scenes)]
    if not scene_dirs:
        raise RuntimeError(f"No scene directories with left_rgb.mp4 were found under {output_root}")

    rows: List[Dict[str, object]] = []
    failures: List[Tuple[str, str]] = []
    total_count = len(scene_dirs)

    for index, scene_dir in enumerate(scene_dirs, start=1):
        try:
            row = analyze_scene(scene_dir, args.ffmpeg, args.ffprobe)
            rows.append(row)
            print(
                f"[{index}/{total_count}] analyzed {row['scene_id']} | "
                f"frames={row['frame_count']} | rgb_jitter={float(row['rgb_center_jitter_ratio']):.4f}"
            )
        except Exception as exc:
            scene_id = f"{scene_dir.parent.name}__{scene_dir.name}"
            failures.append((scene_id, str(exc)))
            print(f"[{index}/{total_count}] failed {scene_id}: {exc}")

    if not rows:
        raise RuntimeError("Scene analysis produced no successful rows.")

    annotate_scores(rows)
    ranked_rows = sorted(rows, key=lambda item: float(item.get("combined_score", 0.0)), reverse=True)

    write_csv(ranked_rows, report_dir / "scene_motion_issue_report.csv")
    write_summary(ranked_rows, report_dir / "scene_motion_issue_summary.txt")
    copy_suspect_videos(ranked_rows, report_dir, args.top_suspects)

    if failures:
        failure_path = report_dir / "scene_motion_issue_failures.csv"
        with failure_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["scene_id", "error"])
            writer.writerows(failures)

    print(f"analysis_complete={len(rows)}")
    print(f"failures={len(failures)}")
    print(f"report_dir={report_dir}")


if __name__ == "__main__":
    main()
