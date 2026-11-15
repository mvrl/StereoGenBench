#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from fractions import Fraction
import os
from pathlib import Path

WORKSPACE = Path(os.environ.get("STEREOGENBENCH_WORKSPACE", Path(__file__).resolve().parents[3]))

import cv2
import numpy as np


ROOT = WORKSPACE
DEFAULT_INPUT_MANIFEST = (
    ROOT
    / 'runs/manifests/IPD_gaussian/frame040_manual_filter_20260428/manifests/frame040_manual_filter_manifest.csv'
)
DEFAULT_OUTPUT_ROOT = ROOT / 'runs/baselines/IPD_gaussian/GenStereo'
DEPTH_RAW_MAX = 65535.0
MIN_DEPTH_M = 0.1
MAX_DEPTH_M = 5000.0

SCENE_FIELDS = [
    "sample_id",
    "map_name",
    "scene_name",
    "scene_dir",
    "left_rgb",
    "right_rgb",
    "left_depth_mkv",
    "right_depth_mkv",
    "baseline_json",
    "source_link_json",
    "frames",
    "width",
    "height",
    "fps",
]

VIEW_FIELDS = [
    "sample_view_id",
    "sample_id",
    "map_name",
    "scene_name",
    "scene_dir",
    "source_view",
    "target_view",
    "source_rgb",
    "target_rgb",
    "depth_mkv",
    "depth_npz",
    "depth_report_json",
    "baseline_json",
    "gt_disparity_npz",
    "preview_disp_png",
    "frames",
    "width",
    "height",
    "fps",
    "baseline_m",
    "fx_px",
    "needs_hflip_for_genstereo",
]


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def parse_fps(value: str) -> str:
    try:
        fps = float(value)
    except ValueError:
        return value
    if fps <= 0:
        return "15/1"
    return str(Fraction(fps).limit_denominator(1000))


def primary_baseline_m(baseline_json: dict) -> float | None:
    primary = baseline_json.get("primary_stereo_pair", {})
    left_name = primary.get("left_camera")
    right_name = primary.get("right_camera")
    for key in ("pairwise_pairs", "adjacent_pairs"):
        for pair in baseline_json.get(key, []):
            if pair.get("camera_a") == left_name and pair.get("camera_b") == right_name:
                return float(pair["baseline_cm"]) * 0.01
    pairs = baseline_json.get("adjacent_pairs") or baseline_json.get("pairwise_pairs") or []
    if pairs and "baseline_cm" in pairs[0]:
        return float(pairs[0]["baseline_cm"]) * 0.01
    return None


def focal_px_from_scene(baseline_json: dict, image_width: int) -> float | None:
    intrinsics = baseline_json.get("camera_intrinsics", {})
    focal_mm = intrinsics.get("focal_length_mm")
    sensor_width_mm = intrinsics.get("sensor_width_mm")
    if focal_mm is None or sensor_width_mm is None:
        return None
    return float(focal_mm) / float(sensor_width_mm) * float(image_width)


def video_info(video_path: Path) -> tuple[int, int, int, str]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    finally:
        cap.release()
    return frames, width, height, parse_fps(str(fps))


def ffprobe_depth(path: Path, fallback_frames: int) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,pix_fmt,nb_frames,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    stream = data["streams"][0]
    nb_frames = stream.get("nb_frames")
    return {
        "frame_count": int(nb_frames) if nb_frames else int(fallback_frames),
        "frame_shape": [int(stream["height"]), int(stream["width"])],
        "array_key": "depth",
        "meters_per_unit": 0.01,
        "encoding": "log",
        "min_depth_meters_supported": MIN_DEPTH_M,
        "max_depth_meters_supported": MAX_DEPTH_M,
        "codec": "ffv1",
        "pixel_format": stream.get("pix_fmt", "gray16le"),
        "output_mkv": str(path),
    }


def load_depth_mkv(path: Path, report: dict) -> np.ndarray:
    height, width = [int(x) for x in report["frame_shape"]]
    min_depth = float(report.get("min_depth_meters_supported", MIN_DEPTH_M))
    max_depth = float(report.get("max_depth_meters_supported", MAX_DEPTH_M))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray16le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = height * width * 2
    if len(raw) % frame_bytes != 0:
        raise ValueError(f"Unexpected raw depth byte count for {path}: {len(raw)}")
    frame_count = len(raw) // frame_bytes
    encoded = np.frombuffer(raw, dtype="<u2").reshape(frame_count, height, width).astype(np.float32)
    depth_m = np.exp(np.log(min_depth) + (encoded / DEPTH_RAW_MAX) * np.log(max_depth / min_depth))
    depth_m[encoded >= DEPTH_RAW_MAX] = np.nan
    return depth_m.astype(np.float32)


def metric_disparity_from_depth(depth_m: np.ndarray, fx_px: float, baseline_m: float) -> np.ndarray:
    disparity = (float(fx_px) * float(baseline_m)) / depth_m.astype(np.float32)
    disparity[~np.isfinite(disparity)] = np.nan
    disparity[depth_m <= 0] = np.nan
    return disparity.astype(np.float32)


def colorize_disparity(disparity: np.ndarray) -> np.ndarray:
    valid = np.isfinite(disparity) & (disparity > 0)
    if not valid.any():
        return np.zeros((*disparity.shape, 3), dtype=np.uint8)
    lo = float(np.percentile(disparity[valid], 1))
    hi = float(np.percentile(disparity[valid], 99))
    if hi <= lo:
        hi = lo + 1.0
    normalized = np.zeros(disparity.shape, dtype=np.uint8)
    normalized[valid] = np.clip((disparity[valid] - lo) / (hi - lo), 0, 1) * 255
    return cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)


def load_frame040_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("status") == "ok"]
    rows = [row for row in rows if row.get("benchmark") == "gaussian"]
    rows.sort(key=lambda row: (row["map_name"], row["scene_name"]))
    return rows


def build_scene_rows(input_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    scene_rows: list[dict[str, str]] = []
    for row in input_rows:
        scene_dir = Path(row["scene_dir"])
        frames, width, height, fps = video_info(scene_dir / "left_rgb.mp4")
        scene_rows.append(
            {
                "sample_id": row["sample_id"],
                "map_name": row["map_name"],
                "scene_name": row["scene_name"],
                "scene_dir": str(scene_dir),
                "left_rgb": str(scene_dir / "left_rgb.mp4"),
                "right_rgb": str(scene_dir / "right_rgb.mp4"),
                "left_depth_mkv": str(scene_dir / "left_depth.mkv"),
                "right_depth_mkv": str(scene_dir / "right_depth.mkv"),
                "baseline_json": str(scene_dir / "baseline.json"),
                "source_link_json": "",
                "frames": str(frames),
                "width": str(width),
                "height": str(height),
                "fps": fps,
            }
        )
    return scene_rows


def build_view_rows(scene_rows: list[dict[str, str]], output_root: Path) -> list[dict[str, str]]:
    view_rows: list[dict[str, str]] = []
    for row in scene_rows:
        scene_dir = Path(row["scene_dir"])
        baseline_json_path = Path(row["baseline_json"])
        baseline = read_json(baseline_json_path)
        baseline_m = primary_baseline_m(baseline)
        fx_px = focal_px_from_scene(baseline, int(row["width"]))
        if baseline_m is None:
            raise ValueError(f"Could not determine baseline for {row['sample_id']}")
        if fx_px is None:
            raise ValueError(f"Could not determine focal length in pixels for {row['sample_id']}")
        map_name = row["map_name"]
        scene_name = row["scene_name"]
        sample_view_id = f"{row['sample_id']}__left"
        report_path = output_root / "depth_reports" / "left" / map_name / f"{scene_name}.json"
        view_rows.append(
            {
                "sample_view_id": sample_view_id,
                "sample_id": row["sample_id"],
                "map_name": map_name,
                "scene_name": scene_name,
                "scene_dir": str(scene_dir),
                "source_view": "left",
                "target_view": "right",
                "source_rgb": row["left_rgb"],
                "target_rgb": row["right_rgb"],
                "depth_mkv": row["left_depth_mkv"],
                "depth_npz": "",
                "depth_report_json": str(report_path),
                "baseline_json": str(baseline_json_path),
                "gt_disparity_npz": str(output_root / "gt_disparity" / "left" / map_name / f"{scene_name}.npz"),
                "preview_disp_png": str(output_root / "gt_disparity_preview" / "left" / f"{sample_view_id}.png"),
                "frames": row["frames"],
                "width": row["width"],
                "height": row["height"],
                "fps": row["fps"],
                "baseline_m": f"{baseline_m:.12f}",
                "fx_px": f"{fx_px:.12f}",
                "needs_hflip_for_genstereo": "0",
            }
        )
    view_rows.sort(key=lambda item: item["sample_view_id"])
    return view_rows


def write_rows(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_depth_reports(view_rows: list[dict[str, str]], overwrite: bool) -> None:
    for row in view_rows:
        report_path = Path(row["depth_report_json"])
        if report_path.exists() and not overwrite:
            continue
        report = ffprobe_depth(Path(row["depth_mkv"]), fallback_frames=int(row["frames"]))
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=True)
            handle.write("\n")


def generate_one(
    row: dict[str, str],
    overwrite: bool,
    save_dtype: str,
    preview_frame_index: int,
) -> dict:
    npz_path = Path(row["gt_disparity_npz"])
    preview_path = Path(row["preview_disp_png"])
    if npz_path.exists() and preview_path.exists() and not overwrite:
        return {
            "sample_view_id": row["sample_view_id"],
            "status": "skipped_existing",
            "gt_disparity_npz": str(npz_path),
            "preview_disp_png": str(preview_path),
        }

    report = read_json(Path(row["depth_report_json"]))
    depth_m = load_depth_mkv(Path(row["depth_mkv"]), report)
    disparity = metric_disparity_from_depth(
        depth_m=depth_m,
        fx_px=float(row["fx_px"]),
        baseline_m=float(row["baseline_m"]),
    )
    disparity = np.nan_to_num(disparity, nan=0.0, posinf=0.0, neginf=0.0)
    disparity[disparity < 0] = 0
    save_array = disparity.astype(np.float16 if save_dtype == "float16" else np.float32)

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        disp_gt=save_array,
        frame_indices=np.arange(disparity.shape[0], dtype=np.int32),
        baseline_m=np.array([float(row["baseline_m"])], dtype=np.float32),
        fx_px=np.array([float(row["fx_px"])], dtype=np.float32),
    )
    preview_index = min(max(preview_frame_index, 0), disparity.shape[0] - 1)
    cv2.imwrite(str(preview_path), colorize_disparity(disparity[preview_index]))
    return {
        "sample_view_id": row["sample_view_id"],
        "status": "generated",
        "frames": int(disparity.shape[0]),
        "width": int(disparity.shape[2]),
        "height": int(disparity.shape[1]),
        "gt_disparity_npz": str(npz_path),
        "preview_disp_png": str(preview_path),
    }


def parse_values(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                out.add(part)
    return out or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare IPD gaussian left-to-right manifest and GT disparity.")
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sample-id", action="append", help="Optional sample_id filter; accepts comma-separated values.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--save-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--preview-frame-index", type=int, default=40)
    args = parser.parse_args()
    args.input_manifest = args.input_manifest.resolve()
    args.output_root = args.output_root.resolve()

    selected_sample_ids = parse_values(args.sample_id)
    input_rows = load_frame040_rows(args.input_manifest)
    if selected_sample_ids:
        input_rows = [row for row in input_rows if row["sample_id"] in selected_sample_ids]
    if args.limit is not None:
        input_rows = input_rows[: args.limit]

    scene_rows = build_scene_rows(input_rows)
    view_rows = build_view_rows(scene_rows, args.output_root)

    scene_manifest = args.output_root.parent / "manifests" / "ipd_gaussian_active_scenes.csv"
    view_manifest = args.output_root / "manifests" / "ipd_gaussian_left_right_views.csv"
    write_rows(scene_manifest, scene_rows, SCENE_FIELDS)
    write_rows(view_manifest, view_rows, VIEW_FIELDS)
    write_depth_reports(view_rows, overwrite=args.overwrite)

    print(f"Wrote scene manifest: {scene_manifest}")
    print(f"Wrote view manifest: {view_manifest}")
    print(f"View rows: {len(view_rows)}")
    if args.manifest_only:
        print("Manifest-only mode: skipped GT disparity generation.")
        return

    status_path = args.output_root / "logs" / "prepare_gt_disparity_status.jsonl"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(view_rows, start=1):
        print(f"[{index}/{len(view_rows)}] {row['sample_view_id']} from {row['depth_mkv']}", flush=True)
        result = generate_one(
            row=row,
            overwrite=args.overwrite,
            save_dtype=args.save_dtype,
            preview_frame_index=args.preview_frame_index,
        )
        result["timestamp_unix"] = time.time()
        with status_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=True, sort_keys=True) + "\n")

    print(f"Status log: {status_path}")


if __name__ == "__main__":
    main()
