#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_INPUT_MANIFEST = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "metadata/uniform/supplement_uniform_20260421/current_uniform_all_scenes_20260421.csv"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/GenStereo"
)
DEPTH_RAW_MAX = 65535.0
MANIFEST_FIELDS = [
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


def parse_csv_values(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                out.add(part)
    return out or None


def load_scene_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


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


def load_depth_mkv(path: Path, report: dict) -> np.ndarray:
    if not report:
        raise ValueError(f"Depth report is required for MKV depth: {path}")
    height, width = [int(x) for x in report["frame_shape"]]
    min_depth = float(report.get("min_depth_meters_supported", 0.1))
    max_depth = float(report.get("max_depth_meters_supported", 5000.0))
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


def build_view_entries(
    scene_rows: list[dict[str, str]],
    output_root: Path,
    views: list[str],
    selected_sample_ids: set[str] | None,
) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for row in scene_rows:
        sample_id = row["sample_id"]
        if selected_sample_ids and sample_id not in selected_sample_ids:
            continue
        scene_dir = Path(row["scene_dir"])
        baseline_json_path = Path(row["baseline_json"])
        baseline_json = read_json(baseline_json_path)
        baseline_m = primary_baseline_m(baseline_json)
        fx_px = focal_px_from_scene(baseline_json, image_width=int(row["width"]))
        if baseline_m is None:
            raise ValueError(f"Could not determine baseline for {sample_id}")
        if fx_px is None:
            raise ValueError(f"Could not determine focal length in pixels for {sample_id}")
        for source_view in views:
            target_view = "right" if source_view == "left" else "left"
            sample_view_id = f"{sample_id}__{source_view}"
            gt_disparity_npz = output_root / "gt_disparity" / source_view / row["map_name"] / f"{row['scene_name']}.npz"
            preview_disp_png = output_root / "gt_disparity_preview" / source_view / f"{sample_view_id}.png"
            depth_mkv = scene_dir / f"{source_view}_depth.mkv"
            depth_npz = scene_dir / f"{source_view}_depth.npz"
            depth_report_json = scene_dir / f"{source_view}_depth_report.json"
            source_rgb = scene_dir / f"{source_view}_rgb.mp4"
            target_rgb = scene_dir / f"{target_view}_rgb.mp4"
            entry = {
                "sample_view_id": sample_view_id,
                "sample_id": sample_id,
                "map_name": row["map_name"],
                "scene_name": row["scene_name"],
                "scene_dir": str(scene_dir),
                "source_view": source_view,
                "target_view": target_view,
                "source_rgb": str(source_rgb),
                "target_rgb": str(target_rgb),
                "depth_mkv": str(depth_mkv),
                "depth_npz": str(depth_npz) if depth_npz.exists() else "",
                "depth_report_json": str(depth_report_json),
                "baseline_json": str(baseline_json_path),
                "gt_disparity_npz": str(gt_disparity_npz),
                "preview_disp_png": str(preview_disp_png),
                "frames": row["frames"],
                "width": row["width"],
                "height": row["height"],
                "fps": row["fps"],
                "baseline_m": f"{baseline_m:.12f}",
                "fx_px": f"{fx_px:.12f}",
                "needs_hflip_for_genstereo": "1" if source_view == "right" else "0",
            }
            entries.append(entry)
    entries.sort(key=lambda item: item["sample_view_id"])
    return entries


def write_manifest(entries: list[dict[str, str]], output_root: Path) -> tuple[Path, Path]:
    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = manifest_dir / "uniform_left_right_views.csv"
    jsonl_path = manifest_dir / "uniform_left_right_views.jsonl"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(entries)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    return csv_path, jsonl_path


def generate_one(
    entry: dict[str, str],
    overwrite: bool,
    save_dtype: str,
    preview_frame_index: int,
) -> dict:
    npz_path = Path(entry["gt_disparity_npz"])
    preview_path = Path(entry["preview_disp_png"])
    if npz_path.exists() and preview_path.exists() and not overwrite:
        return {
            "sample_view_id": entry["sample_view_id"],
            "status": "skipped_existing",
            "gt_disparity_npz": str(npz_path),
            "preview_disp_png": str(preview_path),
        }

    report = read_json(Path(entry["depth_report_json"]))
    depth_m = load_depth_mkv(Path(entry["depth_mkv"]), report)
    disparity = metric_disparity_from_depth(
        depth_m=depth_m,
        fx_px=float(entry["fx_px"]),
        baseline_m=float(entry["baseline_m"]),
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
        baseline_m=np.array([float(entry["baseline_m"])], dtype=np.float32),
        fx_px=np.array([float(entry["fx_px"])], dtype=np.float32),
    )
    preview_index = min(max(preview_frame_index, 0), disparity.shape[0] - 1)
    cv2.imwrite(str(preview_path), colorize_disparity(disparity[preview_index]))

    return {
        "sample_view_id": entry["sample_view_id"],
        "status": "generated",
        "source_view": entry["source_view"],
        "target_view": entry["target_view"],
        "frames": int(disparity.shape[0]),
        "width": int(disparity.shape[2]),
        "height": int(disparity.shape[1]),
        "disparity_min_px": float(np.min(disparity)),
        "disparity_max_px": float(np.max(disparity)),
        "gt_disparity_npz": str(npz_path),
        "preview_disp_png": str(preview_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate left/right GT disparity for StereoGenBench_uniform.")
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--view", action="append", choices=["left", "right"], help="Repeat to limit views.")
    parser.add_argument("--sample-id", action="append", help="Optional sample_id filter; accepts comma-separated values.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on generated view entries.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--manifest-only", action="store_true", help="Only write left/right view manifest; do not generate npz files.")
    parser.add_argument("--save-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--preview-frame-index", type=int, default=10)
    args = parser.parse_args()

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    views = args.view or ["left", "right"]
    selected_sample_ids = parse_csv_values(args.sample_id)
    scene_rows = load_scene_rows(args.input_manifest)
    entries = build_view_entries(scene_rows, output_root, views, selected_sample_ids)
    if args.limit is not None:
        entries = entries[: args.limit]

    csv_path, jsonl_path = write_manifest(entries, output_root)
    print(f"Wrote manifest CSV: {csv_path}")
    print(f"Wrote manifest JSONL: {jsonl_path}")
    if args.manifest_only:
        print("Manifest-only mode: skipped GT disparity generation.")
        return

    status_path = output_root / "logs" / "prepare_gt_disparity_status.jsonl"
    status_path.parent.mkdir(parents=True, exist_ok=True)

    for index, entry in enumerate(entries, start=1):
        print(f"[{index}/{len(entries)}] {entry['sample_view_id']} from {entry['depth_mkv']}")
        result = generate_one(
            entry=entry,
            overwrite=args.overwrite,
            save_dtype=args.save_dtype,
            preview_frame_index=args.preview_frame_index,
        )
        result["timestamp_unix"] = time.time()
        with status_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")

    print(f"Status log: {status_path}")


if __name__ == "__main__":
    main()
