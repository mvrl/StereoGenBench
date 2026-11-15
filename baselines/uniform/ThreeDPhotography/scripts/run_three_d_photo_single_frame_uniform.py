#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
WORK_ROOT = ROOT / "benchmark_model_evaluation/image_models/uniform/ThreeDPhotography"
DEFAULT_MANIFEST = ROOT / "benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions/ThreeDPhotographySingleFrame"
DEFAULT_WORK_ROOT = WORK_ROOT / "work/ThreeDPhotographySingleFrame"
PHOTO_REPO = ROOT / "projects/Ice_temp/OpenSourceStereoModels/repos/3d-photo-inpainting"
BASE_CONFIG = PHOTO_REPO / "argument.yml"
DEPTH_RAW_MAX = 65535.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 3D Photography as a single-frame StereoGenBench image baseline.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--photo-repo", type=Path, default=PHOTO_REPO)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--sample-view-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--frame-index", default="center", help="'center' or a zero-based frame index.")
    parser.add_argument("--x-shift", type=float, default=0.015)
    parser.add_argument("--y-shift", type=float, default=0.0)
    parser.add_argument("--z-shift", type=float, default=0.0)
    parser.add_argument("--baseline-sign", type=float, default=1.0)
    parser.add_argument("--calibrated-metric-depth", action="store_true")
    parser.add_argument("--depth-scale", type=float, default=0.01, help="Scale raw StereoGenBench depth to meters.")
    parser.add_argument("--depth-max-m", type=float, default=None, help="Optionally clamp metric depth to this many meters.")
    parser.add_argument("--far-depth-m", type=float, default=0.0, help="Depth used for MKV far-sentinel pixels; 0 lets 3D Photo median-fill them.")
    parser.add_argument("--longer-side-len", type=int, default=960)
    parser.add_argument("--status-jsonl", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_rows(path: Path, source_view: str) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return sorted(
            [row for row in csv.DictReader(handle) if row.get("source_view") == source_view],
            key=lambda row: row["sample_view_id"],
        )


def parse_wanted(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for value in values:
        out.update(part.strip() for part in value.split(",") if part.strip())
    return out or None


def select_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    wanted = parse_wanted(args.sample_view_id)
    if wanted:
        rows = [row for row in rows if row["sample_view_id"] in wanted or row["sample_id"] in wanted]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def append_jsonl(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def parse_fps(text: str) -> float:
    if "/" in text:
        num, den = text.split("/", 1)
        return float(num) / float(den)
    return float(text)


def choose_frame(row: dict[str, str], requested: str) -> int:
    total = max(1, int(row["frames"]))
    if requested == "center":
        return total // 2
    return min(max(int(requested), 0), total - 1)


def extract_frame(video_path: Path, frame_index: int, out_jpg: Path, preview_png: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    preview_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(str(preview_png), frame)
    height, width = frame.shape[:2]
    return width, height


def load_depth_mkv_frame(row: dict[str, str], frame_index: int) -> tuple[np.ndarray, int]:
    depth_mkv = Path(row.get("depth_mkv", ""))
    report_path = Path(row.get("depth_report_json", ""))
    if not depth_mkv.exists() or not report_path.exists():
        raise FileNotFoundError(f"Missing depth MKV/report for {row['sample_view_id']}: {depth_mkv}, {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    height, width = [int(value) for value in report["frame_shape"]]
    min_depth = float(report.get("min_depth_meters_supported", 0.1))
    max_depth = float(report.get("max_depth_meters_supported", 5000.0))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(depth_mkv),
        "-vf",
        f"select=eq(n\\,{frame_index})",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray16le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    expected_bytes = height * width * 2
    if len(raw) != expected_bytes:
        raise RuntimeError(f"Unexpected decoded depth bytes for {row['sample_view_id']}: {len(raw)} != {expected_bytes}")
    encoded = np.frombuffer(raw, dtype="<u2").reshape(height, width).astype(np.float32)
    depth_m = np.exp(np.log(min_depth) + (encoded / DEPTH_RAW_MAX) * np.log(max_depth / min_depth)).astype(np.float32)
    encoded_far = encoded >= DEPTH_RAW_MAX
    if encoded_far.any():
        depth_m = depth_m.copy()
        depth_m[encoded_far] = float(row.get("far_depth_m", 0.0))
    return depth_m, int(encoded_far.sum())


def extract_metric_depth(row: dict[str, str], frame_index: int, out_npy: Path) -> dict[str, Any]:
    depth_npz = row.get("depth_npz", "")
    depth_max_m_text = row.get("depth_max_m", "")
    zero_disparity_pixels = 0
    encoded_far_pixels = 0
    depth_source = "mkv_log_depth"
    depth_mkv = Path(row.get("depth_mkv", ""))
    depth_report = Path(row.get("depth_report_json", ""))
    depth_path = Path(depth_npz) if depth_npz else None
    if depth_mkv.exists() and depth_report.exists():
        depth_m, encoded_far_pixels = load_depth_mkv_frame(row, frame_index)
    elif depth_path is not None and depth_path.exists():
        with np.load(depth_path) as handle:
            depth = handle["depth"][frame_index].astype(np.float32)
        depth_m = depth * float(row.get("depth_scale", 0.01))
        depth_source = "npz_metric_depth"
    else:
        disp_path = Path(row.get("gt_disparity_npz", ""))
        if not disp_path.exists():
            raise FileNotFoundError(
                f"Missing metric depth MKV/report for {row['sample_view_id']}: {depth_mkv}, {depth_report}; "
                f"missing compatible depth_npz: {depth_path}; "
                f"also missing gt_disparity fallback: {disp_path}"
            )
        with np.load(disp_path) as handle:
            disp = handle["disp_gt"][frame_index].astype(np.float32)
        valid_disp = np.isfinite(disp) & (disp > 0)
        zero_disparity_pixels = int((~valid_disp).sum())
        depth_m = np.full(disp.shape, float(row.get("far_depth_m", 0.0)), dtype=np.float32)
        depth_m[valid_disp] = (float(row["baseline_m"]) * float(row["fx_px"])) / disp[valid_disp]
        depth_source = "gt_disparity_oracle_depth"
    finite_positive = np.isfinite(depth_m) & (depth_m > 0)
    clipped_high = np.zeros(depth_m.shape, dtype=bool)
    if depth_max_m_text and float(depth_max_m_text) > 0:
        depth_max_m = float(depth_max_m_text)
        clipped_high = finite_positive & (depth_m > depth_max_m)
        if clipped_high.any():
            depth_m = depth_m.copy()
            depth_m[clipped_high] = depth_max_m
    valid = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
    if not valid.size:
        raise RuntimeError(f"No valid metric depth for {row['sample_view_id']} frame {frame_index}")
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, depth_m)
    return {
        "min_m": float(np.nanmin(valid)),
        "median_m": float(np.nanmedian(valid)),
        "max_m": float(np.nanmax(valid)),
        "clipped_high_pixels": int(clipped_high.sum()),
        "zero_disparity_pixels": zero_disparity_pixels,
        "encoded_far_pixels": encoded_far_pixels,
        "source": depth_source,
    }


def write_single_frame_mp4(input_video: Path, output_video: Path, preview_png: Path, fps: float) -> tuple[int, int, int, float, float]:
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open 3D Photography video: {input_video}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise RuntimeError(f"3D Photography produced an empty video: {input_video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read final frame from {input_video}")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output writer: {output_video}")
    writer.write(frame)
    writer.release()
    cv2.imwrite(str(preview_png), frame)
    return frame_count, width, height, float(frame.mean()), float(frame.std())


def make_config(
    args: argparse.Namespace,
    row: dict[str, str],
    sample_id: str,
    sample_root: Path,
    source_width: int,
    source_height: int,
    calibrated_x_shift: float,
) -> Path:
    with BASE_CONFIG.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    image_dir = sample_root / "image"
    depth_dir = sample_root / "depth"
    mesh_dir = sample_root / "mesh"
    video_dir = sample_root / "video"
    for path in (image_dir, depth_dir, mesh_dir, video_dir):
        path.mkdir(parents=True, exist_ok=True)

    config.update(
        {
            "depth_edge_model_ckpt": str(args.photo_repo / "checkpoints/edge-model.pth"),
            "depth_feat_model_ckpt": str(args.photo_repo / "checkpoints/depth-model.pth"),
            "rgb_feat_model_ckpt": str(args.photo_repo / "checkpoints/color-model.pth"),
            "MiDaS_model_ckpt": str(args.photo_repo / "MiDaS/model.pt"),
            "use_boostmonodepth": False,
            "fps": 1,
            "num_frames": 2,
            "x_shift_range": [float(calibrated_x_shift)],
            "y_shift_range": [float(args.y_shift)],
            "z_shift_range": [float(args.z_shift)],
            "traj_types": ["straight-line"],
            "video_postfix": ["right"],
            "specific": sample_id,
            "longer_side_len": int(args.longer_side_len),
            "src_folder": str(image_dir),
            "depth_folder": str(depth_dir),
            "mesh_folder": str(mesh_dir),
            "video_folder": str(video_dir),
            "load_ply": False,
            "save_ply": True,
            "inference_video": True,
            "gpu_ids": 0,
            "offscreen_rendering": True,
            "img_format": ".jpg",
            "depth_format": ".npy",
            "require_midas": True,
        }
    )
    if args.calibrated_metric_depth:
        fx = float(row["fx_px"])
        fy = fx
        cx = source_width / 2.0
        cy = source_height / 2.0
        config.update(
            {
                "require_midas": False,
                "depth_is_metric": True,
                "stereogenbench_intrinsics": [
                    [fx / source_width, 0.0, cx / source_width],
                    [0.0, fy / source_height, cy / source_height],
                    [0.0, 0.0, 1.0],
                ],
                "crop_border": [0.0, 0.0, 0.0, 0.0],
            }
        )
        if args.depth_max_m is not None:
            config["metric_depth_max_m"] = float(args.depth_max_m)
    config_path = sample_root / "argument_stereogenbench.yml"
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return config_path


def process_one(row: dict[str, str], args: argparse.Namespace) -> dict[str, Any]:
    sample_view_id = row["sample_view_id"]
    target_view = row["target_view"]
    output_dir = args.output_root / sample_view_id
    out_video = output_dir / f"generated_{target_view}.mp4"
    run_info_path = output_dir / "run_info.json"
    if args.skip_existing and out_video.exists() and run_info_path.exists():
        return {"sample_view_id": sample_view_id, "status": "skipped_existing", "output_video": str(out_video)}

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_root = args.work_root / sample_view_id
    sample_id_for_photo = sample_view_id
    frame_index = choose_frame(row, args.frame_index)
    source_jpg = sample_root / "image" / f"{sample_id_for_photo}.jpg"
    source_preview = output_dir / f"source_frame{frame_index:03d}.png"
    source_w, source_h = extract_frame(Path(row["source_rgb"]), frame_index, source_jpg, source_preview)

    depth_stats: dict[str, Any] | None = None
    calibrated_x_shift = float(args.x_shift)
    if args.calibrated_metric_depth:
        row = dict(row)
        row["depth_scale"] = str(args.depth_scale)
        row["depth_max_m"] = "" if args.depth_max_m is None else str(args.depth_max_m)
        row["far_depth_m"] = str(args.far_depth_m)
        depth_npy = sample_root / "depth" / f"{sample_id_for_photo}.npy"
        depth_stats = extract_metric_depth(row, frame_index, depth_npy)
        calibrated_x_shift = float(args.baseline_sign) * float(row["baseline_m"])

    config_path = make_config(args, row, sample_id_for_photo, sample_root, source_w, source_h, calibrated_x_shift)

    log_path = sample_root / "three_d_photo.log"
    command = [str(args.python), str(args.photo_repo / "main.py"), "--config", str(config_path)]
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("MPLBACKEND", "Agg")
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(" ".join(command) + "\n")
        log_handle.flush()
        subprocess.run(command, cwd=str(args.photo_repo), env=env, stdout=log_handle, stderr=subprocess.STDOUT, check=True)
    elapsed = time.time() - started

    raw_video = sample_root / "video" / f"{sample_id_for_photo}_right.mp4"
    preview_generated = output_dir / f"generated_frame{frame_index:03d}.png"
    raw_frames, pred_w, pred_h, frame_mean, frame_std = write_single_frame_mp4(
        raw_video, out_video, preview_generated, parse_fps(row["fps"])
    )

    run_info = {
        "sample_view_id": sample_view_id,
        "sample_id": row["sample_id"],
        "source_view": row["source_view"],
        "target_view": target_view,
        "method": "3D Photography",
        "variant": args.variant,
        "timestamp_unix": time.time(),
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "source_frame_index": frame_index,
        "source_frame_width": source_w,
        "source_frame_height": source_h,
        "photo_repo": str(args.photo_repo),
        "config": str(config_path),
        "work_dir": str(sample_root),
        "raw_3d_photo_video": str(raw_video),
        "raw_3d_photo_frames": raw_frames,
        "output_video": str(out_video),
        "output_width": pred_w,
        "output_height": pred_h,
        "x_shift": args.x_shift,
        "calibrated_x_shift": calibrated_x_shift,
        "y_shift": args.y_shift,
        "z_shift": args.z_shift,
        "calibrated_metric_depth": args.calibrated_metric_depth,
        "baseline_m": float(row["baseline_m"]),
        "baseline_sign": float(args.baseline_sign),
        "fx_px": float(row["fx_px"]),
        "depth_scale": float(args.depth_scale),
        "far_depth_m": float(args.far_depth_m),
        "depth_max_m": None if args.depth_max_m is None else float(args.depth_max_m),
        "metric_depth_source": depth_stats["source"] if depth_stats else None,
        "metric_depth_min_m": depth_stats["min_m"] if depth_stats else None,
        "metric_depth_median_m": depth_stats["median_m"] if depth_stats else None,
        "metric_depth_max_m": depth_stats["max_m"] if depth_stats else None,
        "metric_depth_clipped_high_pixels": depth_stats["clipped_high_pixels"] if depth_stats else None,
        "metric_depth_encoded_far_pixels": depth_stats["encoded_far_pixels"] if depth_stats else None,
        "metric_depth_zero_disparity_pixels": depth_stats["zero_disparity_pixels"] if depth_stats else None,
        "longer_side_len": args.longer_side_len,
        "output_frame_mean": frame_mean,
        "output_frame_std": frame_std,
        "elapsed_seconds": elapsed,
        "evaluation_note": "single-frame image baseline; evaluate with MAX_FRAMES=1",
    }
    run_info_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return {
        "sample_view_id": sample_view_id,
        "status": "generated",
        "output_video": str(out_video),
        "source_frame_index": frame_index,
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    args = parse_args()
    args.variant = args.variant or args.output_root.name
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"Invalid shard-index {args.shard_index} for num-shards {args.num_shards}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    rows = select_rows(load_rows(args.manifest, args.source_view), args)
    print(f"Selected {len(rows)} rows for shard {args.shard_index}/{args.num_shards}", flush=True)

    failures = 0
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['sample_view_id']}", flush=True)
        try:
            payload = process_one(row, args)
        except Exception as exc:
            failures += 1
            payload = {
                "sample_view_id": row["sample_view_id"],
                "status": "failed",
                "error": repr(exc),
                "timestamp_unix": time.time(),
            }
            if args.fail_fast:
                append_jsonl(args.status_jsonl, payload)
                raise
        payload["timestamp_unix"] = time.time()
        append_jsonl(args.status_jsonl, payload)
        print(json.dumps(payload, sort_keys=True), flush=True)

    if failures:
        print(f"Failed rows: {failures}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
