#!/usr/bin/env python3
"""Run SVG with Metric3D metric depth on Stereo4D and Argoverse eval videos."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
SVG_ROOT = ROOT / "projects/Ice_temp/MetricSVG/SVG/Stereoscopic-Video-Generation-via-Denoising-Frame-Matrix"
ZEROSCOPE = ROOT / "projects/Ice_temp/OpenSourceStereoModels/weights/svg/zeroscope_v2_576w"

DATASETS = {
    "stereo4d": ROOT / "datasets/stereo_video/Stereo4D_EVAL",
    "argoverse": ROOT / "datasets/stereo_video/Argoverse_eval",
}

IMAGENET_MEAN = torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32)[:, None, None]
IMAGENET_STD = torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32)[:, None, None]


@dataclass
class Sample:
    dataset: str
    left_path: Path
    right_path: Path
    baseline: float
    prompt: str

    @property
    def stem(self) -> str:
        return self.left_path.stem


def run(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None) -> None:
    print("[cmd]", " ".join(str(x) for x in cmd), flush=True)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("\n[cmd] " + " ".join(str(x) for x in cmd) + "\n")
            handle.flush()
            subprocess.run(cmd, cwd=cwd, check=True, stdout=handle, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, cwd=cwd, check=True)


def video_fps(path: Path, default: float = 10.0) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        return default
    return float(fps)


def chunk_starts(total: int, chunk_frames: int, overlap: int) -> list[int]:
    if total <= 0:
        return []
    if chunk_frames <= 0:
        raise ValueError("--svg-chunk-frames must be positive")
    if overlap < 0 or overlap >= chunk_frames:
        raise ValueError("--svg-overlap must be >= 0 and < --svg-chunk-frames")
    if total <= chunk_frames:
        return [0]
    step = chunk_frames - overlap
    starts = list(range(0, max(total - chunk_frames + 1, 1), step))
    last = total - chunk_frames
    if starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def read_samples(dataset: str, limit: int | None = None) -> list[Sample]:
    dataset_root = DATASETS[dataset]
    meta = dataset_root / "metadata_with_caption.csv"
    samples: list[Sample] = []
    with meta.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            left_path = Path(row["left_path"])
            right_path = Path(row["right_path"])
            baseline = float(row.get("baseline") or (0.063 if dataset == "stereo4d" else 0.3))
            prompt = (row.get("text") or "").replace("\n", " ").strip()
            samples.append(Sample(dataset, left_path, right_path, baseline, prompt))
    samples.sort(key=lambda item: item.left_path.name)
    if limit is not None:
        samples = samples[:limit]
    return samples


def extract_frames(left_video: Path, image_dir: Path, width: int, height: int, max_frames: int, force: bool) -> int:
    image_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(image_dir.glob("*.jpg"))
    if existing and not force:
        return len(existing)
    for p in existing:
        p.unlink()
    run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(left_video),
            "-vf",
            f"scale={width}:{height}",
            "-vframes",
            str(max_frames),
            str(image_dir / "%05d.jpg"),
        ]
    )
    return len(sorted(image_dir.glob("*.jpg")))


def load_metric3d(model_name: str, device: torch.device):
    print(f"[metric3d] loading {model_name}", flush=True)
    model = torch.hub.load("yvanyin/metric3d", model_name, pretrain=True, trust_repo=True)
    model.to(device).eval()
    return model


def metric3d_depth_for_image(
    model,
    image_path: Path,
    device: torch.device,
    metric_focal: float,
    input_size: tuple[int, int] = (616, 1064),
) -> np.ndarray:
    rgb_origin = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if rgb_origin is None:
        raise FileNotFoundError(image_path)
    rgb_origin = rgb_origin[:, :, ::-1]
    h0, w0 = rgb_origin.shape[:2]

    scale = min(input_size[0] / h0, input_size[1] / w0)
    resized_w = int(round(w0 * scale))
    resized_h = int(round(h0 * scale))
    rgb = cv2.resize(rgb_origin, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    scaled_fx = metric_focal * scale
    pad_h = input_size[0] - resized_h
    pad_w = input_size[1] - resized_w
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    rgb = cv2.copyMakeBorder(
        rgb,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=[123.675, 116.28, 103.53],
    )

    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    tensor = tensor[None].to(device)

    with torch.inference_mode():
        pred_depth, _confidence, _output = model.inference({"input": tensor})

    pred_depth = pred_depth.squeeze()
    pred_depth = pred_depth[
        pad_top : pred_depth.shape[0] - pad_bottom,
        pad_left : pred_depth.shape[1] - pad_right,
    ]
    pred_depth = F.interpolate(
        pred_depth[None, None],
        size=(h0, w0),
        mode="bilinear",
        align_corners=False,
    ).squeeze()
    pred_depth = pred_depth * (scaled_fx / 1000.0)
    pred_depth = torch.clamp(pred_depth, 0.1, 300.0)
    return pred_depth.detach().cpu().numpy().astype(np.float32)


def generate_metric_depths(
    model,
    image_dir: Path,
    depth_m_dir: Path,
    svg_depth_dir: Path,
    device: torch.device,
    metric_focal: float,
    force: bool,
) -> None:
    depth_m_dir.mkdir(parents=True, exist_ok=True)
    svg_depth_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(image_dir.glob("*.jpg"))
    stats = []
    for frame in frames:
        out_m = depth_m_dir / f"{frame.stem}.npy"
        out_inv = svg_depth_dir / f"{frame.stem}.npy"
        if out_m.exists() and out_inv.exists() and not force:
            continue
        depth_m = metric3d_depth_for_image(model, frame, device, metric_focal)
        inv_depth = 1.0 / np.maximum(depth_m, 1e-6)
        np.save(out_m, depth_m)
        np.save(out_inv, inv_depth.astype(np.float32))
        finite = depth_m[np.isfinite(depth_m)]
        stats.append(
            {
                "frame": frame.name,
                "min": float(np.min(finite)) if finite.size else None,
                "median": float(np.median(finite)) if finite.size else None,
                "max": float(np.max(finite)) if finite.size else None,
            }
        )
    if stats:
        (depth_m_dir.parent / "depth_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def prepare_svg_chunk(
    image_paths: list[Path],
    depth_paths: list[Path],
    chunk_dir: Path,
    frame_indices: list[int],
    force: bool,
) -> None:
    image_dir = chunk_dir / "images"
    depth_dir = chunk_dir / "depths"
    if force and chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    for local_idx, frame_idx in enumerate(frame_indices):
        image_out = image_dir / f"{local_idx:05d}.jpg"
        depth_out = depth_dir / f"{local_idx:05d}.npy"
        if not image_out.exists() or force:
            shutil.copy2(image_paths[frame_idx], image_out)
        if not depth_out.exists() or force:
            shutil.copy2(depth_paths[frame_idx], depth_out)


def encode_sbs_video(
    image_paths: list[Path],
    right_rgb: np.ndarray,
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc("m", "p", "4", "v"), fps, (width * 2, height))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open video writer: {output_path}")
    try:
        for idx, right in enumerate(right_rgb):
            left_bgr = cv2.imread(str(image_paths[idx]), cv2.IMREAD_COLOR)
            if left_bgr is None:
                raise FileNotFoundError(image_paths[idx])
            if left_bgr.shape[:2] != (height, width):
                left_bgr = cv2.resize(left_bgr, (width, height), interpolation=cv2.INTER_AREA)
            right_bgr = cv2.cvtColor(right, cv2.COLOR_RGB2BGR)
            if right_bgr.shape[:2] != (height, width):
                right_bgr = cv2.resize(right_bgr, (width, height), interpolation=cv2.INTER_CUBIC)
            writer.write(np.concatenate([left_bgr, right_bgr], axis=1))
    finally:
        writer.release()


def run_svg_for_sample(sample: Sample, args: argparse.Namespace, model, device: torch.device) -> dict:
    dataset_root = DATASETS[sample.dataset]
    run_root = dataset_root / "svg_metric3d_runs" / args.variant
    work_scene = run_root / "work" / sample.stem
    image_dir = work_scene / "images"
    depth_m_dir = work_scene / "depth_m"
    svg_depth_dir = work_scene / "depths"
    svg_out = run_root / "svg_results" / sample.stem
    pred_dir = run_root / "pred_sbs"
    pred_path = pred_dir / sample.left_path.name
    log_path = run_root / "logs" / f"{sample.stem}.log"

    if pred_path.exists() and not args.force:
        print(f"[skip] existing prediction: {pred_path}", flush=True)
        return {"sample": sample.left_path.name, "status": "skipped", "pred_path": str(pred_path)}

    n_frames = extract_frames(sample.left_path, image_dir, args.width, args.height, args.max_frames, args.force_frames)
    if n_frames <= 0:
        raise RuntimeError(f"No frames extracted for {sample.left_path}")

    generate_metric_depths(
        model,
        image_dir,
        depth_m_dir,
        svg_depth_dir,
        device,
        args.focal,
        force=args.force_depth,
    )

    if args.skip_svg:
        return {
            "sample": sample.left_path.name,
            "status": "preflight_done",
            "left_path": str(sample.left_path),
            "right_path": str(sample.right_path),
            "baseline": sample.baseline,
            "prompt": sample.prompt,
            "frames": n_frames,
            "images": str(image_dir),
            "depths": str(svg_depth_dir),
            "temporal_policy": "chunked_svg_overlap_average",
            "svg_chunk_frames": args.svg_chunk_frames,
            "svg_overlap": args.svg_overlap,
            "timestamp_unix": time.time(),
        }

    latent_w = args.width // 8
    latent_h = args.height // 8
    image_paths = sorted(image_dir.glob("*.jpg"))
    depth_paths = sorted(svg_depth_dir.glob("*.npy"))
    if len(image_paths) < n_frames or len(depth_paths) < n_frames:
        raise RuntimeError(
            f"expected {n_frames} frames/depths, found {len(image_paths)} images and {len(depth_paths)} depths"
        )

    starts = chunk_starts(n_frames, args.svg_chunk_frames, args.svg_overlap)
    acc = np.zeros((n_frames, args.height, args.width, 3), dtype=np.float32)
    weights = np.zeros((n_frames, 1, 1, 1), dtype=np.float32)

    chunk_root = work_scene / "chunks"
    for chunk_idx, start in enumerate(starts):
        frame_indices = [min(start + i, n_frames - 1) for i in range(args.svg_chunk_frames)]
        chunk_dir = chunk_root / f"chunk_{chunk_idx:03d}_{start:05d}"
        chunk_matrix = chunk_dir / "frame_matrix"
        chunk_out = svg_out / f"chunk_{chunk_idx:03d}_{start:05d}"
        prepare_svg_chunk(image_paths, depth_paths, chunk_dir, frame_indices, args.force_frame_matrix)

        if chunk_matrix.exists() and args.force_frame_matrix:
            shutil.rmtree(chunk_matrix)
        if not chunk_matrix.exists() or not any(chunk_matrix.glob("*.jpg")):
            run(
                [
                    sys.executable,
                    "create_frame_matrix.py",
                    "--img_path",
                    str(chunk_dir) + "/",
                    "--depth_path",
                    str(chunk_dir) + "/",
                    "--output_path",
                    str(chunk_matrix),
                    "--use_refined_depth",
                    "0",
                    "--depth_suffix",
                    ".npy",
                    "--num_frames",
                    str(args.svg_chunk_frames),
                    "--width",
                    str(args.width),
                    "--height",
                    str(args.height),
                    "--focal",
                    str(args.focal),
                    "--max_baseline",
                    str(sample.baseline),
                    "--num_training_views",
                    str(args.num_views),
                    "--left2right",
                    "--use_metric_depth",
                ],
                cwd=SVG_ROOT,
                log_path=log_path,
            )

        right_names = sorted(chunk_out.glob(f"view{args.num_views - 1:03d}_*.jpg"))
        if len(right_names) < args.svg_chunk_frames or args.force:
            if chunk_out.exists() and args.force:
                shutil.rmtree(chunk_out)
            svg_cmd = [
                sys.executable,
                "svg.py",
                "--prompt",
                sample.prompt,
                "--init_image",
                str(chunk_matrix),
                "--output_root",
                str(chunk_out),
                "--model_path",
                str(ZEROSCOPE),
                "--num_frames",
                str(args.svg_chunk_frames),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--latent_w",
                str(latent_w),
                "--latent_h",
                str(latent_h),
                "--num_views",
                str(args.num_views),
                "--last_view_idx",
                str(args.num_views - 1),
                "--erode_size",
                str(args.erode_size),
                "--num_inference_steps",
                str(args.svg_num_inference_steps),
            ]
            if args.svg_resample is not None:
                svg_cmd.extend(["--resample", str(args.svg_resample)])
            if args.svg_last_view_resample is not None:
                svg_cmd.extend(["--last_view_resample", str(args.svg_last_view_resample)])
            if args.svg_frame_matrix_end is not None:
                svg_cmd.extend(["--frame_matrix_end", str(args.svg_frame_matrix_end)])
            run(svg_cmd, cwd=SVG_ROOT, log_path=log_path)
            right_names = sorted(chunk_out.glob(f"view{args.num_views - 1:03d}_*.jpg"))
        if len(right_names) < args.svg_chunk_frames:
            raise RuntimeError(f"expected {args.svg_chunk_frames} right frames in {chunk_out}, found {len(right_names)}")

        for local_idx, frame_idx in enumerate(frame_indices):
            img_bgr = cv2.imread(str(right_names[local_idx]), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(right_names[local_idx])
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if img_rgb.shape[:2] != (args.height, args.width):
                img_rgb = cv2.resize(img_rgb, (args.width, args.height), interpolation=cv2.INTER_CUBIC)
            acc[frame_idx] += img_rgb.astype(np.float32)
            weights[frame_idx] += 1.0

    missing = np.where(weights[:, 0, 0, 0] == 0)[0]
    if len(missing):
        raise RuntimeError(f"missing merged frames: {missing[:10].tolist()}")
    merged_right = np.clip(acc / weights, 0, 255).astype(np.uint8)
    merged_dir = work_scene / "merged_right_frames"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True)
    for idx, frame in enumerate(merged_right):
        cv2.imwrite(str(merged_dir / f"frame_{idx:06d}.png"), frame[:, :, ::-1])

    encode_sbs_video(image_paths[:n_frames], merged_right, pred_path, video_fps(sample.left_path), args.width, args.height)
    pred_dir.mkdir(parents=True, exist_ok=True)
    return {
        "sample": sample.left_path.name,
        "status": "done",
        "left_path": str(sample.left_path),
        "right_path": str(sample.right_path),
        "baseline": sample.baseline,
        "prompt": sample.prompt,
        "frames": n_frames,
        "pred_path": str(pred_path),
        "svg_result": str(svg_out),
        "temporal_policy": "chunked_svg_overlap_average",
        "svg_chunk_frames": args.svg_chunk_frames,
        "svg_overlap": args.svg_overlap,
        "svg_num_inference_steps": args.svg_num_inference_steps,
        "svg_resample": args.svg_resample,
        "svg_last_view_resample": args.svg_last_view_resample,
        "timestamp_unix": time.time(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["stereo4d", "argoverse"], required=True)
    parser.add_argument("--variant", default="metric3d_vit_small")
    parser.add_argument("--metric3d-model", default="metric3d_vit_small")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=1, help="1-based inclusive sample start after sorting")
    parser.add_argument("--end-index", type=int, default=None, help="1-based inclusive sample end after sorting")
    parser.add_argument("--max-frames", type=int, default=81)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--focal", type=float, default=800.0)
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--erode-size", type=int, default=1)
    parser.add_argument("--svg-chunk-frames", type=int, default=16)
    parser.add_argument("--svg-overlap", type=int, default=4)
    parser.add_argument("--svg-num-inference-steps", type=int, default=30)
    parser.add_argument("--svg-resample", type=int, default=None)
    parser.add_argument("--svg-last-view-resample", type=int, default=None)
    parser.add_argument("--svg-frame-matrix-end", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-frames", action="store_true")
    parser.add_argument("--force-depth", action="store_true")
    parser.add_argument("--force-frame-matrix", action="store_true")
    parser.add_argument("--skip-svg", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not SVG_ROOT.exists():
        raise FileNotFoundError(SVG_ROOT)
    if not ZEROSCOPE.exists():
        raise FileNotFoundError(ZEROSCOPE)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)
    samples = read_samples(args.dataset, args.limit)
    if args.start_index < 1:
        raise ValueError("--start-index must be >= 1")
    if args.end_index is not None and args.end_index < args.start_index:
        raise ValueError("--end-index must be >= --start-index")
    start = args.start_index - 1
    end = args.end_index
    samples = samples[start:end]
    if not samples:
        raise ValueError(
            f"No samples selected for {args.dataset}: start_index={args.start_index}, "
            f"end_index={args.end_index}, limit={args.limit}"
        )
    print(
        f"[samples] selected {len(samples)} sample(s), "
        f"start_index={args.start_index}, end_index={args.end_index}",
        flush=True,
    )
    model = load_metric3d(args.metric3d_model, device)

    dataset_root = DATASETS[args.dataset]
    run_root = dataset_root / "svg_metric3d_runs" / args.variant
    if args.start_index != 1 or args.end_index is not None:
        end_label = args.end_index if args.end_index is not None else "end"
        manifest_path = run_root / f"manifest_{args.start_index}_{end_label}.jsonl"
    else:
        manifest_path = run_root / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as manifest:
        for idx, sample in enumerate(samples, start=1):
            print(f"== [{idx}/{len(samples)}] {args.dataset}: {sample.left_path.name} ==", flush=True)
            try:
                record = run_svg_for_sample(sample, args, model, device)
            except Exception as exc:
                record = {
                    "sample": sample.left_path.name,
                    "status": "failed",
                    "error": repr(exc),
                    "timestamp_unix": time.time(),
                }
                print(f"[failed] {sample.left_path.name}: {exc!r}", flush=True)
                if not args.keep_going:
                    manifest.write(json.dumps(record, sort_keys=True) + "\n")
                    manifest.flush()
                    raise
            manifest.write(json.dumps(record, sort_keys=True) + "\n")
            manifest.flush()
    print(f"[done] manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
