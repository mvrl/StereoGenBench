#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

STEREOCRAFTER_REPO = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/MetricSVG/"
    "StereoCrafter/StereoCrafter"
)
WORK_ROOT = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/StereoCrafter"
)
DEFAULT_MANIFEST = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
)
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions" / "StereoCrafterGT"
DEFAULT_PRETRAINED = STEREOCRAFTER_REPO / "weights" / "stable-video-diffusion-img2vid-xt-1-1"
DEFAULT_STEREO_UNET = STEREOCRAFTER_REPO / "weights" / "StereoCrafter"


class ForwardWarpStereo(nn.Module):
    def __init__(self, flow_sign: float, eps: float = 1e-6, weight_disparity_clip: float = 80.0):
        super().__init__()
        self.flow_sign = float(flow_sign)
        self.eps = eps
        self.weight_disparity_clip = weight_disparity_clip

    @staticmethod
    def _splat_h(values: torch.Tensor, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = values.shape
        valid = (x >= 0) & (x <= width - 1)
        x = x.clamp(0, width - 1).long()
        yy = torch.arange(height, device=values.device).view(1, height, 1).expand(batch, -1, width)
        indices = (yy * width + x).view(batch, 1, -1).expand(-1, channels, -1)
        src = (values * weights.unsqueeze(1) * valid.unsqueeze(1).to(values.dtype)).view(batch, channels, -1)
        out = values.new_zeros((batch, channels, height * width))
        out.scatter_add_(2, indices, src)
        return out.view(batch, channels, height, width)

    @classmethod
    def _forward_warp(cls, values: torch.Tensor, flow_x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = values.shape
        xx = torch.arange(width, device=values.device, dtype=values.dtype).view(1, 1, width).expand(batch, height, -1)
        target_x = xx + flow_x

        x0 = torch.floor(target_x)
        x1 = x0 + 1
        w0 = x1 - target_x
        w1 = target_x - x0
        return cls._splat_h(values, x0, w0) + cls._splat_h(values, x1, w1)

    def forward(self, image: torch.Tensor, disparity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        disparity = disparity.contiguous()
        image = image.contiguous()
        weights = disparity - disparity.amin(dim=(2, 3), keepdim=True)
        weights = weights.clamp(min=0.0, max=self.weight_disparity_clip)
        weights = torch.pow(torch.tensor(1.414, device=weights.device, dtype=weights.dtype), weights)
        flow_x = self.flow_sign * disparity.squeeze(1)
        accum = self._forward_warp(image * weights, flow_x)
        norm = self._forward_warp(weights, flow_x).clamp_(min=self.eps)
        right = accum / norm
        occ = self._forward_warp(torch.ones_like(disparity), flow_x).clamp_(0.0, 1.0)
        return right, 1.0 - occ


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run StereoCrafter with StereoGenBench GT disparity instead of DepthCrafter-predicted depth."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--status-jsonl", type=Path, default=WORK_ROOT / "logs" / "stereocrafter" / "status_gt_smoke.jsonl")
    parser.add_argument("--sample-view-ids", nargs="*", default=None)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--target-width", type=int, default=512)
    parser.add_argument("--target-height", type=int, default=512)
    parser.add_argument("--pre-trained-path", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--stereo-unet-path", type=Path, default=DEFAULT_STEREO_UNET)
    parser.add_argument("--frames-chunk", type=int, default=8)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--tile-num", type=int, default=1)
    parser.add_argument("--skip-inpainting", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--write-anaglyph", action="store_true")
    parser.add_argument("--weight-disparity-clip", type=float, default=80.0)
    parser.add_argument("--preview-frame-index", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def parse_fps(text: str) -> float:
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        return float(numerator) / float(denominator)
    return float(text)


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_id_filter(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                out.add(part)
    return out or None


def select_rows(args: argparse.Namespace, rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    ids = parse_id_filter(args.sample_view_ids)
    filtered = []
    for row in sorted(rows, key=lambda item: item["sample_view_id"]):
        if ids and row["sample_view_id"] not in ids:
            continue
        if args.source_view and row.get("source_view") != args.source_view:
            continue
        filtered.append(row)
    sharded = [row for idx, row in enumerate(filtered) if idx % args.num_shards == args.shard_index]
    if args.limit is not None:
        sharded = sharded[: args.limit]
    return sharded, len(filtered)


def load_disparity(path: Path) -> np.ndarray:
    with np.load(path) as handle:
        key = "disp_gt" if "disp_gt" in handle.files else handle.files[0]
        disparity = handle[key].astype(np.float32)
    if disparity.ndim != 3:
        raise ValueError(f"Expected disparity as T,H,W in {path}, got {disparity.shape}")
    disparity = np.nan_to_num(disparity, nan=0.0, posinf=0.0, neginf=0.0)
    disparity[disparity < 0] = 0.0
    return disparity


def colorize_disparity(disparity: np.ndarray) -> np.ndarray:
    valid = np.isfinite(disparity) & (disparity > 0)
    if not valid.any():
        return np.zeros((*disparity.shape, 3), dtype=np.uint8)
    lo = float(np.percentile(disparity[valid], 1))
    hi = float(np.percentile(disparity[valid], 99))
    if hi <= lo:
        hi = lo + 1.0
    norm = np.zeros(disparity.shape, dtype=np.uint8)
    norm[valid] = np.clip((disparity[valid] - lo) / (hi - lo), 0, 1) * 255
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {path}")
    return writer


def write_rgb(writer: cv2.VideoWriter, frame_rgb: np.ndarray) -> None:
    writer.write(cv2.cvtColor(np.clip(frame_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def resize_disparity(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    scale_x = float(target_width) / float(frame.shape[1])
    resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    resized = resized * scale_x
    resized = np.nan_to_num(resized, nan=0.0, posinf=0.0, neginf=0.0)
    resized[resized < 0] = 0.0
    return resized.astype(np.float32)


def flow_sign_for_row(row: dict[str, str]) -> float:
    target_view = row.get("target_view", "right")
    if target_view == "right":
        return -1.0
    if target_view == "left":
        return 1.0
    raise ValueError(f"Unsupported target_view={target_view!r}")


def build_gt_splat_grid(
    row: dict[str, str],
    out_dir: Path,
    args: argparse.Namespace,
) -> dict:
    source_path = Path(row["source_rgb"])
    disp_path = Path(row["gt_disparity_npz"])
    sample_view_id = row["sample_view_id"]
    target_view = row["target_view"]
    fps = parse_fps(row["fps"])
    width = args.target_width
    height = args.target_height
    max_frames = args.max_frames

    splat_path = out_dir / f"{sample_view_id}_gt_splatting_results.mp4"
    warped_path = out_dir / f"warped_{target_view}_gt.mp4"
    preview_path = out_dir / "gt_splat_preview.png"
    run_info_path = out_dir / "run_info.json"
    if args.skip_existing and splat_path.exists() and warped_path.exists():
        return {
            "splat_video": str(splat_path),
            "warped_video": str(warped_path),
            "preview_png": str(preview_path),
            "frames_rendered": None,
            "status": "skipped_existing_splat",
        }

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is required for Forward_Warp, but torch.cuda.is_available() is false.")

    disparity = load_disparity(disp_path)
    reader = cv2.VideoCapture(str(source_path))
    if not reader.isOpened():
        raise RuntimeError(f"Could not open source video: {source_path}")

    print(
        f"[splat] {sample_view_id}: source={source_path} disp={disp_path} "
        f"frames={max_frames} size={width}x{height} device={args.device}",
        flush=True,
    )
    grid_writer = open_writer(splat_path, fps, (width * 2, height * 2))
    warped_writer = open_writer(warped_path, fps, (width, height))
    projector = ForwardWarpStereo(
        flow_sign=flow_sign_for_row(row),
        weight_disparity_clip=args.weight_disparity_clip,
    ).to(args.device)

    frames_rendered = 0
    preview_frame = None
    disp_stats = []
    try:
        total = disparity.shape[0] if max_frames is None else min(disparity.shape[0], max_frames)
        for frame_index in range(total):
            ok, frame_bgr = reader.read()
            if not ok:
                break
            source_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            source_rgb = cv2.resize(source_rgb, (width, height), interpolation=cv2.INTER_AREA)
            disp = resize_disparity(disparity[frame_index], width, height)
            valid = disp > 0
            if valid.any():
                disp_stats.append(
                    {
                        "frame": frame_index,
                        "min": float(np.percentile(disp[valid], 1)),
                        "max": float(np.percentile(disp[valid], 99)),
                        "mean": float(disp[valid].mean()),
                    }
                )

            left_tensor = torch.from_numpy(source_rgb).permute(2, 0, 1).unsqueeze(0).float().to(args.device) / 255.0
            disp_tensor = torch.from_numpy(disp).unsqueeze(0).unsqueeze(0).float().to(args.device)
            with torch.no_grad():
                warped_tensor, occ_tensor = projector(left_tensor, disp_tensor)
            warped_rgb = (
                warped_tensor[0].detach().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255.0
            ).astype(np.uint8)
            occ_rgb = (
                occ_tensor[0].detach().cpu().permute(1, 2, 0).numpy().repeat(3, axis=2).clip(0, 1) * 255.0
            ).astype(np.uint8)
            disp_vis = colorize_disparity(disp)
            top = np.concatenate([source_rgb, disp_vis], axis=1)
            bottom = np.concatenate([occ_rgb, warped_rgb], axis=1)
            grid = np.concatenate([top, bottom], axis=0)
            write_rgb(grid_writer, grid)
            write_rgb(warped_writer, warped_rgb)
            if frame_index == min(args.preview_frame_index, total - 1):
                preview_frame = grid
            frames_rendered += 1
            print(f"[splat] rendered frame {frames_rendered}/{total}", flush=True)
    finally:
        reader.release()
        grid_writer.release()
        warped_writer.release()

    if frames_rendered == 0:
        raise RuntimeError(f"No frames rendered for {sample_view_id}")

    if preview_frame is not None:
        cv2.imwrite(str(preview_path), cv2.cvtColor(preview_frame, cv2.COLOR_RGB2BGR))

    run_info = {
        "sample_view_id": sample_view_id,
        "source_rgb": str(source_path),
        "target_rgb": row["target_rgb"],
        "gt_disparity_npz": str(disp_path),
        "source_view": row["source_view"],
        "target_view": target_view,
        "target_width": width,
        "target_height": height,
        "frames_rendered": frames_rendered,
        "fps": fps,
        "flow_sign": flow_sign_for_row(row),
        "weight_disparity_clip": args.weight_disparity_clip,
        "disparity_stats_sample": disp_stats[:5],
        "splat_video": str(splat_path),
        "warped_video": str(warped_path),
        "preview_png": str(preview_path),
    }
    with run_info_path.open("w", encoding="utf-8") as handle:
        json.dump(run_info, handle, indent=2)

    return {
        "splat_video": str(splat_path),
        "warped_video": str(warped_path),
        "preview_png": str(preview_path),
        "run_info_json": str(run_info_path),
        "frames_rendered": frames_rendered,
        "status": "generated_splat",
    }


def expected_sbs_path(splat_video: Path, out_dir: Path) -> Path:
    stem = splat_video.name.replace(".mp4", "").replace("_splatting_results", "")
    return out_dir / f"{stem}_inpainting_results_sbs.mp4"


def run_inpainting(splat_video: Path, out_dir: Path, args: argparse.Namespace) -> Path:
    sbs_path = expected_sbs_path(splat_video, out_dir)
    if args.skip_existing and sbs_path.exists():
        return sbs_path
    cmd = [
        sys.executable,
        str(STEREOCRAFTER_REPO / "inpainting_inference.py"),
        "--pre_trained_path",
        str(args.pre_trained_path),
        "--unet_path",
        str(args.stereo_unet_path),
        "--input_video_path",
        str(splat_video),
        "--save_dir",
        str(out_dir),
        "--frames_chunk",
        str(args.frames_chunk),
        "--overlap",
        str(args.overlap),
        "--tile_num",
        str(args.tile_num),
        "--height",
        str(args.target_height),
        "--width",
        str(args.target_width),
        "--write_anaglyph",
        "True" if args.write_anaglyph else "False",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{STEREOCRAFTER_REPO}:{env.get('PYTHONPATH', '')}"
    subprocess.run(cmd, cwd=str(STEREOCRAFTER_REPO), env=env, check=True)
    if not sbs_path.exists():
        raise RuntimeError(f"Inpainting finished but expected SBS output is missing: {sbs_path}")
    return sbs_path


def extract_right_from_sbs(sbs_path: Path, output_path: Path) -> int:
    reader = cv2.VideoCapture(str(sbs_path))
    if not reader.isOpened():
        raise RuntimeError(f"Could not open SBS video: {sbs_path}")
    fps = reader.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    right_width = width // 2
    writer = open_writer(output_path, fps, (right_width, height))
    count = 0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            writer.write(frame[:, right_width:])
            count += 1
    finally:
        reader.release()
        writer.release()
    if count == 0:
        raise RuntimeError(f"No frames extracted from SBS output: {sbs_path}")
    return count


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def process_one(row: dict[str, str], args: argparse.Namespace) -> dict:
    sample_view_id = row["sample_view_id"]
    out_dir = args.output_root / sample_view_id
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    splat_info = build_gt_splat_grid(row, out_dir, args)
    payload = {
        "sample_view_id": sample_view_id,
        "status": splat_info["status"],
        "model": "StereoCrafterGT",
        "source_view": row["source_view"],
        "target_view": row["target_view"],
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "gt_disparity_npz": row["gt_disparity_npz"],
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        **splat_info,
    }
    if not args.skip_inpainting:
        sbs_path = run_inpainting(Path(splat_info["splat_video"]), out_dir, args)
        right_path = out_dir / f"generated_{row['target_view']}.mp4"
        right_frames = extract_right_from_sbs(sbs_path, right_path)
        payload.update(
            {
                "status": "ok",
                "sbs_video": str(sbs_path),
                "output_video": str(right_path),
                "right_frames": right_frames,
            }
        )
    payload["elapsed_seconds"] = time.time() - started
    payload["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return payload


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must satisfy 0 <= index < num_shards")
    rows = load_manifest(args.manifest)
    selected, total_filtered = select_rows(args, rows)
    print(
        f"Selected {len(selected)} rows from {total_filtered} matching rows; "
        f"manifest={args.manifest}",
        flush=True,
    )
    for row in selected:
        try:
            payload = process_one(row, args)
        except Exception as exc:
            payload = {
                "sample_view_id": row.get("sample_view_id"),
                "status": "error",
                "error": repr(exc),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            append_jsonl(args.status_jsonl, payload)
            print(json.dumps(payload), flush=True)
            raise
        append_jsonl(args.status_jsonl, payload)
        print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
