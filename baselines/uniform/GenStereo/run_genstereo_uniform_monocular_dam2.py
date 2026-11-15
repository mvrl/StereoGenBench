#!/usr/bin/env python3
"""Run GenStereo on StereoGenBench uniform scenes with monocular DAM2 depth."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_pil_image

WORK_ROOT = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/GenStereo"
)
DEFAULT_MANIFEST = WORK_ROOT / "manifests" / "uniform_left_right_views.csv"
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions" / "GenStereoMonocularDAM2Scale015"
GENSTEREO_REPO = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/MetricSVG/GenStereo/GenStereo"
)
GENSTEREO_CHECKPOINTS = GENSTEREO_REPO / "checkpoints"
INFER_SIZE = 768

sys.path.insert(0, str(GENSTEREO_REPO))
from extern.DAM2.depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from genstereo import AdaptiveFusionLayer, GenStereo  # noqa: E402
from run_genstereo_uniform_gt_disparity import (  # noqa: E402
    append_jsonl,
    center_square_crop_box,
    colorize_disparity,
    crop_and_resize_image,
    load_genstereo,
    load_manifest,
    morph_open,
    parse_csv_values,
    parse_fps,
    select_rows,
)


DAM2_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def load_dam2(encoder: str, device: str) -> DepthAnythingV2:
    if encoder not in DAM2_CONFIGS:
        raise ValueError(f"Unsupported DAM2 encoder: {encoder}")
    checkpoint = GENSTEREO_CHECKPOINTS / f"depth_anything_v2_{encoder}.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing DAM2 checkpoint: {checkpoint}")
    model = DepthAnythingV2(**DAM2_CONFIGS[encoder])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model.to(device).eval()


def normalize_disparity(depth: np.ndarray, scale_factor: float, infer_size: int) -> np.ndarray:
    depth = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(depth.min())
    hi = float(depth.max())
    if hi <= lo:
        return np.zeros_like(depth, dtype=np.float32)
    return ((depth - lo) / (hi - lo) * scale_factor * infer_size).astype(np.float32)


def infer_dam2_disparity(
    dam2: DepthAnythingV2,
    image: Image.Image,
    scale_factor: float,
    infer_size: int,
) -> np.ndarray:
    image_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    depth = dam2.infer_image(image_bgr)
    return normalize_disparity(depth, scale_factor=scale_factor, infer_size=infer_size)


def render_frame(
    model: GenStereo,
    fusion_model: AdaptiveFusionLayer,
    source_image: Image.Image,
    disparity: np.ndarray,
    device: str,
) -> tuple[Image.Image, Image.Image]:
    disparity_tensor = torch.from_numpy(disparity).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        renders = model(src_image=source_image, src_disparity=disparity_tensor, ratio=None)
        warped = (renders["warped"] + 1) / 2
        mask = morph_open(renders["mask"]).to(device)
        fused = fusion_model(renders["synthesized"].float(), warped.float(), mask.float())
    return to_pil_image(fused[0].detach().cpu()), to_pil_image(warped[0].detach().cpu())


def process_one(
    row: dict[str, str],
    dam2: DepthAnythingV2,
    model: GenStereo,
    fusion_model: AdaptiveFusionLayer,
    device: str,
    output_root: Path,
    infer_size: int,
    scale_factor: float,
    max_frames: int | None,
    preview_frame_index: int,
    skip_existing: bool,
) -> dict:
    sample_view_id = row["sample_view_id"]
    target_view = row["target_view"]
    needs_hflip = row.get("needs_hflip_for_genstereo", "0") == "1"
    out_dir = output_root / sample_view_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"generated_{target_view}.mp4"
    run_info_path = out_dir / "run_info.json"
    if skip_existing and out_video.exists() and run_info_path.exists():
        return {
            "sample_view_id": sample_view_id,
            "status": "skipped_existing",
            "output_video": str(out_video),
            "run_info_json": str(run_info_path),
        }

    total_frames = int(row["frames"]) if max_frames is None else min(int(row["frames"]), max_frames)
    fps = parse_fps(row["fps"])
    reader = cv2.VideoCapture(row["source_rgb"])
    if not reader.isOpened():
        raise RuntimeError(f"Could not open source video: {row['source_rgb']}")
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (infer_size, infer_size))
    if not writer.isOpened():
        reader.release()
        raise RuntimeError(f"Could not open output video writer: {out_video}")

    preview_index = min(max(preview_frame_index, 0), total_frames - 1)
    preview_source: Image.Image | None = None
    preview_generated: Image.Image | None = None
    preview_warped: Image.Image | None = None
    preview_disp: np.ndarray | None = None
    frames_rendered = 0

    try:
        for frame_index in range(total_frames):
            ok, frame_bgr = reader.read()
            if not ok:
                break
            frame_np = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if needs_hflip:
                frame_np = np.ascontiguousarray(frame_np[:, ::-1, :])
            source_pil = Image.fromarray(frame_np).convert("RGB")
            source_crop, _ = crop_and_resize_image(source_pil, infer_size)
            disparity = infer_dam2_disparity(dam2, source_crop, scale_factor=scale_factor, infer_size=infer_size)
            generated_pil, warped_pil = render_frame(model, fusion_model, source_crop, disparity, device)

            if needs_hflip:
                source_preview_pil = ImageOps.mirror(source_crop)
                generated_pil = ImageOps.mirror(generated_pil)
                warped_pil = ImageOps.mirror(warped_pil)
                disparity = np.ascontiguousarray(disparity[:, ::-1])
            else:
                source_preview_pil = source_crop

            writer.write(cv2.cvtColor(np.asarray(generated_pil), cv2.COLOR_RGB2BGR))
            if frame_index == preview_index:
                preview_source = source_preview_pil
                preview_generated = generated_pil
                preview_warped = warped_pil
                preview_disp = disparity
            frames_rendered += 1
    finally:
        reader.release()
        writer.release()

    if frames_rendered == 0:
        raise RuntimeError(f"No frames rendered for {sample_view_id}")
    if preview_source is not None:
        preview_source.save(out_dir / f"source_frame{preview_index:03d}.png")
    if preview_generated is not None:
        preview_generated.save(out_dir / f"generated_frame{preview_index:03d}.png")
    if preview_warped is not None:
        preview_warped.save(out_dir / f"warped_frame{preview_index:03d}.png")
    if preview_disp is not None:
        cv2.imwrite(str(out_dir / f"disp_dam2_frame{preview_index:03d}.png"), colorize_disparity(preview_disp))

    run_info = {
        "sample_view_id": sample_view_id,
        "sample_id": row["sample_id"],
        "source_view": row["source_view"],
        "target_view": target_view,
        "variant": "GenStereoMonocularDAM2Scale015",
        "geometry_source": "DepthAnythingV2 monocular depth, normalized per frame",
        "scale_factor": scale_factor,
        "timestamp_unix": time.time(),
        "host": socket.gethostname(),
        "device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "frames_rendered": frames_rendered,
        "fps": fps,
        "infer_size": infer_size,
        "output_video": str(out_video),
    }
    run_info_path.write_text(json.dumps(run_info, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "sample_view_id": sample_view_id,
        "status": "generated",
        "frames_rendered": frames_rendered,
        "output_video": str(out_video),
        "run_info_json": str(run_info_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GenStereo with monocular DAM2 depth on StereoGenBench uniform.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sample-view-id", action="append", help="Optional sample_view_id filter; accepts comma-separated values.")
    parser.add_argument("--source-view", action="append", choices=["left", "right"], help="Repeat to limit source views.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--infer-size", type=int, default=INFER_SIZE)
    parser.add_argument("--preview-frame-index", type=int, default=10)
    parser.add_argument("--scale-factor", type=float, default=0.15)
    parser.add_argument("--dam2-encoder", choices=sorted(DAM2_CONFIGS), default="vitl")
    parser.add_argument("--status-jsonl", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"Invalid shard_index={args.shard_index} for num_shards={args.num_shards}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(args.manifest)
    shard_rows, total_filtered = select_rows(
        rows=rows,
        sample_view_ids=parse_csv_values(args.sample_view_id),
        source_views=parse_csv_values(args.source_view),
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        limit=args.limit,
    )
    status_jsonl = args.status_jsonl or WORK_ROOT / "logs" / "genstereo_monocular" / f"status_shard_{args.shard_index:02d}.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("GenStereo monocular benchmark inference expects CUDA.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    dam2 = load_dam2(args.dam2_encoder, device)
    model, fusion_model = load_genstereo(device=device, checkpoint_dir=GENSTEREO_CHECKPOINTS)

    print(
        f"Selected {len(shard_rows)} rows for shard {args.shard_index}/{args.num_shards} "
        f"from {total_filtered} filtered manifest rows."
    )
    failures = 0
    for index, row in enumerate(shard_rows, start=1):
        print(f"[{index}/{len(shard_rows)}] {row['sample_view_id']} {row['source_view']}->{row['target_view']}", flush=True)
        try:
            payload = process_one(
                row=row,
                dam2=dam2,
                model=model,
                fusion_model=fusion_model,
                device=device,
                output_root=args.output_root,
                infer_size=args.infer_size,
                scale_factor=args.scale_factor,
                max_frames=args.max_frames,
                preview_frame_index=args.preview_frame_index,
                skip_existing=args.skip_existing,
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            payload = {
                "sample_view_id": row["sample_view_id"],
                "status": "failed",
                "source_view": row["source_view"],
                "target_view": row["target_view"],
                "error": repr(exc),
            }
            if args.fail_fast:
                append_jsonl(status_jsonl, payload)
                raise
        payload["timestamp_unix"] = time.time()
        append_jsonl(status_jsonl, payload)

    print(f"Status log: {status_jsonl}")
    if failures:
        raise SystemExit(f"{failures} rows failed")


if __name__ == "__main__":
    main()
