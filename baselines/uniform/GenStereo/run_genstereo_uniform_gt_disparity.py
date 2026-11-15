#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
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
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions" / "GenStereo"
GENSTEREO_REPO = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/MetricSVG/GenStereo/GenStereo"
)
GENSTEREO_CHECKPOINTS = GENSTEREO_REPO / "checkpoints"
INFER_SIZE = 768

sys.path.insert(0, str(GENSTEREO_REPO))
from genstereo import AdaptiveFusionLayer, GenStereo  # noqa: E402


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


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


def parse_fps(text: str) -> float:
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        return float(numerator) / float(denominator)
    return float(text)


def center_square_crop_box(width: int, height: int) -> tuple[int, int, int, int]:
    if width < height:
        crop = width
        left = 0
        top = (height - crop) // 2
    else:
        crop = height
        left = (width - crop) // 2
        top = 0
    return left, top, left + crop, top + crop


def crop_and_resize_image(image: Image.Image, size: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    crop_box = center_square_crop_box(*image.size)
    return image.crop(crop_box).resize((size, size), Image.BILINEAR), crop_box


def crop_and_resize_disparity(disp: np.ndarray, crop_box: tuple[int, int, int, int], size: int) -> np.ndarray:
    left, top, right, bottom = crop_box
    disp_crop = disp[top:bottom, left:right]
    scale_x = float(size) / float(disp_crop.shape[1])
    disp_resized = cv2.resize(disp_crop, (size, size), interpolation=cv2.INTER_NEAREST) * scale_x
    disp_resized = np.nan_to_num(disp_resized, nan=0.0, posinf=0.0, neginf=0.0)
    disp_resized[disp_resized < 0] = 0
    return disp_resized.astype(np.float32)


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


def morph_open(mask_tensor: torch.Tensor, kernel_size: int = 7) -> torch.Tensor:
    mask_np = mask_tensor.squeeze().detach().cpu().numpy().astype(np.uint8)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    cleaned = cv2.morphologyEx(mask_np, cv2.MORPH_OPEN, kernel)
    return torch.tensor(cleaned, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def load_genstereo(device: str, checkpoint_dir: Path) -> tuple[GenStereo, AdaptiveFusionLayer]:
    cfg = {
        "pretrained_model_path": str(checkpoint_dir),
        "checkpoint_name": "genstereo-v2.1",
        "half_precision_weights": device.startswith("cuda"),
    }
    model = GenStereo(cfg=cfg, device=device, sd_version="v2.1")
    fusion = AdaptiveFusionLayer()
    fusion_ckpt = checkpoint_dir / "genstereo-v2.1" / "fusion_layer.pth"
    fusion.load_state_dict(torch.load(fusion_ckpt, map_location="cpu"))
    fusion = fusion.to(device).eval()
    return model, fusion


def render_frame(
    model: GenStereo,
    fusion_model: AdaptiveFusionLayer,
    source_image: Image.Image,
    disparity_tensor: torch.Tensor,
    device: str,
) -> tuple[Image.Image, Image.Image]:
    with torch.no_grad():
        renders = model(src_image=source_image, src_disparity=disparity_tensor.to(device), ratio=None)
        warped = (renders["warped"] + 1) / 2
        mask = morph_open(renders["mask"]).to(device)
        fused = fusion_model(renders["synthesized"].float(), warped.float(), mask.float())
    return to_pil_image(fused[0].detach().cpu()), to_pil_image(warped[0].detach().cpu())


def select_rows(
    rows: list[dict[str, str]],
    sample_view_ids: set[str] | None,
    source_views: set[str] | None,
    num_shards: int,
    shard_index: int,
    limit: int | None,
) -> tuple[list[dict[str, str]], int]:
    filtered = []
    for row in sorted(rows, key=lambda item: item["sample_view_id"]):
        if sample_view_ids and row["sample_view_id"] not in sample_view_ids:
            continue
        if source_views and row["source_view"] not in source_views:
            continue
        filtered.append(row)
    sharded = [row for idx, row in enumerate(filtered) if idx % num_shards == shard_index]
    if limit is not None:
        sharded = sharded[:limit]
    return sharded, len(filtered)


def load_disparity_video(path: Path) -> np.ndarray:
    with np.load(path) as handle:
        key = "disp_gt" if "disp_gt" in handle.files else handle.files[0]
        disparity = handle[key].astype(np.float32)
    if disparity.ndim != 3:
        raise ValueError(f"Expected T x H x W disparity array in {path}, got {disparity.shape}")
    return disparity


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def process_one(
    row: dict[str, str],
    model: GenStereo,
    fusion_model: AdaptiveFusionLayer,
    device: str,
    output_root: Path,
    infer_size: int,
    max_frames: int | None,
    preview_frame_index: int,
    skip_existing: bool,
) -> dict:
    sample_view_id = row["sample_view_id"]
    source_view = row["source_view"]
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

    disparity_frames = load_disparity_video(Path(row["gt_disparity_npz"]))
    total_frames = disparity_frames.shape[0] if max_frames is None else min(disparity_frames.shape[0], max_frames)
    fps = parse_fps(row["fps"])
    reader = cv2.VideoCapture(row["source_rgb"])
    if not reader.isOpened():
        raise RuntimeError(f"Could not open source video: {row['source_rgb']}")
    writer = cv2.VideoWriter(
        str(out_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (infer_size, infer_size),
    )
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
            disp_frame = disparity_frames[frame_index]
            if needs_hflip:
                frame_np = np.ascontiguousarray(frame_np[:, ::-1, :])
                disp_frame = np.ascontiguousarray(disp_frame[:, ::-1])

            source_pil = Image.fromarray(frame_np).convert("RGB")
            source_crop, crop_box = crop_and_resize_image(source_pil, infer_size)
            disparity_768 = crop_and_resize_disparity(disp_frame, crop_box, infer_size)
            disparity_tensor = torch.from_numpy(disparity_768).unsqueeze(0).unsqueeze(0).to(device)
            generated_pil, warped_pil = render_frame(model, fusion_model, source_crop, disparity_tensor, device)

            if needs_hflip:
                source_preview_pil = ImageOps.mirror(source_crop)
                generated_pil = ImageOps.mirror(generated_pil)
                warped_pil = ImageOps.mirror(warped_pil)
                disparity_768 = np.ascontiguousarray(disparity_768[:, ::-1])
            else:
                source_preview_pil = source_crop

            writer.write(cv2.cvtColor(np.array(generated_pil), cv2.COLOR_RGB2BGR))

            if frame_index == preview_index:
                preview_source = source_preview_pil
                preview_generated = generated_pil
                preview_warped = warped_pil
                preview_disp = disparity_768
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
        cv2.imwrite(str(out_dir / f"disp_frame{preview_index:03d}.png"), colorize_disparity(preview_disp))

    run_info = {
        "sample_view_id": sample_view_id,
        "sample_id": row["sample_id"],
        "source_view": source_view,
        "target_view": target_view,
        "needs_hflip_for_genstereo": needs_hflip,
        "timestamp_unix": time.time(),
        "host": socket.gethostname(),
        "device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "gt_disparity_npz": row["gt_disparity_npz"],
        "frames_rendered": frames_rendered,
        "fps": fps,
        "infer_size": infer_size,
        "output_video": str(out_video),
    }
    run_info_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return {
        "sample_view_id": sample_view_id,
        "status": "generated",
        "source_view": source_view,
        "target_view": target_view,
        "frames_rendered": frames_rendered,
        "output_video": str(out_video),
        "run_info_json": str(run_info_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GenStereo on StereoGenBench_uniform with GT disparity.")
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
    parser.add_argument("--status-jsonl", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"Invalid shard_index={args.shard_index} for num_shards={args.num_shards}")

    rows = load_manifest(args.manifest)
    sample_view_ids = parse_csv_values(args.sample_view_id)
    source_views = parse_csv_values(args.source_view)
    shard_rows, total_filtered = select_rows(
        rows=rows,
        sample_view_ids=sample_view_ids,
        source_views=source_views,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        limit=args.limit,
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    status_jsonl = args.status_jsonl or WORK_ROOT / "logs" / "genstereo" / f"status_shard_{args.shard_index:02d}.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("GenStereo benchmark inference expects CUDA.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    model, fusion_model = load_genstereo(device=device, checkpoint_dir=GENSTEREO_CHECKPOINTS)

    print(
        f"Selected {len(shard_rows)} rows for shard {args.shard_index}/{args.num_shards} "
        f"from {total_filtered} filtered manifest rows."
    )
    failures = 0
    for index, row in enumerate(shard_rows, start=1):
        print(
            f"[{index}/{len(shard_rows)}] {row['sample_view_id']} "
            f"{row['source_view']}->{row['target_view']}"
        )
        try:
            payload = process_one(
                row=row,
                model=model,
                fusion_model=fusion_model,
                device=device,
                output_root=args.output_root,
                infer_size=args.infer_size,
                max_frames=args.max_frames,
                preview_frame_index=args.preview_frame_index,
                skip_existing=args.skip_existing,
            )
        except Exception as exc:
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
