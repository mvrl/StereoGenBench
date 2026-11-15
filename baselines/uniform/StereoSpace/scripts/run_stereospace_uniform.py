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
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf
from PIL import Image
from torch.amp import autocast

STEREOSPACE_REPO = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/"
    "OpenSourceStereoModels/repos/stereospace"
)
WORK_ROOT = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/StereoSpace"
)
DEFAULT_MANIFEST = (
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
)
DEFAULT_CONFIG = WORK_ROOT / "configs" / "stereospace_local.yaml"
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions" / "StereoSpace"

sys.path.insert(0, str(STEREOSPACE_REPO))
import inference as stereospace_inference  # noqa: E402


def fetch_state_dict_local_first(model_path: str, weight_name: str, subfolder: str | None = None):
    root = Path(model_path)
    if root.exists():
        weight_path = root / weight_name if subfolder is None else root / subfolder / weight_name
        if not weight_path.exists():
            raise FileNotFoundError(f"Missing local StereoSpace weight: {weight_path}")
        return torch.load(weight_path, map_location="cpu", weights_only=True)

    from huggingface_hub import hf_hub_download

    file_path = hf_hub_download(model_path, weight_name, subfolder=subfolder)
    return torch.load(file_path, map_location="cpu", weights_only=True)


def parse_fps(value: str) -> float:
    if "/" in value:
        num, den = value.split("/", 1)
        return float(num) / float(den)
    return float(value)


def camera_intrinsics(row: dict[str, str]) -> torch.Tensor:
    fx = float(row["fx_px"])
    width = float(row["width"])
    height = float(row["height"])
    return torch.tensor(
        [[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )


def process_frame(
    frame_rgb: np.ndarray,
    src_intrinsics: torch.Tensor,
    tgt_intrinsics: torch.Tensor,
    crop_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Image.Image]:
    src_img = Image.fromarray(frame_rgb).convert("RGB")
    w, h = src_img.size

    scale = crop_size / min(w, h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    src_resized = src_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    top = (new_h - crop_size) // 2
    left = (new_w - crop_size) // 2

    def adjust_intrinsics(k: torch.Tensor) -> torch.Tensor:
        out = k.clone().float()
        out[0, 0] *= scale
        out[1, 1] *= scale
        out[0, 2] *= scale
        out[1, 2] *= scale
        out[0, 2] -= left
        out[1, 2] -= top
        return out.unsqueeze(0).to(device)

    src_crop = TF.crop(src_resized, top, left, crop_size, crop_size)
    transform_pixels = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    )
    src = transform_pixels(src_crop).to(dtype=torch.float16, device=device).unsqueeze(0)
    return src, adjust_intrinsics(src_intrinsics), adjust_intrinsics(tgt_intrinsics), src_crop


def valid_video(path: Path, expected_frames: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frames >= expected_frames


def run_scene(
    row: dict[str, str],
    model,
    config,
    device: str,
    output_root: Path,
    max_frames: int | None,
    preview_frame_index: int,
    skip_existing: bool,
) -> dict:
    sample_view_id = row["sample_view_id"]
    out_dir = output_root / sample_view_id
    out_dir.mkdir(parents=True, exist_ok=True)
    target_view = row["target_view"]
    out_video = out_dir / f"generated_{target_view}.mp4"
    run_info_path = out_dir / "run_info.json"
    expected_frames = int(row["frames"])
    if max_frames is not None:
        expected_frames = min(expected_frames, max_frames)
    if skip_existing and valid_video(out_video, expected_frames) and run_info_path.exists():
        return {"sample_view_id": sample_view_id, "status": "skipped_existing"}

    cap = cv2.VideoCapture(row["source_rgb"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {row['source_rgb']}")

    fps = parse_fps(row["fps"])
    infer_size = int(config.data.train_width)
    tmp_video = out_dir / f".generated_{target_view}.tmp.mp4"
    writer = cv2.VideoWriter(
        str(tmp_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (infer_size, infer_size),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output writer: {tmp_video}")

    src_k = camera_intrinsics(row)
    tgt_k = src_k.clone()
    baseline = torch.full(
        (1, 1),
        float(row["baseline_m"]),
        device=device,
        dtype=torch.float32,
    )
    total_frames = expected_frames
    preview_index = min(max(preview_frame_index, 0), total_frames - 1)
    preview_source = None
    preview_generated = None
    frames_rendered = 0
    started = time.time()

    try:
        for frame_index in range(total_frames):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            src, intr_src, intr_tgt, src_crop = process_frame(
                frame_rgb,
                src_k,
                tgt_k,
                crop_size=infer_size,
                device=device,
            )
            with torch.no_grad(), autocast(device):
                generated = model.perform_nvs(
                    src,
                    baseline,
                    intrinsics=intr_src,
                    intrinsics_tgt=intr_tgt,
                )
            generated_pil = TF.to_pil_image(generated[0].detach().float().cpu())
            writer.write(cv2.cvtColor(np.array(generated_pil), cv2.COLOR_RGB2BGR))

            if frame_index == preview_index:
                preview_source = src_crop
                preview_generated = generated_pil
            frames_rendered += 1
    finally:
        cap.release()
        writer.release()

    if frames_rendered == 0:
        if tmp_video.exists():
            tmp_video.unlink()
        raise RuntimeError(f"No frames rendered for {sample_view_id}")

    tmp_video.replace(out_video)
    if preview_source is not None:
        preview_source.save(out_dir / f"source_frame{preview_index:03d}.png")
    if preview_generated is not None:
        preview_generated.save(out_dir / f"generated_frame{preview_index:03d}.png")

    run_info = {
        "model": "StereoSpace",
        "sample_view_id": sample_view_id,
        "source_view": row["source_view"],
        "target_view": row["target_view"],
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "baseline_m": float(row["baseline_m"]),
        "fx_px": float(row["fx_px"]),
        "frames_rendered": frames_rendered,
        "fps": fps,
        "infer_size": infer_size,
        "num_inference_steps": int(config.num_inference_steps),
        "weight_dtype": str(config.weight_dtype),
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "elapsed_seconds": time.time() - started,
        "output_video": str(out_video),
    }
    run_info_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return {"sample_view_id": sample_view_id, "status": "ok", **run_info}


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StereoSpace on StereoGenBench uniform videos.")
    parser.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--preview-frame-index", type=int, default=19)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--status-jsonl", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("StereoSpace benchmark inference expects CUDA.")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    stereospace_inference.StereoSpace.fetch_state_dict = staticmethod(fetch_state_dict_local_first)

    config = OmegaConf.load(args.config)
    device = stereospace_inference.DEVICE
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.status_jsonl:
        args.status_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        row
        for idx, row in enumerate(load_manifest(args.manifest))
        if row["source_view"] == args.source_view and idx % args.num_shards == args.shard_index
    ]
    if args.max_scenes is not None:
        rows = rows[: args.max_scenes]

    model = stereospace_inference.StereoSpace(config, device)

    failures = 0
    for row in rows:
        try:
            result = run_scene(
                row,
                model=model,
                config=config,
                device=device,
                output_root=args.output_root,
                max_frames=args.max_frames,
                preview_frame_index=args.preview_frame_index,
                skip_existing=args.skip_existing,
            )
        except Exception as exc:
            failures += 1
            result = {
                "sample_view_id": row.get("sample_view_id"),
                "status": "error",
                "error": repr(exc),
            }
        result["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        print(json.dumps(result), flush=True)
        if args.status_jsonl:
            with args.status_jsonl.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result) + "\n")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
