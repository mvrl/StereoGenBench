#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import toml

REPO = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/"
    "OpenSourceStereoModels/repos/StereoPilot"
)
WORK_ROOT = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/StereoPilot"
)
DEFAULT_MANIFEST = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
)
DEFAULT_CONFIG = WORK_ROOT / "configs" / "stereopilot_local.toml"
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions" / "StereoPilot"
DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float8": torch.float8_e4m3fn,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StereoPilot on StereoGenBench uniform left videos.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--status-jsonl", type=Path, default=WORK_ROOT / "logs" / "stereopilot" / "status.jsonl")
    parser.add_argument("--sample-view-ids", nargs="*", default=None)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--target-width", type=int, default=832)
    parser.add_argument("--target-height", type=int, default=480)
    parser.add_argument("--target-fps", type=float, default=16.0)
    parser.add_argument("--frame-num", type=int, default=81)
    parser.add_argument("--prompt", default="a stereo video")
    parser.add_argument("--domain-label", type=int, default=0, help="0=parallel/stereo4d, 1=converged/3dmovie.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-inference", action="store_true", help="Only write normalized inputs for preflight.")
    parser.add_argument("--write-sbs", action="store_true")
    return parser.parse_args()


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


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def fit_resize_bgr(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = max(target_width / width, target_height / height)
    resized_width = max(target_width, int(round(width * scale)))
    resized_height = max(target_height, int(round(height * scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    x0 = max((resized_width - target_width) // 2, 0)
    y0 = max((resized_height - target_height) // 2, 0)
    return resized[y0 : y0 + target_height, x0 : x0 + target_width].copy()


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {path}")
    return writer


def normalize_video(row: dict[str, str], out_dir: Path, args: argparse.Namespace) -> tuple[Path, int]:
    input_dir = out_dir / "input"
    video_path = input_dir / f"{row['sample_view_id']}.mp4"
    prompt_path = video_path.with_suffix(".txt")
    if args.skip_existing and video_path.exists() and prompt_path.exists():
        frames = count_video_frames(video_path)
        if frames == args.frame_num:
            return video_path, frames

    reader = cv2.VideoCapture(row["source_rgb"])
    if not reader.isOpened():
        raise RuntimeError(f"Could not open source video: {row['source_rgb']}")
    writer = open_writer(video_path, args.target_fps, (args.target_width, args.target_height))
    frames_written = 0
    last_frame = None
    try:
        while frames_written < args.frame_num:
            ok, frame = reader.read()
            if not ok:
                if last_frame is None:
                    break
                frame = last_frame.copy()
            frame = fit_resize_bgr(frame, args.target_width, args.target_height)
            writer.write(frame)
            last_frame = frame
            frames_written += 1
    finally:
        reader.release()
        writer.release()

    if frames_written != args.frame_num:
        raise RuntimeError(f"Expected {args.frame_num} frames, wrote {frames_written}: {video_path}")
    prompt_path.write_text(args.prompt.strip() + "\n", encoding="utf-8")
    return video_path, frames_written


def count_video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
    }
    cap.release()
    return info


def load_config(path: Path) -> dict:
    config = json.loads(json.dumps(toml.load(path)))
    model_config = config["model"]
    model_config["dtype"] = DTYPE_MAP[model_config["dtype"]]
    if "transformer_dtype" in model_config:
        model_config["transformer_dtype"] = DTYPE_MAP[model_config["transformer_dtype"]]
    return config


def run_model(input_video: Path, out_dir: Path, args: argparse.Namespace) -> Path:
    sys.path.insert(0, str(REPO))
    from models import StereoPilot
    from utils.common import cache_video

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_output = raw_dir / input_video.name
    if args.skip_existing and raw_output.exists():
        return raw_output

    config = load_config(args.config)
    prompt = input_video.with_suffix(".txt").read_text(encoding="utf-8").splitlines()[0].strip()
    print(
        f"[stereopilot] input={input_video} output={raw_output} "
        f"device={args.device} domain_label={args.domain_label} seed={args.seed}",
        flush=True,
    )
    model = StereoPilot.StereoPilotPipeline(config)
    model.load_diffusion_model()
    model.register_custom_op()
    model.transformer.eval()
    torch.set_grad_enabled(False)
    model.transformer.to(args.device)
    model.vae.model.to(args.device)
    model.vae.mean = model.vae.mean.to(args.device)
    model.vae.std = model.vae.std.to(args.device)
    model.text_encoder.model.to(args.device)

    video = model.sample(
        prompt=prompt,
        video_condition=str(input_video),
        size=(args.target_width, args.target_height),
        frame_num=args.frame_num,
        shift=5.0,
        sample_solver="unipc",
        sampling_steps=30,
        guide_scale=5.0,
        n_prompt="",
        seed=args.seed,
        domain_label=args.domain_label,
    )
    saved = cache_video(
        tensor=video[None],
        save_file=str(raw_output),
        fps=args.target_fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    if saved is None or not raw_output.exists():
        raise RuntimeError(f"StereoPilot did not write output: {raw_output}")
    return raw_output


def create_sbs(left_path: Path, right_path: Path, output_path: Path) -> int:
    left = cv2.VideoCapture(str(left_path))
    right = cv2.VideoCapture(str(right_path))
    if not left.isOpened() or not right.isOpened():
        raise RuntimeError(f"Could not open left/right for SBS: {left_path}, {right_path}")
    width = int(left.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(left.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(left.get(cv2.CAP_PROP_FPS) or 16.0)
    writer = open_writer(output_path, fps, (width * 2, height))
    count = 0
    try:
        while True:
            ok_l, frame_l = left.read()
            ok_r, frame_r = right.read()
            if not ok_l or not ok_r:
                break
            frame_r = cv2.resize(frame_r, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(np.concatenate([frame_l, frame_r], axis=1))
            count += 1
    finally:
        left.release()
        right.release()
        writer.release()
    return count


def process_one(row: dict[str, str], args: argparse.Namespace) -> dict:
    sample_view_id = row["sample_view_id"]
    out_dir = args.output_root / sample_view_id
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    generated_path = out_dir / f"generated_{row['target_view']}.mp4"
    if args.skip_existing and generated_path.exists():
        info = video_info(generated_path)
        if info["frames"] == args.frame_num:
            return {
                "sample_view_id": sample_view_id,
                "status": "skipped_existing",
                "model": "StereoPilot",
                "output_video": str(generated_path),
                "output_info": info,
            }

    normalized_input, frames = normalize_video(row, out_dir, args)
    payload = {
        "sample_view_id": sample_view_id,
        "status": "prepared",
        "model": "StereoPilot",
        "source_view": row["source_view"],
        "target_view": row["target_view"],
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "normalized_input": str(normalized_input),
        "prompt": args.prompt,
        "domain_label": args.domain_label,
        "seed": args.seed,
        "frames_prepared": frames,
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    if not args.skip_inference:
        raw_output = run_model(normalized_input, out_dir, args)
        shutil.copy2(raw_output, generated_path)
        output_info = video_info(generated_path)
        payload.update(
            {
                "status": "ok",
                "raw_output_video": str(raw_output),
                "output_video": str(generated_path),
                "output_info": output_info,
            }
        )
        if args.write_sbs:
            sbs_path = out_dir / f"{sample_view_id}_sbs.mp4"
            payload["sbs_frames"] = create_sbs(normalized_input, generated_path, sbs_path)
            payload["sbs_video"] = str(sbs_path)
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
        f"Selected {len(selected)} rows from {total_filtered} matching rows; manifest={args.manifest}",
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
