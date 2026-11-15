#!/usr/bin/env python3
"""Run StereoDiffusion img2stereo with benchmark GT disparity injection."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
DEFAULT_MANIFEST = ROOT / "benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
DEFAULT_REPO = ROOT / "projects/Ice_temp/OpenSourceStereoModels/repos/StereoDiffusion"
DEFAULT_DPT = ROOT / "projects/Ice_temp/OpenSourceStereoModels/weights/stereodiffusion/midas_models/dpt_hybrid-midas-501f0c75.pt"
DEFAULT_OUT = ROOT / "benchmark_model_evaluation/image_models/uniform/StereoDiffusion/predictions/StereoDiffusionOracleDisparity"
DEFAULT_WORK = ROOT / "benchmark_model_evaluation/image_models/uniform/StereoDiffusion/work/StereoDiffusionOracleDisparity"
DEFAULT_LOG = ROOT / "benchmark_model_evaluation/image_models/uniform/StereoDiffusion/logs/stereodiffusion/status_oracle_disparity.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--repo", default=str(DEFAULT_REPO))
    p.add_argument("--depthmodel-path", default=str(DEFAULT_DPT))
    p.add_argument("--output-root", default=str(DEFAULT_OUT))
    p.add_argument("--work-root", default=str(DEFAULT_WORK))
    p.add_argument("--status-jsonl", default=str(DEFAULT_LOG))
    p.add_argument("--sample-id", action="append", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--direction", default="uni", choices=["uni", "bi"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", default="")
    p.add_argument("--deblur", action="store_true")
    p.add_argument("--overwrite-work", action="store_true")
    p.add_argument("--no-oracle-disparity", action="store_true")
    return p.parse_args()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return [row for row in csv.DictReader(f) if row.get("source_view", "left") == "left"]


def filter_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [r for r in rows if r["sample_view_id"] in wanted or r["sample_id"] in wanted]
    rows = [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def import_img2stereo(repo: Path):
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location("stereodiffusion_img2stereo", repo / "img2stereo.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load img2stereo.py spec")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_frames(video_path: str, frame_dir: Path, max_frames: int | None) -> int:
    frame_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and count >= max_frames:
            break
        cv2.imwrite(str(frame_dir / f"frame_{count:06d}.png"), frame)
        count += 1
    cap.release()
    if count == 0:
        raise RuntimeError(f"no frames extracted from {video_path}")
    return count


def encode_video(frame_dir: Path, output_path: Path, fps: float) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        f"{fps}",
        "-i",
        str(frame_dir / "frame_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def parse_fps(value: str) -> float:
    return float(Fraction(str(value)))


def process_sample(row: dict[str, str], args: argparse.Namespace, img2_module: Any) -> None:
    sample_id = row["sample_view_id"]
    pred_dir = Path(args.output_root) / sample_id
    out_mp4 = pred_dir / "generated_right.mp4"
    if args.skip_existing and out_mp4.exists():
        append_jsonl(Path(args.status_jsonl), {"sample_view_id": sample_id, "status": "skipped_existing", "output": str(out_mp4)})
        return

    started = time.time()
    record: dict[str, Any] = {
        "sample_view_id": sample_id,
        "benchmark_tier": "G0_target_geometry" if not args.no_oracle_disparity else "G0_monocular",
        "metric_validity": "target_view_aligned" if not args.no_oracle_disparity else "unaligned_diagnostic",
        "geometry_source": "benchmark_gt_disparity" if not args.no_oracle_disparity else "StereoDiffusion DPT monocular depth",
        "source_rgb": row["source_rgb"],
        "gt_disparity_npz": row["gt_disparity_npz"] if not args.no_oracle_disparity else None,
        "prompt": args.prompt,
        "temporal_policy": "per_frame_independent",
    }
    try:
        pred_dir.mkdir(parents=True, exist_ok=True)
        work_sample = Path(args.work_root) / sample_id
        if args.overwrite_work and work_sample.exists():
            shutil.rmtree(work_sample)
        frame_dir = work_sample / "left_frames"
        right_dir = work_sample / "right_frames_native"
        pair_dir = work_sample / "pairs_512"
        final_dir = work_sample / "right_frames_final"
        for d in [right_dir, pair_dir, final_dir]:
            d.mkdir(parents=True, exist_ok=True)
        n_frames = extract_frames(row["source_rgb"], frame_dir, args.max_frames)

        sd_args = SimpleNamespace(
            depthmodel_path=args.depthmodel_path,
            deblur=args.deblur,
            scale_factor=9.0,
            direction=args.direction,
            oracle_disparity_path=None if args.no_oracle_disparity else row["gt_disparity_npz"],
            oracle_frame_index=0,
            prompt=args.prompt,
            seed=args.seed,
            img_path="",
        )

        width = int(row["width"])
        height = int(row["height"])
        for frame_idx in range(n_frames):
            left_path = frame_dir / f"frame_{frame_idx:06d}.png"
            sd_args.img_path = str(left_path)
            sd_args.oracle_frame_index = frame_idx
            image = img2_module.load_512(str(left_path))
            out_image, image_pair = img2_module.run_inv_sd(image, sd_args)
            Image.fromarray(image_pair).save(pair_dir / f"pair_{frame_idx:06d}.png")
            right = np.asarray(out_image[1])
            right = cv2.resize(right, (width, height), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(final_dir / f"frame_{frame_idx:06d}.png"), right[:, :, ::-1])

        encode_video(final_dir, out_mp4, parse_fps(row["fps"]))
        run_info = {
            **record,
            "status": "ok",
            "output": str(out_mp4),
            "frames_written": n_frames,
            "model_repo": args.repo,
            "depthmodel_path": args.depthmodel_path,
            "sd_backbone": "CompVis/stable-diffusion-v1-4",
            "oracle_disparity": not args.no_oracle_disparity,
            "output_resolution": [width, height],
            "model_working_resolution": [512, 512],
            "resize_mode": "center_crop_to_square_then_512_for_model_then_bicubic_to_native",
            "seed_per_frame": args.seed,
            "elapsed_sec": time.time() - started,
        }
        (pred_dir / "run_info.json").write_text(json.dumps(run_info, indent=2, sort_keys=True), encoding="utf-8")
        append_jsonl(Path(args.status_jsonl), run_info)
    except Exception as exc:
        record.update({"status": "error", "error": repr(exc), "elapsed_sec": time.time() - started})
        append_jsonl(Path(args.status_jsonl), record)
        raise


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / "projects/Ice_temp/OpenSourceStereoModels/hf_home"))
    rows = filter_rows(load_rows(Path(args.manifest)), args)
    img2_module = import_img2stereo(Path(args.repo))
    for row in rows:
        process_sample(row, args, img2_module)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
