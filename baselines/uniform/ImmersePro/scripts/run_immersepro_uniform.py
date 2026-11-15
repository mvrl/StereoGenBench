#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision


WORK_ROOT = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/ImmersePro"
)
DEFAULT_MANIFEST = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
)
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions" / "ImmerseProOfficial"
DEFAULT_REPO = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/repos/ImmersePro"
)
DEFAULT_CONFIG = DEFAULT_REPO / "configs" / "inference.json"
DEFAULT_WEIGHTS = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/"
    "weights/immersepro/hf/immersepro_model_inference"
)


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def parse_fps(value: str) -> float:
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        return float(numerator) / float(denominator)
    return float(value)


def fps_for_ffmpeg(value: str) -> str:
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        return f"{int(float(numerator))}/{int(float(denominator))}"
    parsed = float(value)
    return str(int(parsed)) if parsed.is_integer() else str(parsed)


def select_rows(
    rows: list[dict[str, str]],
    source_view: str,
    num_shards: int,
    shard_index: int,
    limit: int | None,
) -> tuple[list[dict[str, str]], int]:
    filtered = [
        row
        for row in sorted(rows, key=lambda item: item["sample_view_id"])
        if row["source_view"] == source_view
    ]
    sharded = [row for index, row in enumerate(filtered) if index % num_shards == shard_index]
    if limit is not None:
        sharded = sharded[:limit]
    return sharded, len(filtered)


def valid_video(path: Path, expected_frames: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frames >= expected_frames


def load_immersepro(repo: Path, config_path: Path, weights: Path):
    sys.path.insert(0, str(repo))
    import core.inference  # noqa: WPS433

    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["save_dir"] = str(weights)
    config["device"] = torch.device("cuda:0")
    evaluator = core.inference.Evaluator(config, output_dir=str(DEFAULT_OUTPUT_ROOT), output_index=2)
    return evaluator, config


def write_h264_video(frames_rgb: np.ndarray, out_video: Path, fps_text: str) -> None:
    out_video.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = out_video.with_name(f".{out_video.name}.tmp.mp4")
    tmp_dir = Path(tempfile.mkdtemp(prefix="immersepro_frames_", dir=str(out_video.parent)))
    try:
        for index, frame in enumerate(frames_rgb):
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame_path = tmp_dir / f"frame_{index:06d}.png"
            if not cv2.imwrite(str(frame_path), frame_bgr):
                raise RuntimeError(f"Failed to write temporary frame: {frame_path}")
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            fps_for_ffmpeg(fps_text),
            "-i",
            str(tmp_dir / "frame_%06d.png"),
            "-frames:v",
            str(len(frames_rgb)),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(tmp_video),
        ]
        subprocess.run(command, check=True)
        tmp_video.replace(out_video)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def process_one(
    row: dict[str, str],
    evaluator,
    config: dict,
    output_root: Path,
    max_frames: int | None,
    frames_per_window: int,
    preview_frame_index: int,
    skip_existing: bool,
    repo: Path,
    config_path: Path,
    weights: Path,
) -> dict:
    sample_view_id = row["sample_view_id"]
    out_dir = output_root / sample_view_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"generated_{row['target_view']}.mp4"
    run_info_path = out_dir / "run_info.json"
    expected_frames = int(row["frames"])
    if max_frames is not None:
        expected_frames = min(expected_frames, max_frames)
    if skip_existing and valid_video(out_video, expected_frames) and run_info_path.exists():
        return {
            "sample_view_id": sample_view_id,
            "status": "skipped_existing",
            "output_video": str(out_video),
        }

    started = time.time()
    frames, _, info = torchvision.io.read_video(row["source_rgb"], pts_unit="sec")
    if max_frames is not None:
        frames = frames[:max_frames]
    if frames.numel() == 0:
        raise RuntimeError(f"No frames read from {row['source_rgb']}")

    original_size = [int(frames.shape[2]), int(frames.shape[1])]
    fps = float(info.get("video_fps") or parse_fps(row["fps"]))
    frames_model = frames.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
    frames_model = F.interpolate(frames_model, (384, 384), mode="bicubic", align_corners=False)

    output_windows = []
    with torch.no_grad():
        for start in range(0, frames_model.shape[0], frames_per_window):
            end = min(start + frames_per_window, frames_model.shape[0])
            out_window = evaluator.run_inference(frames_model[start:end][None])
            output_windows.extend(out_window)
            torch.cuda.empty_cache()
    out = torch.stack(output_windows).permute(0, 3, 1, 2)
    f_right = out[..., 5:-5]
    f_right = F.interpolate(
        f_right,
        (int(row["height"]), int(row["width"])),
        mode="bicubic",
        align_corners=False,
    ).clip(0, 1)
    frames_out = (
        f_right.permute(0, 2, 3, 1).detach().cpu().numpy() * 255.0
    ).round().clip(0, 255).astype(np.uint8)
    write_h264_video(frames_out, out_video, row["fps"])

    preview_index = min(max(preview_frame_index, 0), len(frames_out) - 1)
    cv2.imwrite(
        str(out_dir / f"generated_frame{preview_index:03d}.png"),
        cv2.cvtColor(frames_out[preview_index], cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(out_dir / f"source_frame{preview_index:03d}.png"),
        cv2.cvtColor(frames[preview_index].numpy(), cv2.COLOR_RGB2BGR),
    )

    run_info = {
        "model": "ImmersePro",
        "variant": "monocular_official_full_video",
        "benchmark_tier": "G2_unaligned_monocular",
        "metric_validity": "unaligned_diagnostic",
        "geometry_source": "model_implicit_monocular",
        "target_rgb_usage": "metrics_only_not_inference",
        "sample_view_id": sample_view_id,
        "sample_id": row["sample_id"],
        "source_view": row["source_view"],
        "target_view": row["target_view"],
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "baseline_m": float(row["baseline_m"]),
        "fx_px": float(row["fx_px"]),
        "source_resolution": original_size,
        "model_working_resolution": [384, 384],
        "resize_mode": "stretch_to_384x384_then_crop_5_columns_each_side_then_bicubic_to_source_resolution",
        "resize_interpolation": "torch_bicubic_align_corners_false",
        "temporal_policy": f"chunked_windows_{frames_per_window}_frames_no_overlap",
        "frames_per_window": int(frames_per_window),
        "output_resolution": [int(row["width"]), int(row["height"])],
        "frames_rendered": int(len(frames_out)),
        "fps": fps,
        "repo": str(repo),
        "config": str(config_path),
        "weights": str(weights),
        "interp_mode": config["model"].get("interp_mode"),
        "output_index": 2,
        "output_video": str(out_video),
        "output_codec": "libx264 crf18 yuv420p",
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "elapsed_seconds": time.time() - started,
        "timestamp_unix": time.time(),
    }
    run_info_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return {
        "sample_view_id": sample_view_id,
        "status": "generated",
        "output_video": str(out_video),
        "run_info_json": str(run_info_path),
        "frames_rendered": int(len(frames_out)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ImmersePro on StereoGenBench uniform videos.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source-view", choices=["left"], default="left")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--frames-per-window", type=int, default=16)
    parser.add_argument("--preview-frame-index", type=int, default=40)
    parser.add_argument("--status-jsonl", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    args.manifest = args.manifest.resolve()
    args.output_root = args.output_root.resolve()
    args.repo = args.repo.resolve()
    args.config = args.config.resolve()
    args.weights = args.weights.resolve()
    if args.status_jsonl is not None:
        args.status_jsonl = args.status_jsonl.resolve()

    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"Invalid shard index {args.shard_index} for {args.num_shards} shards")
    if args.frames_per_window < 1:
        raise ValueError("--frames-per-window must be >= 1")
    if not torch.cuda.is_available():
        raise RuntimeError("ImmersePro benchmark inference expects CUDA.")
    if not (args.weights / "gen_030000.pth").exists():
        raise FileNotFoundError(f"Missing ImmersePro generator weight under {args.weights}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    status_jsonl = (
        args.status_jsonl
        or WORK_ROOT / "logs" / "immersepro" / f"status_shard_{args.shard_index:02d}.jsonl"
    )

    rows, total_filtered = select_rows(
        rows=load_manifest(args.manifest),
        source_view=args.source_view,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        limit=args.limit,
    )
    print(
        f"Selected {len(rows)} rows for shard {args.shard_index}/{args.num_shards} "
        f"from {total_filtered} left-view rows.",
        flush=True,
    )

    torch.backends.cudnn.benchmark = True
    evaluator, config = load_immersepro(args.repo, args.config, args.weights)
    failures = 0
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['sample_view_id']}", flush=True)
        try:
            result = process_one(
                row=row,
                evaluator=evaluator,
                config=config,
                output_root=args.output_root,
                max_frames=args.max_frames,
                frames_per_window=args.frames_per_window,
                preview_frame_index=args.preview_frame_index,
                skip_existing=args.skip_existing,
                repo=args.repo,
                config_path=args.config,
                weights=args.weights,
            )
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            failures += 1
            result = {
                "sample_view_id": row["sample_view_id"],
                "status": "failed",
                "error": repr(exc),
            }
            if args.fail_fast:
                append_jsonl(status_jsonl, result)
                raise
        result["timestamp_unix"] = time.time()
        append_jsonl(status_jsonl, result)

    print(f"Status log: {status_jsonl}", flush=True)
    if failures:
        raise SystemExit(f"{failures} samples failed")


if __name__ == "__main__":
    main()
