#!/usr/bin/env python3
"""Run SVG on StereoGenBench uniform scenes with benchmark-provided geometry."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import decord
import numpy as np


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
DEFAULT_MANIFEST = ROOT / "benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
DEFAULT_REPO = ROOT / "projects/Ice_temp/MetricSVG/SVG/Stereoscopic-Video-Generation-via-Denoising-Frame-Matrix"
DEFAULT_PYTHON = ROOT / "projects/Ice_temp/OpenSourceStereoModels/conda_envs/osstereo_svg/bin/python"
DEFAULT_MODEL = ROOT / "projects/Ice_temp/OpenSourceStereoModels/weights/svg/zeroscope_v2_576w"
DEFAULT_OUT = ROOT / "benchmark_model_evaluation/image_models/uniform/SVG/predictions/SVGOracleInverseDepth"
DEFAULT_WORK = ROOT / "benchmark_model_evaluation/image_models/uniform/SVG/work/SVGOracleInverseDepth"
DEFAULT_LOG = ROOT / "benchmark_model_evaluation/image_models/uniform/SVG/logs/svg/status_oracle_inverse_depth.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--repo", default=str(DEFAULT_REPO))
    p.add_argument("--python", default=str(DEFAULT_PYTHON))
    p.add_argument("--model-path", default=str(DEFAULT_MODEL))
    p.add_argument("--output-root", default=str(DEFAULT_OUT))
    p.add_argument("--work-root", default=str(DEFAULT_WORK))
    p.add_argument("--status-jsonl", default=str(DEFAULT_LOG))
    p.add_argument("--sample-id", action="append", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--width", type=int, default=576)
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--chunk-frames", type=int, default=16)
    p.add_argument("--overlap", type=int, default=4)
    p.add_argument("--max-chunks", type=int, default=None)
    p.add_argument("--num-training-views", type=int, default=8)
    p.add_argument("--num-inference-steps", type=int, default=50)
    p.add_argument("--resample", type=int, default=6)
    p.add_argument("--last-view-resample", type=int, default=2)
    p.add_argument("--stage2-resample", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite-work", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    return p.parse_args()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def load_rows(manifest: Path) -> list[dict[str, str]]:
    with manifest.open(newline="") as f:
        return [row for row in csv.DictReader(f) if row.get("source_view", "left") == "left"]


def filter_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if row["sample_view_id"] in wanted or row["sample_id"] in wanted]
    rows = [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def chunk_starts(total: int, chunk_frames: int, overlap: int) -> list[int]:
    if total <= chunk_frames:
        return [0]
    step = chunk_frames - overlap
    starts = list(range(0, max(total - chunk_frames + 1, 1), step))
    last = total - chunk_frames
    if starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def read_prompt(scene_dir: str) -> str:
    prompt_path = Path(scene_dir) / "text_prompt"
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise RuntimeError(f"empty text_prompt: {prompt_path}")
    return prompt


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def prepare_chunk(row: dict[str, str], args: argparse.Namespace, chunk_dir: Path, start: int) -> tuple[list[int], float]:
    img_dir = chunk_dir / "images"
    depth_dir = chunk_dir / "depths"
    img_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    vr = decord.VideoReader(row["source_rgb"], ctx=decord.cpu(0))
    total = len(vr)
    frame_indices = [min(start + i, total - 1) for i in range(args.chunk_frames)]
    frames = vr.get_batch(frame_indices).asnumpy()
    disp_npz = np.load(row["gt_disparity_npz"])
    disp = disp_npz["disp_gt"].astype(np.float32)
    fx_px = float(row.get("fx_px") or disp_npz["fx_px"][0])
    baseline_m = float(row.get("baseline_m") or disp_npz["baseline_m"][0])

    for out_idx, frame_idx in enumerate(frame_indices):
        frame = cv2.resize(frames[out_idx], (args.width, args.height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(img_dir / f"{out_idx:05d}.jpg"), frame[:, :, ::-1])

        inv_depth = np.maximum(disp[frame_idx] / max(fx_px * baseline_m, 1e-6), 1e-6)
        inv_depth = cv2.resize(inv_depth, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
        np.save(depth_dir / f"{out_idx:05d}.npy", inv_depth.astype(np.float32))

    return frame_indices, fx_px * (args.width / int(row["width"]))


def encode_video(frame_dir: Path, output_path: Path, fps: float) -> None:
    tmp_pattern = str(frame_dir / "frame_%06d.png")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        f"{fps}",
        "-i",
        tmp_pattern,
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


def process_sample(row: dict[str, str], args: argparse.Namespace, env: dict[str, str]) -> None:
    sample_id = row["sample_view_id"]
    pred_dir = Path(args.output_root) / sample_id
    out_mp4 = pred_dir / "generated_right.mp4"
    run_info_path = pred_dir / "run_info.json"
    if args.skip_existing and out_mp4.exists() and run_info_path.exists():
        append_jsonl(
            Path(args.status_jsonl),
            {"sample_view_id": sample_id, "status": "skipped_existing", "output": str(out_mp4)},
        )
        return

    record: dict[str, Any] = {
        "sample_view_id": sample_id,
        "benchmark_tier": "G0_target_geometry",
        "metric_validity": "target_view_aligned",
        "geometry_source": "benchmark_gt_disparity_as_inverse_depth",
        "source_rgb": row["source_rgb"],
        "gt_disparity_npz": row["gt_disparity_npz"],
    }
    started = time.time()
    try:
        prompt = read_prompt(row["scene_dir"])
        record["prompt"] = prompt
        pred_dir.mkdir(parents=True, exist_ok=True)
        work_sample = Path(args.work_root) / sample_id
        if args.overwrite_work and work_sample.exists():
            shutil.rmtree(work_sample)
        work_sample.mkdir(parents=True, exist_ok=True)

        total_frames = int(row["frames"])
        starts = chunk_starts(total_frames, args.chunk_frames, args.overlap)
        if args.max_chunks is not None:
            starts = starts[: args.max_chunks]
        record["chunk_starts"] = starts
        record["chunk_frames"] = args.chunk_frames
        record["overlap"] = args.overlap

        acc = np.zeros((total_frames, int(row["height"]), int(row["width"]), 3), dtype=np.float32)
        weights = np.zeros((total_frames, 1, 1, 1), dtype=np.float32)
        repo = Path(args.repo)

        for chunk_idx, start in enumerate(starts):
            chunk_dir = work_sample / f"chunk_{chunk_idx:03d}_{start:06d}"
            matrix_dir = chunk_dir / "frame_matrix"
            svg_out = chunk_dir / "svg_out"
            frame_indices, focal_scaled = prepare_chunk(row, args, chunk_dir, start)

            create_cmd = [
                args.python,
                "create_frame_matrix.py",
                "--img_path",
                str(chunk_dir),
                "--depth_path",
                str(chunk_dir),
                "--output_path",
                str(matrix_dir),
                "--num_frames",
                str(args.chunk_frames),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--focal",
                f"{focal_scaled}",
                "--max_baseline",
                f"{float(row['baseline_m'])}",
                "--num_training_views",
                str(args.num_training_views),
                "--use_refined_depth",
                "0",
                "--depth_suffix",
                ".npy",
                "--use_metric_depth",
                "--left2right",
            ]
            run_cmd(create_cmd, repo, env)

            svg_cmd = [
                args.python,
                "svg.py",
                "--prompt",
                prompt,
                "--init_image",
                str(matrix_dir),
                "--output_root",
                str(svg_out),
                "--model_path",
                args.model_path,
                "--num_frames",
                str(args.chunk_frames),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--latent_w",
                str(args.width // 8),
                "--latent_h",
                str(args.height // 8),
                "--num_views",
                str(args.num_training_views),
                "--last_view_idx",
                str(args.num_training_views - 1),
                "--num_inference_steps",
                str(args.num_inference_steps),
                "--resample",
                str(args.resample),
                "--last_view_resample",
                str(args.last_view_resample),
                "--stage2_resample",
                str(args.stage2_resample),
                "--erode_size",
                "3",
            ]
            run_cmd(svg_cmd, repo, env)

            right_names = sorted(svg_out.glob(f"view{args.num_training_views - 1:03d}_*.jpg"))
            if len(right_names) < args.chunk_frames:
                raise RuntimeError(f"expected {args.chunk_frames} right frames in {svg_out}, found {len(right_names)}")
            for local_idx, frame_idx in enumerate(frame_indices):
                if frame_idx >= total_frames:
                    continue
                img_bgr = cv2.imread(str(right_names[local_idx]))
                if img_bgr is None:
                    raise RuntimeError(f"failed to read {right_names[local_idx]}")
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                img_rgb = cv2.resize(img_rgb, (int(row["width"]), int(row["height"])), interpolation=cv2.INTER_CUBIC)
                acc[frame_idx] += img_rgb.astype(np.float32)
                weights[frame_idx] += 1.0

        missing = np.where(weights[:, 0, 0, 0] == 0)[0]
        if len(missing):
            if args.max_chunks is None:
                raise RuntimeError(f"missing output frames after chunk merge: {missing[:10].tolist()}")
            covered = np.where(weights[:, 0, 0, 0] > 0)[0]
            if len(covered) == 0:
                raise RuntimeError("no SVG output frames were merged")
            last_covered = int(covered.max()) + 1
            acc = acc[:last_covered]
            weights = weights[:last_covered]
        merged = np.clip(acc / weights, 0, 255).astype(np.uint8)
        final_frames = work_sample / "merged_frames"
        if final_frames.exists():
            shutil.rmtree(final_frames)
        final_frames.mkdir(parents=True)
        for idx, frame in enumerate(merged):
            cv2.imwrite(str(final_frames / f"frame_{idx:06d}.png"), frame[:, :, ::-1])
        encode_video(final_frames, out_mp4, parse_fps(row["fps"]))

        run_info = {
            **record,
            "status": "ok",
            "output": str(out_mp4),
            "model_repo": str(repo),
            "model_path": args.model_path,
            "env_python": args.python,
            "prompt_source": str(Path(row["scene_dir"]) / "text_prompt"),
            "model_working_resolution": [args.width, args.height],
            "output_resolution": [int(row["width"]), int(row["height"])],
            "resize_mode": "resize_to_576x320_for_svg_then_bicubic_to_native",
            "temporal_policy": "chunked_16_frame_svg_with_overlap_average",
            "output_frames": int(len(merged)),
            "partial_smoke": args.max_chunks is not None,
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
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HOME", str(ROOT / "projects/Ice_temp/OpenSourceStereoModels/hf_home"))
    np.random.seed(args.seed)
    rows = filter_rows(load_rows(Path(args.manifest)), args)
    failures = 0
    for row in rows:
        try:
            process_sample(row, args, env)
        except Exception:
            failures += 1
            if not args.continue_on_error:
                raise
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
