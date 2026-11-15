#!/usr/bin/env python3
"""Run StereoCrafter-Zero on StereoGenBench uniform left-view videos."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
import types
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
DEFAULT_MANIFEST = ROOT / "benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
DEFAULT_REPO = ROOT / "projects/Ice_temp/OpenSourceStereoModels/repos/StereoCrafter-Zero"
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "benchmark_model_evaluation/image_models/uniform/StereoCrafter-Zero/predictions/"
    "StereoCrafterZeroSingleFrame1024DepthCrafter"
)
DEFAULT_WORK_ROOT = (
    ROOT
    / "benchmark_model_evaluation/image_models/uniform/StereoCrafter-Zero/work/"
    "StereoCrafterZeroSingleFrame1024DepthCrafter"
)
DEFAULT_STATUS = (
    ROOT
    / "benchmark_model_evaluation/image_models/uniform/StereoCrafter-Zero/logs/"
    "stereocrafter_zero/status_single_frame_depthcrafter.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--work-root", default=str(DEFAULT_WORK_ROOT))
    parser.add_argument("--status-jsonl", default=str(DEFAULT_STATUS))
    parser.add_argument("--sample-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--resolution", default="576_1024", choices=["576_1024", "320_512", "256_256"])
    parser.add_argument("--prompt", default="a realistic stereo view of the source scene")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=7.5)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--fs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stereo-att-start-step", type=int, default=0)
    parser.add_argument("--stereo-att-end-step", type=int, default=50)
    parser.add_argument("--stereo-scale-factor", type=float, default=4.0)
    parser.add_argument("--max-warp-step", type=int, default=34)
    parser.add_argument("--propagation", default="depthcrafter", choices=["depthcrafter", "video_depthanything"])
    parser.add_argument("--dissolve-step", type=int, default=30)
    parser.add_argument("--refine-non-mask", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite-work", action="store_true")
    parser.add_argument("--fail-on-error", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("source_view", "left") == "left"]


def filter_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if row["sample_view_id"] in wanted or row["sample_id"] in wanted]
    rows = [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def parse_fps(value: str) -> float:
    return float(Fraction(str(value)))


@contextmanager
def pushd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def ensure_pkg_resources_shim() -> None:
    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("pkg_resources")
        shim.declare_namespace = lambda *_args, **_kwargs: None
        sys.modules["pkg_resources"] = shim


def ensure_dynamicrafter_checkpoint(repo: Path, resolution: str) -> Path:
    width = int(resolution.split("_")[1])
    target_dir = repo / "checkpoints" / f"dynamicrafter_{width}_v1"
    ckpt_path = target_dir / "model.ckpt"
    if ckpt_path.exists():
        return ckpt_path
    from huggingface_hub import hf_hub_download

    repo_id = "Doubiiu/DynamiCrafter" if width == 256 else f"Doubiiu/DynamiCrafter_{width}"
    target_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(repo_id=repo_id, filename="model.ckpt", local_dir=str(target_dir))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"expected checkpoint after download: {ckpt_path}")
    return ckpt_path


def model_repo_commit(repo: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def prompt_slug(prompt: str) -> str:
    slug = prompt.replace("/", "_slash_").replace(" ", "_")
    slug = slug[:40]
    return slug or "empty_prompt"


def read_frame_rgb(video_path: str, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame_bgr = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"could not read frame {frame_index} from {video_path}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"could not open writer: {path}")
    return writer


def valid_video(path: Path, expected_frames: int = 1) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return False
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return frames >= expected_frames


def split_sbs_right_half(
    raw_sbs_path: Path,
    output_path: Path,
    native_width: int,
    native_height: int,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(raw_sbs_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open raw SBS video: {raw_sbs_path}")

    raw_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_fps = float(capture.get(cv2.CAP_PROP_FPS) or 8.0)
    right_width = raw_width // 2
    writer = open_writer(output_path, output_fps, (native_width, native_height))

    frames_written = 0
    preview_rgb = None
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            right_bgr = frame_bgr[:, right_width:, :]
            if right_bgr.shape[1] != native_width or right_bgr.shape[0] != native_height:
                right_bgr = cv2.resize(
                    right_bgr,
                    (native_width, native_height),
                    interpolation=cv2.INTER_CUBIC,
                )
            if preview_rgb is None:
                preview_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
            writer.write(right_bgr)
            frames_written += 1
    finally:
        capture.release()
        writer.release()

    if frames_written == 0:
        raise RuntimeError(f"no frames written from raw SBS: {raw_sbs_path}")
    return {
        "raw_sbs_width": raw_width,
        "raw_sbs_height": raw_height,
        "raw_single_view_width": right_width,
        "raw_single_view_height": raw_height,
        "output_fps": output_fps,
        "frames_written": frames_written,
        "preview_rgb": preview_rgb,
    }


def load_model(repo: Path, resolution: str, work_root: Path):
    ensure_pkg_resources_shim()
    ensure_dynamicrafter_checkpoint(repo, resolution)
    work_root.mkdir(parents=True, exist_ok=True)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    with pushd(repo):
        from scripts.gradio.i2v_test import Image2Video  # noqa: WPS433

        model = Image2Video(result_dir=str(work_root), resolution=resolution)
    return model


def run_one(
    model,
    row: dict[str, str],
    args: argparse.Namespace,
    repo: Path,
    output_root: Path,
    work_root: Path,
    repo_commit: str,
) -> dict[str, Any]:
    sample_view_id = row["sample_view_id"]
    out_dir = output_root / sample_view_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "generated_right.mp4"
    run_info_path = out_dir / "run_info.json"
    if args.skip_existing and valid_video(out_video, expected_frames=1) and run_info_path.exists():
        return {
            "sample_view_id": sample_view_id,
            "status": "skipped_existing",
            "output_video": str(out_video),
        }

    sample_work_dir = work_root / sample_view_id
    if args.overwrite_work and sample_work_dir.exists():
        shutil.rmtree(sample_work_dir)
    sample_work_dir.mkdir(parents=True, exist_ok=True)
    model.result_dir = str(sample_work_dir)

    prompt_key = prompt_slug(args.prompt)
    raw_sbs_path = sample_work_dir / f"{prompt_key}-r.mp4"
    raw_overlay_path = sample_work_dir / f"{prompt_key}-r_overlay.mp4"
    if raw_sbs_path.exists():
        raw_sbs_path.unlink()
    if raw_overlay_path.exists():
        raw_overlay_path.unlink()

    started = time.time()
    frame_rgb = read_frame_rgb(row["source_rgb"], args.frame_index)
    source_preview = out_dir / f"source_frame{args.frame_index:03d}.png"
    cv2.imwrite(str(source_preview), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

    with pushd(repo):
        model.get_image(
            frame_rgb,
            args.prompt,
            steps=args.steps,
            cfg_scale=args.cfg_scale,
            eta=args.eta,
            fs=args.fs,
            seed=args.seed,
            is_stereo=True,
            stereo_att_start_step=args.stereo_att_start_step,
            stereo_att_end_step=args.stereo_att_end_step,
            stereo_scale_factor=args.stereo_scale_factor,
            max_warp_step=args.max_warp_step,
            image2=None,
            looped=False,
            refine_non_mask=args.refine_non_mask,
            propagation=args.propagation,
            dissolve_step=args.dissolve_step,
        )

    if not raw_sbs_path.exists():
        raise FileNotFoundError(f"missing generated SBS video: {raw_sbs_path}")

    copied_sbs = out_dir / "generated_sbs_raw.mp4"
    shutil.copy2(raw_sbs_path, copied_sbs)
    copied_overlay = None
    if raw_overlay_path.exists():
        copied_overlay = out_dir / "generated_overlay.mp4"
        shutil.copy2(raw_overlay_path, copied_overlay)

    split_info = split_sbs_right_half(
        raw_sbs_path=raw_sbs_path,
        output_path=out_video,
        native_width=int(row["width"]),
        native_height=int(row["height"]),
    )
    preview_rgb = split_info.pop("preview_rgb")
    if preview_rgb is not None:
        preview_path = out_dir / "generated_frame000.png"
        cv2.imwrite(str(preview_path), cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR))

    torch.cuda.empty_cache()

    run_info = {
        "model": "StereoCrafter-Zero",
        "variant": "StereoCrafterZeroSingleFrame1024DepthCrafter",
        "benchmark_tier": "G2_unaligned_monocular",
        "metric_validity": "unaligned_diagnostic",
        "benchmark_contract": "appendix_single_frame_to_stereo_video",
        "benchmark_contract_note": (
            "single source frame plus fixed prompt; not a left-video-conditioned paired-view converter"
        ),
        "sample_view_id": sample_view_id,
        "sample_id": row["sample_id"],
        "source_view": row["source_view"],
        "target_view": row["target_view"],
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "source_frame_index": int(args.frame_index),
        "source_frame_preview": str(source_preview),
        "source_resolution": [int(row["width"]), int(row["height"])],
        "model_input_contract": "single_rgb_frame_plus_prompt",
        "prompt": args.prompt,
        "prompt_slug": prompt_key,
        "seed": int(args.seed),
        "steps": int(args.steps),
        "cfg_scale": float(args.cfg_scale),
        "eta": float(args.eta),
        "fs": int(args.fs),
        "stereo_att_start_step": int(args.stereo_att_start_step),
        "stereo_att_end_step": int(args.stereo_att_end_step),
        "stereo_scale_factor": float(args.stereo_scale_factor),
        "max_warp_step": int(args.max_warp_step),
        "refine_non_mask": bool(args.refine_non_mask),
        "propagation": args.propagation,
        "dissolve_step": int(args.dissolve_step),
        "repo": str(repo),
        "repo_commit": repo_commit,
        "env_python": sys.executable,
        "dynamicrafter_checkpoint": str(ensure_dynamicrafter_checkpoint(repo, args.resolution)),
        "submodules": {
            "DepthCrafter": str(repo / "DepthCrafter"),
            "Video-Depth-Anything": str(repo / "Video-Depth-Anything"),
        },
        "model_working_resolution": [int(args.resolution.split("_")[1]), int(args.resolution.split("_")[0])],
        "preprocess_policy": (
            f"torchvision.Resize(min={min(map(int, args.resolution.split('_')))}"
            f")+CenterCrop({args.resolution})"
        ),
        "raw_output_sbs": str(copied_sbs),
        "raw_overlay_video": str(copied_overlay) if copied_overlay else None,
        "output_video": str(out_video),
        "output_resolution": [int(row["width"]), int(row["height"])],
        "output_codec": "cv2 mp4v",
        "output_fps": split_info["output_fps"],
        "frames_rendered": split_info["frames_written"],
        "raw_sbs_width": split_info["raw_sbs_width"],
        "raw_sbs_height": split_info["raw_sbs_height"],
        "raw_single_view_width": split_info["raw_single_view_width"],
        "raw_single_view_height": split_info["raw_single_view_height"],
        "target_fps_reference": parse_fps(row["fps"]),
        "target_frames_reference": int(row["frames"]),
        "elapsed_seconds": time.time() - started,
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "timestamp_unix": time.time(),
    }
    run_info_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return {
        "sample_view_id": sample_view_id,
        "status": "generated",
        "output_video": str(out_video),
        "run_info_json": str(run_info_path),
        "frames_rendered": int(split_info["frames_written"]),
    }


def main() -> None:
    args = parse_args()
    manifest = Path(args.manifest)
    repo = Path(args.repo)
    output_root = Path(args.output_root)
    work_root = Path(args.work_root)
    status_jsonl = Path(args.status_jsonl)

    rows = filter_rows(load_rows(manifest), args)
    if not rows:
        raise SystemExit("no rows selected")

    repo_commit = model_repo_commit(repo)
    model = load_model(repo=repo, resolution=args.resolution, work_root=work_root)

    failures = 0
    for row in rows:
        started = time.time()
        try:
            result = run_one(
                model=model,
                row=row,
                args=args,
                repo=repo,
                output_root=output_root,
                work_root=work_root,
                repo_commit=repo_commit,
            )
            append_jsonl(
                status_jsonl,
                {
                    "sample_view_id": row["sample_view_id"],
                    "status": result["status"],
                    "elapsed_seconds": time.time() - started,
                    **result,
                },
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            append_jsonl(
                status_jsonl,
                {
                    "sample_view_id": row["sample_view_id"],
                    "status": "error",
                    "elapsed_seconds": time.time() - started,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            if args.fail_on_error:
                raise

    if failures and args.fail_on_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
