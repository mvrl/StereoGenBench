#!/usr/bin/env python3
"""Run Niantic Stereo-from-Mono on StereoGenBench uniform samples.

The released model is a stereo matcher: its forward pass needs a left image and
a stereo/right image. The default smoke mode avoids target RGB leakage by
building that right-image input from source RGB plus benchmark GT disparity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import subprocess
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
DEFAULT_MANIFEST = ROOT / "benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
DEFAULT_REPO = ROOT / "projects/Ice_temp/OpenSourceStereoModels/repos/stereo-from-mono"
DEFAULT_WEIGHTS = ROOT / "projects/Ice_temp/OpenSourceStereoModels/weights/stereo_from_mono/hourglass_midas_release"
DEFAULT_VARIANT = "StereoFromMonoGTWarpedRightSmoke"
DEFAULT_OUT = ROOT / "benchmark_model_evaluation/image_models/uniform/StereoFromMono/predictions" / DEFAULT_VARIANT
DEFAULT_WORK = ROOT / "benchmark_model_evaluation/image_models/uniform/StereoFromMono/work" / DEFAULT_VARIANT
DEFAULT_LOG = ROOT / "benchmark_model_evaluation/image_models/uniform/StereoFromMono/logs/stereo_from_mono/status_gt_warped_right_smoke.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--variant", default=DEFAULT_VARIANT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--status-jsonl", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--sample-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite-work", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--stereo-input",
        choices=["gt_warped_right", "duplicate_left", "target_right"],
        default="gt_warped_right",
        help="Second input to the official stereo matcher. target_right is leakage and only for debugging.",
    )
    parser.add_argument("--model-input-width", type=int, default=640)
    parser.add_argument("--model-input-height", type=int, default=384)
    parser.add_argument("--max-disparity", type=int, default=192)
    parser.add_argument("--psm-no-spp", action="store_true")
    parser.add_argument("--big-spp", action="store_true")
    parser.add_argument(
        "--warp-mode",
        choices=["remap", "splat"],
        default="remap",
        help="remap is fast and hole-free for smoke; splat is closer to forward projection but slower.",
    )
    parser.add_argument("--inpaint-radius", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def load_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("source_view", "left") == "left"]
    rows = sorted(rows, key=lambda row: row["sample_view_id"])
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if row["sample_view_id"] in wanted or row.get("sample_id") in wanted]
    rows = [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def repo_commit(repo: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo),
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def parse_fps(value: str) -> float:
    return float(Fraction(str(value)))


def read_next_rgb(capture: cv2.VideoCapture) -> np.ndarray | None:
    ok, frame_bgr = capture.read()
    if not ok:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def load_disparity(path: Path) -> np.ndarray:
    with np.load(path) as handle:
        key = "disp_gt" if "disp_gt" in handle.files else handle.files[0]
        disp = handle[key].astype(np.float32)
    if disp.ndim != 3:
        raise ValueError(f"expected T,H,W disparity in {path}, got {disp.shape}")
    return np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)


def splat_left_to_right(
    left_rgb: np.ndarray,
    disparity: np.ndarray,
    inpaint_radius: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = left_rgb.shape[:2]
    if disparity.shape != (height, width):
        disparity = cv2.resize(disparity.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    disparity = np.nan_to_num(disparity.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    yy, xx = np.indices((height, width), dtype=np.int32)
    xr = np.rint(xx.astype(np.float32) - disparity).astype(np.int32)
    valid = (disparity >= 0.0) & (xr >= 0) & (xr < width)

    best_disp = np.full((height, width), -np.inf, dtype=np.float32)
    ys, xs = np.nonzero(valid)
    target_xs = xr[ys, xs]
    vals = disparity[ys, xs]
    np.maximum.at(best_disp, (ys, target_xs), vals)
    keep = vals >= (best_disp[ys, target_xs] - 1e-6)

    right_rgb = np.zeros_like(left_rgb)
    hole_mask = np.ones((height, width), dtype=np.uint8)
    if np.any(keep):
        keep_ys = ys[keep]
        keep_xs = xs[keep]
        keep_target_xs = target_xs[keep]
        right_rgb[keep_ys, keep_target_xs] = left_rgb[keep_ys, keep_xs]
        hole_mask[keep_ys, keep_target_xs] = 0

    holes_before = int(hole_mask.sum())
    if holes_before:
        right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
        right_bgr = cv2.inpaint(right_bgr, hole_mask * 255, inpaint_radius, cv2.INPAINT_TELEA)
        right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)

    stats = {
        "disp_min": float(np.min(disparity)),
        "disp_max": float(np.max(disparity)),
        "disp_mean": float(np.mean(disparity)),
        "valid_splat_pixels": int(np.count_nonzero(valid)),
        "holes_before_inpaint": holes_before,
        "hole_fraction_before_inpaint": float(holes_before / (height * width)),
    }
    return right_rgb, stats


def remap_left_to_right(left_rgb: np.ndarray, disparity: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = left_rgb.shape[:2]
    if disparity.shape != (height, width):
        disparity = cv2.resize(disparity.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    disparity = np.nan_to_num(disparity.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    yy, xx = np.indices((height, width), dtype=np.float32)
    map_x = xx + disparity
    map_y = yy
    right_rgb = cv2.remap(
        left_rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    invalid = (map_x < 0.0) | (map_x > float(width - 1))
    stats = {
        "warp_mode": "remap",
        "disp_min": float(np.min(disparity)),
        "disp_max": float(np.max(disparity)),
        "disp_mean": float(np.mean(disparity)),
        "invalid_sample_pixels": int(np.count_nonzero(invalid)),
        "invalid_sample_fraction": float(np.count_nonzero(invalid) / (height * width)),
    }
    return right_rgb, stats


def warp_left_to_right(
    left_rgb: np.ndarray,
    disparity: np.ndarray,
    warp_mode: str,
    inpaint_radius: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if warp_mode == "splat":
        right_rgb, stats = splat_left_to_right(left_rgb, disparity, inpaint_radius)
        stats["warp_mode"] = "splat"
        return right_rgb, stats
    return remap_left_to_right(left_rgb, disparity)


def write_frame_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"failed to write frame: {path}")


def encode_video(frame_dir: Path, output_path: Path, fps: float, frames: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.mp4")
    if tmp_path.exists():
        tmp_path.unlink()
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        f"{fps}",
        "-i",
        str(frame_dir / "frame_%06d.png"),
        "-frames:v",
        str(frames),
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(tmp_path),
    ]
    subprocess.run(command, check=True)
    tmp_path.replace(output_path)


def valid_video(path: Path, expected_frames: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return False
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return frames >= expected_frames


def import_model(repo: Path, max_disparity: int, psm_no_spp: bool, big_spp: bool, weights_path: Path) -> torch.nn.Module:
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    import networks  # type: ignore

    print(f"building Stereo-from-Mono model from {repo}", flush=True)
    model = networks.hourglass(max_disparity, psm_no_SPP=psm_no_spp, big_SPP=big_spp)
    weights_file = weights_path / "model.pth"
    print(f"loading weights from {weights_file}", flush=True)
    weights = torch.load(weights_file, map_location="cpu")
    normalized = {}
    for key, value in weights.items():
        if key.startswith("module."):
            normalized[key[len("module.") :]] = value
        else:
            normalized[key] = value
    model.load_state_dict(normalized)
    model.cuda().eval()
    print("model loaded on CUDA", flush=True)
    return model


def preprocess_rgb(rgb: np.ndarray, width: int, height: int) -> torch.Tensor:
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - 0.45) / 0.225
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().cuda()
    return tensor


def predict_disparity(
    model: torch.nn.Module,
    left_rgb: np.ndarray,
    stereo_rgb: np.ndarray,
    model_width: int,
    model_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    left = preprocess_rgb(left_rgb, model_width, model_height)
    stereo = preprocess_rgb(stereo_rgb, model_width, model_height)
    with torch.inference_mode():
        outputs = model(left, stereo)
    model_disp = outputs[("raw", 0)][0, 0].detach().float().cpu().numpy()
    full_disp = cv2.resize(
        model_disp,
        (left_rgb.shape[1], left_rgb.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    full_disp *= float(left_rgb.shape[1]) / float(model_width)
    return model_disp, full_disp


def video_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return 0
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return frames


def process_sample(row: dict[str, str], args: argparse.Namespace, model: torch.nn.Module) -> dict[str, Any]:
    sample_view_id = row["sample_view_id"]
    expected_frames = args.max_frames or max(0, int(row["frames"]) - args.frame_start)
    output_dir = args.output_root / sample_view_id
    generated_path = output_dir / f"generated_{row['target_view']}.mp4"

    if args.skip_existing and valid_video(generated_path, expected_frames):
        return {
            "status": "skipped_existing",
            "sample_view_id": sample_view_id,
            "output": str(generated_path),
            "expected_frames": expected_frames,
        }

    work_dir = args.work_root / sample_view_id
    if args.overwrite_work and work_dir.exists():
        subprocess.run(["rm", "-rf", str(work_dir)], check=True)
    frame_dir = work_dir / "frames_right"
    stereo_input_dir = work_dir / "frames_stereo_input"
    pred_disp_path = work_dir / "predicted_disparity.npz"
    frame_dir.mkdir(parents=True, exist_ok=True)
    stereo_input_dir.mkdir(parents=True, exist_ok=True)

    src_cap = cv2.VideoCapture(row["source_rgb"])
    if not src_cap.isOpened():
        raise RuntimeError(f"failed to open source video: {row['source_rgb']}")
    src_cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame_start)

    target_cap = None
    if args.stereo_input == "target_right":
        target_cap = cv2.VideoCapture(row["target_rgb"])
        if not target_cap.isOpened():
            raise RuntimeError(f"failed to open target video: {row['target_rgb']}")
        target_cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame_start)

    gt_disp = None
    if args.stereo_input == "gt_warped_right":
        print(f"{sample_view_id}: loading GT disparity {row['gt_disparity_npz']}", flush=True)
        gt_disp = load_disparity(Path(row["gt_disparity_npz"]))

    total_available = video_frame_count(Path(row["source_rgb"]))
    frames_to_process = min(expected_frames, max(0, total_available - args.frame_start))
    pred_disps: list[np.ndarray] = []
    model_disps: list[np.ndarray] = []
    frame_stats: list[dict[str, Any]] = []
    stereo_stats: list[dict[str, Any]] = []

    try:
        for local_idx in range(frames_to_process):
            frame_idx = args.frame_start + local_idx
            left_rgb = read_next_rgb(src_cap)
            if left_rgb is None:
                break
            print(f"{sample_view_id}: processing frame {frame_idx}", flush=True)

            if args.stereo_input == "duplicate_left":
                stereo_rgb = left_rgb.copy()
                stereo_stat = {"mode": "duplicate_left"}
            elif args.stereo_input == "target_right":
                assert target_cap is not None
                stereo_rgb = read_next_rgb(target_cap)
                if stereo_rgb is None:
                    raise RuntimeError(f"target video ended before frame {frame_idx}")
                stereo_stat = {"mode": "target_right", "uses_target_rgb_for_inference": True}
            else:
                assert gt_disp is not None
                if frame_idx >= gt_disp.shape[0]:
                    raise RuntimeError(f"GT disparity has {gt_disp.shape[0]} frames, cannot read frame {frame_idx}")
                stereo_rgb, stereo_stat = warp_left_to_right(
                    left_rgb,
                    gt_disp[frame_idx],
                    args.warp_mode,
                    args.inpaint_radius,
                )
                stereo_stat["mode"] = "gt_warped_right"

            print(f"{sample_view_id}: running model forward for frame {frame_idx}", flush=True)
            model_disp, full_disp = predict_disparity(
                model,
                left_rgb,
                stereo_rgb,
                args.model_input_width,
                args.model_input_height,
            )
            print(f"{sample_view_id}: writing generated frame {frame_idx}", flush=True)
            generated_rgb, pred_stat = warp_left_to_right(left_rgb, full_disp, args.warp_mode, args.inpaint_radius)
            write_frame_png(frame_dir / f"frame_{local_idx:06d}.png", generated_rgb)
            write_frame_png(stereo_input_dir / f"frame_{local_idx:06d}.png", stereo_rgb)

            pred_disps.append(full_disp.astype(np.float32))
            model_disps.append(model_disp.astype(np.float32))
            frame_stats.append(pred_stat)
            stereo_stats.append(stereo_stat)

        if not pred_disps:
            raise RuntimeError(f"no frames processed for {sample_view_id}")

        encode_video(frame_dir, generated_path, parse_fps(row["fps"]), len(pred_disps))
        np.savez_compressed(
            pred_disp_path,
            pred_disp=np.stack(pred_disps, axis=0),
            model_disp=np.stack(model_disps, axis=0),
            frame_start=np.array([args.frame_start], dtype=np.int32),
        )

        run_info = {
            "sample_view_id": sample_view_id,
            "sample_id": row.get("sample_id"),
            "variant": args.variant,
            "model": "Stereo-from-Mono",
            "model_kind": "official stereo matching disparity network, not a single-image generator",
            "benchmark_tier": "G0_target_geometry_smoke" if args.stereo_input == "gt_warped_right" else "G2_diagnostic",
            "metric_validity_suggestion": "target_view_aligned" if args.stereo_input == "gt_warped_right" else "unaligned_diagnostic",
            "source_rgb": row["source_rgb"],
            "target_rgb": row["target_rgb"],
            "target_rgb_used_for_inference": args.stereo_input == "target_right",
            "gt_disparity_used_for_inference": args.stereo_input == "gt_warped_right",
            "depth_used": False,
            "stereo_input_mode": args.stereo_input,
            "repo": str(args.repo),
            "repo_commit": repo_commit(args.repo),
            "weights": str(args.weights),
            "command": sys.argv,
            "hostname": socket.gethostname(),
            "cuda_device_count": torch.cuda.device_count(),
            "torch_version": torch.__version__,
            "model_input_resolution": [args.model_input_width, args.model_input_height],
            "model_preprocess": "(RGB/255 - 0.45) / 0.225",
            "warp_mode": args.warp_mode,
            "source_resolution": [int(row["width"]), int(row["height"])],
            "output_resolution": [int(row["width"]), int(row["height"])],
            "resize_mode": "stretch_to_model_resolution_then_resize_disparity_to_native",
            "frame_start": args.frame_start,
            "frames_written": len(pred_disps),
            "fps": row["fps"],
            "output_codec": "libx264 yuv420p crf18",
            "predicted_disparity_npz": str(pred_disp_path),
            "stereo_input_frame_dir": str(stereo_input_dir),
            "prediction_splat_stats": frame_stats,
            "stereo_input_stats": stereo_stats,
        }
        with (output_dir / "run_info.json").open("w", encoding="utf-8") as handle:
            json.dump(run_info, handle, indent=2, sort_keys=True)

        return {
            "status": "success",
            "sample_view_id": sample_view_id,
            "output": str(generated_path),
            "frames_written": len(pred_disps),
            "predicted_disparity_npz": str(pred_disp_path),
            "target_rgb_used_for_inference": args.stereo_input == "target_right",
        }
    finally:
        src_cap.release()
        if target_cap is not None:
            target_cap.release()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    if not torch.cuda.is_available():
        raise RuntimeError("Stereo-from-Mono forward hardcodes CUDA tensors; run this script on a GPU node.")
    if args.stereo_input == "target_right":
        print("WARNING: target_right mode uses target RGB as model input; do not evaluate it as a benchmark result.")

    rows = load_rows(args)
    if not rows:
        raise RuntimeError("no rows selected")

    model = import_model(args.repo, args.max_disparity, args.psm_no_spp, args.big_spp, args.weights)
    for row in rows:
        started = time.time()
        try:
            record = process_sample(row, args, model)
            record["elapsed_sec"] = round(time.time() - started, 3)
            append_jsonl(args.status_jsonl, record)
            print(json.dumps(record, sort_keys=True))
        except Exception as exc:
            record = {
                "status": "error",
                "sample_view_id": row.get("sample_view_id"),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "elapsed_sec": round(time.time() - started, 3),
            }
            append_jsonl(args.status_jsonl, record)
            print(json.dumps(record, sort_keys=True), file=sys.stderr)
            if args.fail_fast:
                raise


if __name__ == "__main__":
    main()
