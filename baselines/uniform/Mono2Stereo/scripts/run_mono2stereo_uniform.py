#!/usr/bin/env python3
"""Run Mono2Stereo on StereoGenBench uniform left-view videos."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
from torch.nn import Conv2d
from torch.nn.parameter import Parameter
from torchvision.transforms import Compose
from torchvision.transforms.functional import pil_to_tensor


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
DEFAULT_MANIFEST = ROOT / "benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
DEFAULT_REPO = ROOT / "projects/Ice_temp/OpenSourceStereoModels/repos/Mono2Stereo"
DEFAULT_BASE_MODEL = str(
    ROOT
    / "projects/Ice_temp/OpenSourceStereoModels/weights/stereodiffusion/stable-diffusion-2-1/v2-1_768-ema-pruned.ckpt"
)
DEFAULT_ORIGINAL_CONFIG = str(
    ROOT
    / "projects/Ice_temp/OpenSourceStereoModels/repos/StereoDiffusion/stablediffusion/configs/stable-diffusion/v2-inference-v.yaml"
)
DEFAULT_WEIGHTS = ROOT / "projects/Ice_temp/OpenSourceStereoModels/weights/mono2stereo/Mono2Stereo/mono2stereo.ckpt"
DEFAULT_DEPTH_WEIGHTS = ROOT / "projects/Ice_temp/OpenSourceStereoModels/weights/mono2stereo/depth_anything_v2_small/depth_anything_v2_vits.pth"
DEFAULT_OUT = ROOT / "benchmark_model_evaluation/image_models/uniform/Mono2Stereo/predictions/Mono2StereoMonocularOfficial"
DEFAULT_WORK = ROOT / "benchmark_model_evaluation/image_models/uniform/Mono2Stereo/work/Mono2StereoMonocularOfficial"
DEFAULT_LOG = ROOT / "benchmark_model_evaluation/image_models/uniform/Mono2Stereo/logs/mono2stereo/status_monocular_official.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--original-config", default=DEFAULT_ORIGINAL_CONFIG)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--depth-weights", default=str(DEFAULT_DEPTH_WEIGHTS))
    parser.add_argument("--config", default=str(DEFAULT_REPO / "config/train_stereo.yaml"))
    parser.add_argument("--base-ckpt-dir", default=str(DEFAULT_REPO / "checkpoint"))
    parser.add_argument("--output-root", default=str(DEFAULT_OUT))
    parser.add_argument("--work-root", default=str(DEFAULT_WORK))
    parser.add_argument("--status-jsonl", default=str(DEFAULT_LOG))
    parser.add_argument("--sample-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite-work", action="store_true")
    parser.add_argument("--encoder", default="vits", choices=["vits", "vitb", "vitl", "vitg"])
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--model-input-width", type=int, default=1280)
    parser.add_argument("--model-input-height", type=int, default=800)
    parser.add_argument("--viewpoint-baseline", type=float, default=8.0)
    parser.add_argument("--viewpoint-focal-length", type=float, default=0.6)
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


def valid_video(path: Path, expected_frames: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return False
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return frames >= expected_frames


def extract_frames(video_path: str, frame_dir: Path, max_frames: int | None) -> int:
    frame_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    count = 0
    while True:
        ok, frame_bgr = capture.read()
        if not ok:
            break
        if max_frames is not None and count >= max_frames:
            break
        frame_path = frame_dir / f"frame_{count:06d}.png"
        if not cv2.imwrite(str(frame_path), frame_bgr):
            raise RuntimeError(f"failed to write extracted frame: {frame_path}")
        count += 1
    capture.release()
    if count == 0:
        raise RuntimeError(f"no frames extracted from {video_path}")
    return count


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


def ensure_repo_on_path(repo: Path) -> None:
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def ensure_pkg_resources_shim() -> None:
    try:
        import pkg_resources  # noqa: F401
        return
    except ModuleNotFoundError:
        import types

        shim = types.ModuleType("pkg_resources")
        shim.declare_namespace = lambda name: None
        sys.modules["pkg_resources"] = shim


def import_mono2stereo_modules(repo: Path) -> dict[str, Any]:
    ensure_repo_on_path(repo)
    modules = {
        "recursive_load_config": importlib.import_module("util.config_util").recursive_load_config,
        "DepthAnythingV2": importlib.import_module("depth.depth_anything_v2.dpt").DepthAnythingV2,
        "Stereo": importlib.import_module("stereo.stereo_pipeline").Stereo,
        "MarigoldPipeline": importlib.import_module("marigold.marigold_pipeline").MarigoldPipeline,
        "MyResize": importlib.import_module("depth.depth_anything_v2.util.transform").MyResize,
        "NormalizeImage": importlib.import_module("depth.depth_anything_v2.util.transform").NormalizeImage,
        "PrepareForNet": importlib.import_module("depth.depth_anything_v2.util.transform").PrepareForNet,
        "download_from_original_stable_diffusion_ckpt": importlib.import_module(
            "diffusers.pipelines.stable_diffusion.convert_from_ckpt"
        ).download_from_original_stable_diffusion_ckpt,
        "CLIPTextConfig": importlib.import_module("transformers").CLIPTextConfig,
        "CLIPTokenizer": importlib.import_module("transformers").CLIPTokenizer,
    }
    return modules


def load_model_weights(ckpt_path: Path, module: torch.nn.Module) -> None:
    ckpt_dict = torch.load(ckpt_path, map_location="cpu")
    if "model" in ckpt_dict:
        state_dict = ckpt_dict["model"]
    else:
        state_dict = ckpt_dict
    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            normalized[key[len("module."):]] = value
        else:
            normalized[key] = value
    module.load_state_dict(normalized)


def replace_unet_conv_in_12(painter: Any) -> Any:
    weight = painter.unet.conv_in.weight.clone()
    bias = painter.unet.conv_in.bias.clone()
    weight = weight.repeat((1, 3, 1, 1))
    weight *= 0.33333
    out_channels = painter.unet.conv_in.out_channels
    new_conv = Conv2d(12, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    new_conv.weight = Parameter(weight)
    new_conv.bias = Parameter(bias)
    painter.unet.conv_in = new_conv
    painter.unet.config["in_channels"] = 12
    return painter


def build_depth_transform(modules: dict[str, Any]) -> Compose:
    return Compose(
        [
            modules["MyResize"](
                width=518,
                height=518,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method="lower_bound",
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            modules["NormalizeImage"](mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            modules["PrepareForNet"](),
        ]
    )


@contextmanager
def patched_sd2_local_config(repo: Path, modules: dict[str, Any]):
    clip_text_config = modules["CLIPTextConfig"]
    clip_tokenizer = modules["CLIPTokenizer"]
    local_root = repo / "checkpoint/stable-diffusion-2"
    orig_text_config = clip_text_config.from_pretrained
    orig_tokenizer = clip_tokenizer.from_pretrained

    def _redirect_path(name: Any, kwargs: dict[str, Any]) -> Any:
        if name != "stabilityai/stable-diffusion-2":
            return name
        subfolder = kwargs.pop("subfolder", None)
        if subfolder:
            return local_root / subfolder
        return local_root

    def patched_text_config(name: Any, *args: Any, **kwargs: Any) -> Any:
        name = _redirect_path(name, kwargs)
        return orig_text_config(name, *args, **kwargs)

    def patched_tokenizer(name: Any, *args: Any, **kwargs: Any) -> Any:
        name = _redirect_path(name, kwargs)
        return orig_tokenizer(name, *args, **kwargs)

    clip_text_config.from_pretrained = patched_text_config
    clip_tokenizer.from_pretrained = patched_tokenizer
    try:
        yield
    finally:
        clip_text_config.from_pretrained = orig_text_config
        clip_tokenizer.from_pretrained = orig_tokenizer


@contextmanager
def pushd(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def build_model(args: argparse.Namespace, modules: dict[str, Any]) -> tuple[Any, Any]:
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth_model = modules["DepthAnythingV2"](**model_configs[args.encoder])
    depth_model.load_state_dict(torch.load(args.depth_weights, map_location="cpu"))
    depth_model = depth_model.to(device).eval()

    with patched_sd2_local_config(Path(args.repo), modules):
        base_pipe = modules["download_from_original_stable_diffusion_ckpt"](
            checkpoint_path_or_dict=args.base_model,
            original_config_file=args.original_config,
            image_size=768,
            extract_ema=False,
            scheduler_type="ddim",
            load_safety_checker=False,
            feature_extractor=None,
            pipeline_class=None,
            local_files_only=True,
        )
    painter = modules["MarigoldPipeline"](
        unet=base_pipe.unet,
        vae=base_pipe.vae,
        scheduler=base_pipe.scheduler,
        text_encoder=base_pipe.text_encoder,
        tokenizer=base_pipe.tokenizer,
        scale_invariant=True,
        shift_invariant=True,
    ).to(device)
    if painter.unet.config["in_channels"] != 12:
        painter = replace_unet_conv_in_12(painter)

    model = modules["Stereo"](depth_model=depth_model, painter=painter, args=args).to(device)
    load_model_weights(Path(args.weights), model.painter.unet)
    model.eval()
    cudnn.benchmark = True
    return model, device


def infer_frame(
    model: Any,
    device: torch.device,
    frame_path: Path,
    args: argparse.Namespace,
    cfg: Any,
    depth_transform: Compose,
) -> np.ndarray:
    frame_bgr = cv2.imread(str(frame_path))
    if frame_bgr is None:
        raise RuntimeError(f"failed to read frame: {frame_path}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    left_image = Image.fromarray(frame_rgb).resize(
        (args.model_input_width, args.model_input_height),
        resample=Image.BICUBIC,
    )

    rgb_left_norm = pil_to_tensor(left_image).unsqueeze(0).to(device)
    rgb_left_norm = rgb_left_norm.float() / 255.0 * 2.0 - 1.0

    depth_input = depth_transform({"image": frame_rgb.astype(np.float32) / 255.0})["image"]
    rgb_for_depth = torch.from_numpy(depth_input).unsqueeze(0).to(device)

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    with torch.inference_mode():
        viewpoint_latent = model.generate_viewpoint(
            rgb_left_norm,
            rgb_for_depth,
            baseline=args.viewpoint_baseline,
            focal_length=args.viewpoint_focal_length,
        )
        pipe_out = model.painter(
            left_image,
            viewpoint_latent,
            denoising_steps=cfg.validation.denoising_steps,
            ensemble_size=cfg.validation.ensemble_size,
            processing_res=cfg.validation.processing_res,
            match_input_res=cfg.validation.match_input_res,
            generator=generator,
            batch_size=1,
            color_map=None,
            show_progress_bar=False,
            resample_method=cfg.validation.resample_method,
        )
    return pipe_out.right_visual


def process_sample(
    row: dict[str, str],
    args: argparse.Namespace,
    cfg: Any,
    model: Any,
    device: torch.device,
    depth_transform: Compose,
    commit: str | None,
) -> None:
    sample_id = row["sample_view_id"]
    pred_dir = Path(args.output_root) / sample_id
    out_mp4 = pred_dir / "generated_right.mp4"
    expected_frames = min(int(row["frames"]), args.max_frames or int(row["frames"]))
    if args.skip_existing and valid_video(out_mp4, expected_frames):
        append_jsonl(
            Path(args.status_jsonl),
            {"sample_view_id": sample_id, "status": "skipped_existing", "output": str(out_mp4)},
        )
        return

    started = time.time()
    record: dict[str, Any] = {
        "model": "Mono2Stereo",
        "variant": "Mono2StereoMonocularOfficial",
        "benchmark_tier": "G2_unaligned_monocular",
        "metric_validity": "unaligned_diagnostic",
        "geometry_source": "DepthAnythingV2_small",
        "keep_mask_policy": "removed_posthoc_gt_display_mask",
        "sample_view_id": sample_id,
        "sample_id": row["sample_id"],
        "source_view": row["source_view"],
        "target_view": row["target_view"],
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "baseline_json": row["baseline_json"],
        "gt_disparity_npz": row["gt_disparity_npz"],
        "viewpoint_baseline": args.viewpoint_baseline,
        "viewpoint_focal_length": args.viewpoint_focal_length,
        "temporal_policy": "per_frame_independent",
    }

    try:
        pred_dir.mkdir(parents=True, exist_ok=True)
        work_sample = Path(args.work_root) / sample_id
        if args.overwrite_work and work_sample.exists():
            shutil.rmtree(work_sample)
        input_frames = work_sample / "left_frames"
        output_frames = work_sample / "right_frames_native"
        input_frames.mkdir(parents=True, exist_ok=True)
        output_frames.mkdir(parents=True, exist_ok=True)

        n_frames = extract_frames(row["source_rgb"], input_frames, args.max_frames)
        width = int(row["width"])
        height = int(row["height"])

        for frame_idx in range(n_frames):
            frame_path = input_frames / f"frame_{frame_idx:06d}.png"
            right_visual = infer_frame(model, device, frame_path, args, cfg, depth_transform)
            right_native = cv2.resize(
                right_visual,
                (width, height),
                interpolation=cv2.INTER_CUBIC,
            )
            frame_out = output_frames / f"frame_{frame_idx:06d}.png"
            if not cv2.imwrite(str(frame_out), right_native[:, :, ::-1]):
                raise RuntimeError(f"failed to write generated frame: {frame_out}")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        encode_video(output_frames, out_mp4, parse_fps(row["fps"]), n_frames)
        run_info = {
            **record,
            "status": "ok",
            "output": str(out_mp4),
            "frames_written": n_frames,
            "model_repo": args.repo,
            "model_repo_commit": commit,
            "env_python": sys.executable,
            "weights": args.weights,
            "depth_weights": args.depth_weights,
            "base_model": args.base_model,
            "original_config": args.original_config,
            "config": args.config,
            "encoder": args.encoder,
            "seed_per_frame": args.seed,
            "output_resolution": [width, height],
            "model_working_resolution": [args.model_input_width, args.model_input_height],
            "resize_mode": f"stretch_to_{args.model_input_width}x{args.model_input_height}_then_bicubic_to_native",
            "partial_smoke": args.max_frames is not None,
            "elapsed_sec": time.time() - started,
        }
        (pred_dir / "run_info.json").write_text(
            json.dumps(run_info, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        append_jsonl(Path(args.status_jsonl), run_info)
    except Exception as exc:
        record.update({"status": "error", "error": repr(exc), "elapsed_sec": time.time() - started})
        append_jsonl(Path(args.status_jsonl), record)
        raise


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / "projects/Ice_temp/OpenSourceStereoModels/hf_home"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    ensure_pkg_resources_shim()

    rows = filter_rows(load_rows(Path(args.manifest)), args)
    repo = Path(args.repo)
    modules = import_mono2stereo_modules(repo)
    with pushd(repo):
        cfg = modules["recursive_load_config"](args.config)
    depth_transform = build_depth_transform(modules)
    model, device = build_model(args, modules)
    commit = repo_commit(repo)

    for row in rows:
        process_sample(row, args, cfg, model, device, depth_transform, commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
