#!/usr/bin/env python3
"""Compute frame-level FID for flat Stereo4D/Argoverse prediction directories."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path(os.environ.get("STEREOGENBENCH_WORKSPACE", Path(__file__).resolve().parents[2]))
from typing import Any

import cv2
import numpy as np
import torch
from pytorch_fid.inception import InceptionV3
from scipy import linalg


ROOT = WORKSPACE
DEFAULT_OUTPUT_ROOT = ROOT / 'runs/baselines/evaluation/stereo_video_fid_v1_current'


@dataclass
class VideoPair:
    name: str
    pred_video: Path
    target_video: Path
    frames: int


@dataclass
class FeatureStats:
    n: int
    total: np.ndarray
    outer: np.ndarray

    @classmethod
    def empty(cls, dim: int) -> "FeatureStats":
        return cls(0, np.zeros((dim,), dtype=np.float64), np.zeros((dim, dim), dtype=np.float64))

    def update(self, features: np.ndarray) -> None:
        if features.size == 0:
            return
        x = features.astype(np.float64, copy=False)
        self.n += int(x.shape[0])
        self.total += x.sum(axis=0)
        self.outer += x.T @ x

    def mean_cov(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n < 2:
            raise ValueError(f"need at least two features, got {self.n}")
        mean = self.total / float(self.n)
        cov = (self.outer - float(self.n) * np.outer(mean, mean)) / float(self.n - 1)
        return mean, cov


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute FID for Stereo4D/Argoverse flat prediction dirs.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--right-dir", type=Path, default=None)
    parser.add_argument("--pred-name-template", default="{left_name}")
    parser.add_argument("--pred-concat", action="store_true", help="Prediction is left|right SBS; use right half.")
    parser.add_argument("--eval-frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def metadata_path(dataset_root: Path, override: Path | None) -> Path:
    if override is not None:
        return override
    for name in ("metadata_with_caption.csv", "metadata.csv"):
        path = dataset_root / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No metadata csv found under {dataset_root}")


def resolve_dataset_path(dataset_root: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return dataset_root / path


def video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def format_pred_name(template: str, left: Path, right: Path) -> str:
    return template.format(
        left_name=left.name,
        left_stem=left.stem,
        right_name=right.name,
        right_stem=right.stem,
    )


def collect_pairs(args: argparse.Namespace) -> tuple[list[VideoPair], list[dict[str, Any]]]:
    meta = metadata_path(args.dataset_root, args.metadata)
    right_dir = args.right_dir
    if right_dir is None:
        right_dir = args.dataset_root / ("right_gt" if (args.dataset_root / "right_gt").exists() else "right")

    pairs: list[VideoPair] = []
    missing: list[dict[str, Any]] = []
    with meta.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit is not None:
        rows = rows[: args.limit]

    for row in rows:
        left = resolve_dataset_path(args.dataset_root, row["left_path"])
        row_right = resolve_dataset_path(args.dataset_root, row["right_path"])
        target = right_dir / row_right.name if right_dir is not None else row_right
        pred = args.pred_dir / format_pred_name(args.pred_name_template, left, target)
        if not pred.exists() and args.pred_name_template == "{left_name}":
            pred = args.pred_dir / f"{left.stem}.mp4"

        if not pred.exists() or not target.exists():
            missing.append({"sample": left.name, "pred": str(pred), "target": str(target), "reason": "missing"})
            continue
        frames = min(video_frames(pred), video_frames(target), args.eval_frames)
        if frames <= 0:
            missing.append({"sample": left.name, "pred": str(pred), "target": str(target), "reason": "zero_frames"})
            continue
        pairs.append(VideoPair(left.name, pred, target, frames))
    return sorted(pairs, key=lambda x: x.name), missing


class InceptionPool3:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
        self.extractor = InceptionV3([block_idx], normalize_input=True, use_fid_inception=True).eval().to(device)

    @torch.inference_mode()
    def __call__(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.empty((0, 2048), dtype=np.float32)
        batch = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        out = self.extractor(batch)[0].flatten(1)
        return out.detach().cpu().numpy().astype(np.float32)


def iter_frames(path: Path, max_frames: int, width: int, height: int, frame_stride: int, right_half: bool = False):
    cap = cv2.VideoCapture(str(path))
    try:
        for frame_idx in range(max_frames):
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride != 0:
                continue
            if right_half:
                bgr = bgr[:, bgr.shape[1] // 2 :]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (height, width):
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC)
            yield rgb
    finally:
        cap.release()


def stats_for_pairs(
    pairs: list[VideoPair],
    which: str,
    extractor: InceptionPool3,
    args: argparse.Namespace,
) -> FeatureStats:
    stats = FeatureStats.empty(2048)
    batch: list[np.ndarray] = []
    for pair in pairs:
        path = pair.target_video if which == "target" else pair.pred_video
        right_half = which == "pred" and args.pred_concat
        for frame in iter_frames(path, pair.frames, args.width, args.height, args.frame_stride, right_half):
            batch.append(frame)
            if len(batch) >= args.batch_size:
                stats.update(extractor(batch))
                batch = []
    if batch:
        stats.update(extractor(batch))
    return stats


def frechet_distance(real: FeatureStats, fake: FeatureStats, eps: float = 1e-6) -> float:
    mu1, sigma1 = real.mean_cov()
    mu2, sigma2 = fake.mean_cov()
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0], dtype=np.float64) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return max(float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean)), 0.0)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def main() -> int:
    args = parse_args()
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    pairs, missing = collect_pairs(args)
    if missing and not args.allow_partial:
        raise RuntimeError(f"{len(missing)} rows are missing; pass --allow-partial to skip them")
    if not pairs:
        raise RuntimeError("No usable prediction/target pairs")

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    extractor = InceptionPool3(device)
    real = stats_for_pairs(pairs, "target", extractor, args)
    fake = stats_for_pairs(pairs, "pred", extractor, args)
    result = {
        "dataset": args.dataset_name or args.dataset_root.name,
        "model_name": args.model_name,
        "variant": args.variant,
        "fid": frechet_distance(real, fake),
        "num_samples": len(pairs),
        "missing_predictions": len(missing),
        "real_frames": real.n,
        "pred_frames": fake.n,
        "eval_frames": args.eval_frames,
        "frame_stride": args.frame_stride,
        "metric_height": args.height,
        "metric_width": args.width,
        "fid_backend": "pytorch-fid InceptionV3 fid_weights pool3",
        "pred_concat": args.pred_concat,
        "pred_name_template": args.pred_name_template,
        "dataset_root": str(args.dataset_root.resolve()),
        "pred_dir": str(args.pred_dir.resolve()),
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "timestamp_unix": time.time(),
    }
    out_dir = args.output_root / result["dataset"] / args.model_name / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fid_metrics.json").write_text(
        json.dumps({"result": result, "missing": missing}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_csv(out_dir / "fid_metrics.csv", [result])
    print(json.dumps({"status": "ok", "result": result, "missing": len(missing)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
