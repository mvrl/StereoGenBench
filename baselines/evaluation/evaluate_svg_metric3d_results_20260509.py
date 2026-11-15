#!/usr/bin/env python3
"""Evaluate SVG+Metric3D results and write table rows with FID."""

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
from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path(os.environ.get("STEREOGENBENCH_WORKSPACE", Path(__file__).resolve().parents[2]))
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.models.feature_extraction import create_feature_extractor


ROOT = WORKSPACE
DATASETS = {
    "stereo4d": ROOT / 'data/stereo_video/Stereo4D_EVAL',
    "argoverse": ROOT / 'data/stereo_video/Argoverse_eval',
}
METRICS_SCRIPT = ROOT / 'third_party/MetricSVG/eval_stereo_metrics.py'
OUT_DIR = ROOT / 'runs/baselines/evaluation/svg_metric3d_20260509'

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class Pair:
    name: str
    pred: Path
    target: Path
    frames: int


class InceptionPool3:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        model.eval().to(device)
        self.extractor = create_feature_extractor(model, return_nodes={"avgpool": "pool3"}).eval().to(device)
        self.mean = IMAGENET_MEAN.to(device)
        self.std = IMAGENET_STD.to(device)

    @torch.inference_mode()
    def __call__(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.empty((0, 2048), dtype=np.float32)
        batch = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
        batch = (batch - self.mean) / self.std
        out = self.extractor(batch)["pool3"].flatten(1)
        return out.detach().cpu().numpy().astype(np.float32)


@dataclass
class FeatureStats:
    n: int
    total: np.ndarray
    outer: np.ndarray

    @classmethod
    def empty(cls) -> "FeatureStats":
        return cls(0, np.zeros((2048,), dtype=np.float64), np.zeros((2048, 2048), dtype=np.float64))

    def update(self, feats: np.ndarray) -> None:
        if feats.size == 0:
            return
        x = feats.astype(np.float64, copy=False)
        self.n += x.shape[0]
        self.total += x.sum(axis=0)
        self.outer += x.T @ x

    def mean_cov(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n < 2:
            raise ValueError(f"need at least two feature vectors, got {self.n}")
        mean = self.total / self.n
        cov = (self.outer - self.n * np.outer(mean, mean)) / (self.n - 1)
        return mean, cov


def read_metadata(dataset_root: Path) -> list[dict[str, str]]:
    path = dataset_root / "metadata.csv"
    if not path.exists():
        path = dataset_root / "metadata_with_caption.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frames


def collect_pairs(dataset: str, variant: str, max_frames: int) -> list[Pair]:
    dataset_root = DATASETS[dataset]
    pred_dir = dataset_root / "svg_metric3d_runs" / variant / "pred_sbs"
    rows = read_metadata(dataset_root)
    pairs: list[Pair] = []
    for row in rows:
        left = Path(row["left_path"])
        target = Path(row["right_path"])
        pred = pred_dir / left.name
        if not pred.exists() or not target.exists():
            continue
        frames = min(video_frames(pred), video_frames(target), max_frames)
        if frames > 0:
            pairs.append(Pair(left.name, pred, target, frames))
    pairs.sort(key=lambda x: x.name)
    return pairs


def iter_frames(path: Path, frames: int, width: int, height: int, *, right_half: bool = False):
    cap = cv2.VideoCapture(str(path))
    try:
        for _ in range(frames):
            ok, bgr = cap.read()
            if not ok:
                break
            if right_half:
                bgr = bgr[:, bgr.shape[1] // 2 :]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (height, width):
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC)
            yield rgb
    finally:
        cap.release()


def stats_for_pairs(pairs: list[Pair], extractor: InceptionPool3, width: int, height: int, batch_size: int, which: str) -> FeatureStats:
    stats = FeatureStats.empty()
    batch: list[np.ndarray] = []
    for pair in pairs:
        path = pair.target if which == "target" else pair.pred
        right_half = which == "pred"
        for frame in iter_frames(path, pair.frames, width, height, right_half=right_half):
            batch.append(frame)
            if len(batch) >= batch_size:
                stats.update(extractor(batch))
                batch = []
    if batch:
        stats.update(extractor(batch))
    return stats


def frechet(real: FeatureStats, fake: FeatureStats, eps: float = 1e-6) -> float:
    mu1, sig1 = real.mean_cov()
    mu2, sig2 = fake.mean_cov()
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sig1 @ sig2, disp=False)
    if not np.isfinite(covmean).all():
        covmean = linalg.sqrtm((sig1 + np.eye(sig1.shape[0]) * eps) @ (sig2 + np.eye(sig2.shape[0]) * eps))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return max(float(diff @ diff + np.trace(sig1 + sig2 - 2.0 * covmean)), 0.0)


def run_metrics(dataset: str, variant: str, eval_frames: int, metrics_py: Path, force: bool) -> Path:
    dataset_root = DATASETS[dataset]
    run_root = dataset_root / "svg_metric3d_runs" / variant
    pred_dir = run_root / "pred_sbs"
    out_json = run_root / "eval_metric3d.json"
    if out_json.exists() and not force:
        return out_json
    right_dir = dataset_root / "right_gt"
    if not right_dir.exists():
        right_dir = dataset_root / "right"
    cmd = [
        str(metrics_py),
        str(METRICS_SCRIPT),
        "--dataset_path",
        str(dataset_root),
        "--left_dir",
        str(dataset_root / "left"),
        "--right_dir",
        str(right_dir),
        "--pred_dir",
        str(pred_dir),
        "--use_pred_names",
        "--pred_concat",
        "--eval_frames",
        str(eval_frames),
        "--target_height",
        "480",
        "--target_width",
        "832",
        "--metrics",
        "patch_psnr",
        "psnr",
        "ssim",
        "lpips",
        "e_match",
        "temp_err",
        "--out",
        str(out_json),
        "--skip_existing",
    ]
    print("[metrics]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out_json


def mean_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [row.get(key) for row in rows]
    vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def evaluate_dataset(args: argparse.Namespace, dataset: str, extractor: InceptionPool3, device: torch.device) -> dict[str, Any]:
    metrics_json = run_metrics(dataset, args.variant, args.eval_frames, args.metrics_py, args.force_metrics)
    rows = json.loads(metrics_json.read_text())
    pairs = collect_pairs(dataset, args.variant, args.eval_frames)
    if not pairs:
        raise RuntimeError(f"No prediction/target pairs for {dataset}")
    real = stats_for_pairs(pairs, extractor, args.fid_width, args.fid_height, args.batch_size, "target")
    fake = stats_for_pairs(pairs, extractor, args.fid_width, args.fid_height, args.batch_size, "pred")
    fid = frechet(real, fake)
    result = {
        "dataset": dataset,
        "method": "SVG+Metric3D",
        "condition": "Metric3D Depth + Baseline",
        "num_videos": len(pairs),
        "psnr": mean_metric(rows, "psnr"),
        "ssim": mean_metric(rows, "ssim"),
        "lpips": mean_metric(rows, "lpips"),
        "e_match": mean_metric(rows, "e_match"),
        "p_psnr": mean_metric(rows, "patch_psnr"),
        "sd": mean_metric(rows, "temp_err"),
        "fid": fid,
        "fid_real_frames": real.n,
        "fid_pred_frames": fake.n,
        "metrics_json": str(metrics_json),
        "pred_root": str(DATASETS[dataset] / "svg_metric3d_runs" / args.variant / "pred_sbs"),
        "host": socket.gethostname(),
        "device": str(device),
        "timestamp_unix": time.time(),
    }
    return result


def write_tables(results: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "svg_metric3d_summary.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    md_lines = [
        "# SVG + Metric3D SOTA Rows",
        "",
        "| Dataset | Method | Condition | PSNR | SSIM | LPIPS | E_Match | P-PSNR | SD | FID |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        md_lines.append(
            "| {dataset} | {method} | {condition} | {psnr} | {ssim} | {lpips} | {e_match} | {p_psnr} | {sd} | {fid} |".format(
                dataset=row["dataset"],
                method=row["method"],
                condition=row["condition"],
                psnr=fmt(row["psnr"], 2),
                ssim=fmt(row["ssim"], 3),
                lpips=fmt(row["lpips"], 3),
                e_match=fmt(row["e_match"], 1),
                p_psnr=fmt(row["p_psnr"], 1),
                sd=fmt(row["sd"], 3),
                fid=fmt(row["fid"], 2),
            )
        )
    (out_dir / "svg_metric3d_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = [
        "% Auto-generated SVG+Metric3D rows",
        "% Columns: Method & Condition & PSNR & SSIM & LPIPS & E_Match & P-PSNR & SD & FID",
    ]
    for row in results:
        tex_lines.append(
            "SVG+Metric3D & Metric3D Depth + Baseline & {psnr} & {ssim} & {lpips} & {e_match} & {p_psnr} & {sd} & {fid} \\\\".format(
                psnr=fmt(row["psnr"], 1),
                ssim=fmt(row["ssim"], 3),
                lpips=fmt(row["lpips"], 3),
                e_match=fmt(row["e_match"], 1),
                p_psnr=fmt(row["p_psnr"], 1),
                sd=fmt(row["sd"], 3),
                fid=fmt(row["fid"], 1),
            )
        )
    (out_dir / "svg_metric3d_table_rows.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=["stereo4d", "argoverse"], default=["stereo4d", "argoverse"])
    parser.add_argument("--variant", default="metric3d_vit_small")
    parser.add_argument("--metrics-py", type=Path, default=Path(os.environ.get("METRICS_PY", sys.executable)))
    parser.add_argument("--eval-frames", type=int, default=81)
    parser.add_argument("--fid-height", type=int, default=480)
    parser.add_argument("--fid-width", type=int, default=832)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--force-metrics", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    extractor = InceptionPool3(device)
    results = [evaluate_dataset(args, dataset, extractor, device) for dataset in args.datasets]
    write_tables(results, args.out_dir)
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
