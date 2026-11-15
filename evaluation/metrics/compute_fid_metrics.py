#!/usr/bin/env python3
"""Compute frame-level FID for StereoGenBench right-view predictions.

The script compares generated right-view frames against the benchmark target
right-view frames. Rows are grouped as seen/unseen and uniform/IPD so the
reported FID does not mix data regimes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg

from release_io import (
    json_dumps,
    machine_provenance,
    safe_manifest_reference,
    safe_path_reference,
)


ROOT = Path(os.environ.get("STEREOGENBENCH_ROOT", Path.cwd())).expanduser().resolve()
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get("STEREOGENBENCH_FID_OUTPUT_ROOT", ROOT / "evaluation_outputs/fid_v1")
).expanduser()

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class VideoPair:
    row: dict[str, str]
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
        return cls(
            n=0,
            total=np.zeros((dim,), dtype=np.float64),
            outer=np.zeros((dim, dim), dtype=np.float64),
        )

    def update(self, features: np.ndarray) -> None:
        if features.size == 0:
            return
        x = features.astype(np.float64, copy=False)
        self.n += int(x.shape[0])
        self.total += x.sum(axis=0)
        self.outer += x.T @ x

    def mean_cov(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n < 2:
            raise ValueError(f"need at least two feature vectors, got {self.n}")
        mean = self.total / float(self.n)
        cov = (self.outer - float(self.n) * np.outer(mean, mean)) / float(self.n - 1)
        return mean, cov

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, n=np.array([self.n], dtype=np.int64), total=self.total, outer=self.outer)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "FeatureStats":
        with np.load(path) as handle:
            return cls(n=int(handle["n"][0]), total=handle["total"], outer=handle["outer"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute StereoGenBench frame FID.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--split", choices=["uniform", "ipd_gaussian", "unseen"], required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for smoke tests.")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--real-cache-root", type=Path, default=None)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--include-machine-provenance",
        action="store_true",
        help=(
            "Opt in to hostname, CUDA visibility, and absolute paths. Default "
            "outputs contain only privacy-safe relative/redacted references."
        ),
    )
    return parser.parse_args()


def read_manifest(path: Path, source_view: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("source_view") == source_view]
    return sorted(rows, key=lambda row: row["sample_view_id"])


def video_info(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"opened": False, "frames": 0}
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"opened": True, "frames": frames}


def group_for_row(split: str, row: dict[str, str]) -> str:
    if split == "uniform":
        return "seen_uniform"
    if split == "ipd_gaussian":
        return "seen_ipd"
    sample_view_id = row.get("sample_view_id", "")
    sample_id = row.get("sample_id", sample_view_id)
    key = sample_id or sample_view_id
    if key.startswith("IPD_Gaussian__") or sample_view_id.startswith("IPD_Gaussian__"):
        return "unseen_ipd"
    if key.startswith("Uniform__") or sample_view_id.startswith("Uniform__"):
        return "unseen_uniform"
    return "unseen_unknown"


def collect_pairs(rows: list[dict[str, str]], args: argparse.Namespace) -> tuple[dict[str, list[VideoPair]], list[dict[str, Any]]]:
    grouped: dict[str, list[VideoPair]] = {}
    missing: list[dict[str, Any]] = []
    for row in rows:
        pred_video = args.pred_root / row["sample_view_id"] / f"generated_{row['target_view']}.mp4"
        target_video = Path(row["target_rgb"])
        if not pred_video.exists() or not target_video.exists():
            missing.append(
                {
                    "sample_view_id": row["sample_view_id"],
                    "pred_video": safe_path_reference(
                        pred_video, args.pred_root, "PRED_ROOT"
                    ),
                    "target_video": safe_manifest_reference(
                        row["target_rgb"], "TARGET_MANIFEST"
                    ),
                    "reason": "missing_prediction_or_target",
                }
            )
            continue
        pred_info = video_info(pred_video)
        target_info = video_info(target_video)
        if not pred_info["opened"] or not target_info["opened"]:
            missing.append(
                {
                    "sample_view_id": row["sample_view_id"],
                    "pred_video": safe_path_reference(
                        pred_video, args.pred_root, "PRED_ROOT"
                    ),
                    "target_video": safe_manifest_reference(
                        row["target_rgb"], "TARGET_MANIFEST"
                    ),
                    "reason": "could_not_open_video",
                }
            )
            continue
        frames = min(int(row["frames"]), int(pred_info["frames"]), int(target_info["frames"]))
        if args.max_frames is not None:
            frames = min(frames, args.max_frames)
        if frames <= 0:
            missing.append(
                {
                    "sample_view_id": row["sample_view_id"],
                    "pred_video": safe_path_reference(
                        pred_video, args.pred_root, "PRED_ROOT"
                    ),
                    "target_video": safe_manifest_reference(
                        row["target_rgb"], "TARGET_MANIFEST"
                    ),
                    "reason": "zero_usable_frames",
                }
            )
            continue
        group = group_for_row(args.split, row)
        grouped.setdefault(group, []).append(VideoPair(row=row, pred_video=pred_video, target_video=target_video, frames=frames))
    return grouped, missing


class InceptionPool3:
    def __init__(self, device: torch.device) -> None:
        try:
            from torchvision.models import Inception_V3_Weights, inception_v3
            from torchvision.models.feature_extraction import (
                create_feature_extractor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "FID requires a torchvision release that provides "
                "Inception_V3_Weights and create_feature_extractor"
            ) from exc
        self.device = device
        weights = Inception_V3_Weights.IMAGENET1K_V1
        model = inception_v3(weights=weights, transform_input=False)
        model.eval().to(device)
        self.extractor = create_feature_extractor(model, return_nodes={"avgpool": "pool3"}).eval().to(device)
        self.mean = IMAGENET_MEAN.to(device)
        self.std = IMAGENET_STD.to(device)

    @torch.inference_mode()
    def __call__(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.empty((0, 2048), dtype=np.float32)
        batch = torch.from_numpy(np.stack(frames, axis=0)).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
        batch = (batch - self.mean) / self.std
        out = self.extractor(batch)["pool3"].flatten(1)
        return out.detach().cpu().numpy().astype(np.float32)


def read_next_rgb(cap: cv2.VideoCapture) -> np.ndarray | None:
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def iter_video_frames(path: Path, max_frames: int, frame_stride: int, width: int, height: int):
    cap = cv2.VideoCapture(str(path))
    try:
        for frame_idx in range(max_frames):
            frame = read_next_rgb(cap)
            if frame is None:
                break
            if frame_idx % frame_stride != 0:
                continue
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)
            yield frame
    finally:
        cap.release()


def stats_for_videos(
    pairs: list[VideoPair],
    which: str,
    extractor: InceptionPool3,
    args: argparse.Namespace,
) -> FeatureStats:
    stats = FeatureStats.empty(2048)
    batch: list[np.ndarray] = []
    for pair in pairs:
        path = pair.target_video if which == "target" else pair.pred_video
        for frame in iter_video_frames(path, pair.frames, args.frame_stride, args.width, args.height):
            batch.append(frame)
            if len(batch) >= args.batch_size:
                stats.update(extractor(batch))
                batch = []
    if batch:
        stats.update(extractor(batch))
    return stats


def group_cache_key(group: str, pairs: list[VideoPair], args: argparse.Namespace) -> str:
    digest = hashlib.sha1()
    digest.update(group.encode("utf-8"))
    digest.update(f"|stride={args.frame_stride}|max={args.max_frames}|size={args.width}x{args.height}".encode("utf-8"))
    for pair in pairs:
        digest.update(f"|{pair.row['sample_view_id']}:{pair.frames}".encode("utf-8"))
    return digest.hexdigest()[:16]


def frechet_distance(real: FeatureStats, fake: FeatureStats, eps: float = 1e-6) -> float:
    mu1, sigma1 = real.mean_cov()
    mu2, sigma2 = fake.mean_cov()
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0], dtype=np.float64) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError("FID covariance square root has significant imaginary component")
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(fid, 0.0)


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
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    args.pred_root = args.pred_root.resolve()
    args.output_root = args.output_root.resolve()
    cache_root = (args.real_cache_root or (args.output_root / "_real_feature_stats")).resolve()

    rows = read_manifest(args.manifest, args.source_view)
    if args.limit is not None:
        rows = rows[: args.limit]
    grouped, missing = collect_pairs(rows, args)
    if missing and not args.allow_partial:
        raise RuntimeError(f"{len(missing)} rows are missing predictions/targets; pass --allow-partial to skip them")

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    extractor = InceptionPool3(device)

    out_variant_dir = args.output_root / args.split / args.model_name / args.variant
    results: list[dict[str, Any]] = []
    for group, pairs in sorted(grouped.items()):
        cache_key = group_cache_key(group, pairs, args)
        real_cache = cache_root / f"{args.split}_{group}_{cache_key}_real.npz"
        if real_cache.exists():
            real_stats = FeatureStats.load(real_cache)
            real_cache_hit = True
        else:
            real_stats = stats_for_videos(pairs, "target", extractor, args)
            real_stats.save(real_cache)
            real_cache_hit = False
        fake_stats = stats_for_videos(pairs, "pred", extractor, args)
        fid = frechet_distance(real_stats, fake_stats)
        results.append(
            {
                "split": args.split,
                "group": group,
                "model_name": args.model_name,
                "variant": args.variant,
                "fid": fid,
                "num_samples": len(pairs),
                "real_frames": real_stats.n,
                "pred_frames": fake_stats.n,
                "frame_stride": args.frame_stride,
                "max_frames": args.max_frames,
                "metric_height": args.height,
                "metric_width": args.width,
                "pred_root": "PRED_ROOT",
                "manifest": safe_path_reference(
                    args.manifest, args.manifest.parent, "MANIFEST"
                ),
                "real_cache": safe_path_reference(
                    real_cache, cache_root, "REAL_CACHE_ROOT"
                ),
                "real_cache_hit": real_cache_hit,
                "timestamp_unix": time.time(),
                **machine_provenance(
                    args.include_machine_provenance,
                    paths={
                        "pred_root": args.pred_root,
                        "manifest": args.manifest,
                        "real_cache": real_cache,
                        "output_root": args.output_root,
                    },
                ),
            }
        )

    out_variant_dir.mkdir(parents=True, exist_ok=True)
    (out_variant_dir / "fid_metrics.json").write_text(
        json_dumps(
            {"results": results, "missing": missing},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_csv(out_variant_dir / "fid_metrics.csv", results)
    if missing:
        (out_variant_dir / "missing_predictions.json").write_text(
            json_dumps(missing, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    print(
        json_dumps(
            {"status": "ok", "results": results, "missing": len(missing)},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
