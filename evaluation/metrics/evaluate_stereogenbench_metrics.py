#!/usr/bin/env python3
"""Full StereoGenBench metrics for generated right-view videos.

Metrics:
  - PSNR, SSIM, LPIPS: right_pred vs right_gt.
  - E_Match: DeDoDe matchability error comparing (left, right_gt) vs (left, right_pred).
  - P-PSNR: patch search PSNR on (left, right_pred).
  - SD-GT: FoundationStereo(left, right_pred) aligned to synthetic GT disparity.
  - SD-FS: FoundationStereo(left, right_pred) aligned to FoundationStereo(left, right_gt).

The primary SD for StereoGenBench should be SD-GT because the dataset has synthetic
ground-truth disparity. SD-FS is kept for compatibility with the provided
compute_disp_sd_metric.tar protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metric_contracts import (
    EMATCH_CONTAINMENT_DEFINITION,
    EMATCH_DEFAULT_SCORE,
    EMATCH_EMPTY_SET_SEMANTICS,
    METRIC_CONTRACT_VERSION,
    aggregate_psnr,
    ematch_set_error,
    psnr_record_complete,
    psnr_uint8,
    requires_gt_disparity,
    resolve_dataset_path,
    ssim_uint8,
)
from release_io import (
    json_dumps,
    machine_provenance,
    redact_text,
    safe_manifest_reference,
    safe_path_reference,
    to_json_safe,
)


ROOT = Path(os.environ.get("STEREOGENBENCH_ROOT", Path.cwd())).expanduser().resolve()
DEFAULT_MANIFEST = Path(
    os.environ.get(
        "STEREOGENBENCH_DEFAULT_MANIFEST",
        ROOT / "evaluation/manifests/uniform_left_right_views.csv",
    )
).expanduser()
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get(
        "STEREOGENBENCH_METRICS_OUTPUT_ROOT",
        ROOT / "evaluation_outputs/metrics_v2_full",
    )
).expanduser()
DEFAULT_FS_ROOT = Path(os.environ.get("FOUNDATION_STEREO_ROOT", ROOT / "external/FoundationStereo")).expanduser()
DEFAULT_FS_CKPT = Path(
    os.environ.get(
        "FOUNDATION_STEREO_CKPT",
        DEFAULT_FS_ROOT / "pretrained_models/11-33-40/model_best_bp2.pth",
    )
).expanduser()
DEFAULT_FS_CFG = Path(
    os.environ.get(
        "FOUNDATION_STEREO_CFG",
        DEFAULT_FS_ROOT / "pretrained_models/11-33-40/cfg.yaml",
    )
).expanduser()
DEFAULT_DATASET_ROOT = os.environ.get("STEREOGENBENCH_DATASET_ROOT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate full StereoGenBench metrics.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(DEFAULT_DATASET_ROOT).expanduser() if DEFAULT_DATASET_ROOT else None,
        help=(
            "Dataset root used to resolve relative media paths in current-release "
            "manifests. Alternatively set STEREOGENBENCH_DATASET_ROOT."
        ),
    )
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument(
        "--metric-validity",
        choices=["target_view_aligned", "oracle_geometry", "scale_calibrated", "unaligned_diagnostic"],
        default="target_view_aligned",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--status-jsonl", type=Path, default=None)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--sample-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--border", type=int, default=3)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--allow-missing-predictions", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["psnr", "ssim"],
        choices=["psnr", "ssim", "lpips", "ematch", "p_psnr", "sd_gt", "sd_fs"],
        help=(
            "Metrics to compute. The default is the dependency-light PSNR/SSIM "
            "pair; learned metrics and sd_gt must be requested explicitly."
        ),
    )
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--patch-stride", type=int, default=None)
    parser.add_argument("--min-disp", type=int, default=2)
    parser.add_argument("--max-disp", type=int, default=48)
    parser.add_argument("--ematch-top-k", type=int, default=2048)
    parser.add_argument("--ematch-ratio", type=float, default=0.9)
    parser.add_argument("--ematch-pixel-tol", type=float, default=2.0)
    parser.add_argument("--ematch-no-mutual", action="store_true")
    parser.add_argument(
        "--ematch-score",
        choices=["jaccard", "dice", "containment", "gt_recall", "pred_precision"],
        default=EMATCH_DEFAULT_SCORE,
        help=(
            "Set-distance score used for EMatch. Submitted StereoGenBench tables "
            "use containment; jaccard remains available as an explicit sensitivity "
            "score."
        ),
    )
    parser.add_argument("--fs-root", type=Path, default=DEFAULT_FS_ROOT)
    parser.add_argument("--fs-ckpt", type=Path, default=DEFAULT_FS_CKPT)
    parser.add_argument("--fs-cfg", type=Path, default=DEFAULT_FS_CFG)
    parser.add_argument("--save-frame-metrics", action="store_true")
    parser.add_argument(
        "--include-machine-provenance",
        action="store_true",
        help=(
            "Opt in to recording hostname, CUDA visibility, and absolute paths. "
            "Default outputs contain only privacy-safe relative/redacted references."
        ),
    )
    return parser.parse_args()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json_dumps(record, sort_keys=True) + "\n")


def load_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    with args.manifest.open("r", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("source_view") == args.source_view]
    rows = sorted(rows, key=lambda row: row["sample_view_id"])
    if args.sample_id:
        wanted: set[str] = set()
        for value in args.sample_id:
            wanted.update(part.strip() for part in value.split(",") if part.strip())
        rows = [row for row in rows if row["sample_view_id"] in wanted or row.get("sample_id") in wanted]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def video_info(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"opened": False, "frames": 0, "width": 0, "height": 0, "fps": 0.0}
    info = {
        "opened": True,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
    }
    cap.release()
    return info


def read_next_rgb(cap: cv2.VideoCapture) -> np.ndarray | None:
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def resize_rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[:2] == (height, width):
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)


def load_disparity(path: Path) -> np.ndarray:
    with np.load(path) as handle:
        key = "disp_gt" if "disp_gt" in handle.files else handle.files[0]
        disp = handle[key].astype(np.float32)
    if disp.ndim != 3:
        raise ValueError(f"expected T,H,W disparity in {path}, got {disp.shape}")
    return np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)


def resize_disparity(disp: np.ndarray, width: int, height: int, source_width: int) -> np.ndarray:
    out = cv2.resize(disp.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    return out * (float(width) / float(source_width))


def finite_mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return float(np.mean(clean))


def finite_stats(values: list[float | None]) -> dict[str, float | int | None]:
    clean = np.array([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if clean.size == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(clean.size),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=0)),
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


class LpipsMetric:
    def __init__(self, net: str, device: torch.device) -> None:
        import lpips

        self.device = device
        self.loss = lpips.LPIPS(net=net).to(device).eval()

    def __call__(self, pred: np.ndarray, target: np.ndarray) -> float:
        pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float()
        target_t = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).float()
        pred_t = (pred_t / 127.5 - 1.0).to(self.device)
        target_t = (target_t / 127.5 - 1.0).to(self.device)
        with torch.inference_mode():
            value = self.loss(pred_t, target_t)
        return float(value.detach().cpu().item())


def patch_psnr_frame(
    left: np.ndarray,
    right: np.ndarray,
    device: torch.device,
    patch: int,
    stride: int | None,
    min_disp: int,
    max_disp: int,
    eps: float = 1e-10,
) -> float:
    stride = patch if stride is None else stride
    left_t = torch.from_numpy(left).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    right_t = torch.from_numpy(right).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    _, _, height, width = left_t.shape
    if height < patch or width < patch:
        return float("nan")

    left_unf = F.unfold(left_t, kernel_size=patch, stride=stride)
    n_h = (height - patch) // stride + 1
    n_w = (width - patch) // stride + 1
    patch_x = torch.arange(n_w, device=device) * stride
    patch_x = patch_x.repeat(n_h)
    best_mse = torch.full((left_unf.shape[2],), float("inf"), device=device)

    for disp in range(min_disp, max_disp + 1):
        right_shift = F.pad(right_t, (disp, 0, 0, 0))[:, :, :, :width]
        right_unf = F.unfold(right_shift, kernel_size=patch, stride=stride)
        valid = patch_x >= disp
        if torch.any(valid):
            mse = ((left_unf[:, :, valid] - right_unf[:, :, valid]) ** 2).mean(dim=1).squeeze(0)
            best_mse[valid] = torch.minimum(best_mse[valid], mse)

    mask = torch.isfinite(best_mse)
    if not torch.any(mask):
        return float("nan")
    mean_mse = best_mse[mask].clamp(min=eps).mean()
    return float((10.0 * torch.log10(1.0 / mean_mse)).detach().cpu().item())


class MatchabilityMetric:
    def __init__(
        self,
        device: torch.device,
        top_k: int,
        ratio: float,
        pixel_tol: float,
        use_mutual: bool,
        score: str,
    ) -> None:
        from kornia.feature import DeDoDe

        self.device = device
        self.top_k = top_k
        self.ratio = ratio
        self.pixel_tol = pixel_tol
        self.use_mutual = use_mutual
        self.score = score
        self.model = DeDoDe.from_pretrained(
            detector_weights="L-upright",
            descriptor_weights="B-upright",
        ).to(device).eval()

    @staticmethod
    def to_tensor(img: np.ndarray, device: torch.device) -> torch.Tensor:
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    @torch.inference_mode()
    def _match_right(self, kp_l: torch.Tensor, desc_l: torch.Tensor, right_img: torch.Tensor) -> set[int]:
        out_r = self.model(right_img, n=self.top_k)
        kp_r, desc_r = out_r[0][0], out_r[2][0]
        desc_l_n = F.normalize(desc_l, dim=-1)
        desc_r_n = F.normalize(desc_r, dim=-1)
        dist = torch.cdist(desc_l_n, desc_r_n)
        if dist.shape[1] == 0:
            return set()
        if dist.shape[1] >= 2:
            vals, idx = dist.topk(k=2, largest=False, dim=1)
            idx1 = idx[:, 0]
            ratio_ok = (vals[:, 0] / (vals[:, 1] + 1e-8)) < self.ratio
        else:
            idx1 = dist.argmin(dim=1)
            ratio_ok = torch.ones(dist.shape[0], device=self.device, dtype=torch.bool)

        if self.use_mutual:
            idx_l_of_r = dist.argmin(dim=0)
            mutual_ok = idx_l_of_r[idx1] == torch.arange(dist.shape[0], device=self.device)
        else:
            mutual_ok = torch.ones_like(ratio_ok, dtype=torch.bool)

        y_ok = torch.abs(kp_l[:, 1] - kp_r[idx1][:, 1]) < self.pixel_tol
        ok = ratio_ok & mutual_ok & y_ok
        return set(torch.where(ok)[0].detach().cpu().tolist())

    def _score_sets(self, m_gt: set[int], m_pred: set[int]) -> dict[str, float | int | str | None]:
        return ematch_set_error(m_gt, m_pred, score=self.score)

    @torch.inference_mode()
    def __call__(self, left: np.ndarray, gt_right: np.ndarray, pred_right: np.ndarray) -> dict[str, float | int | str | None]:
        left_t = self.to_tensor(left, self.device)
        gt_t = self.to_tensor(gt_right, self.device)
        pred_t = self.to_tensor(pred_right, self.device)
        out_l = self.model(left_t, n=self.top_k)
        kp_l, desc_l = out_l[0][0], out_l[2][0]
        if kp_l.numel() == 0:
            score_row = ematch_set_error(set(), set(), score=self.score)
            score_row.update({"m_gt": 0, "m_pred": 0})
            return score_row
        m_gt = self._match_right(kp_l, desc_l, gt_t)
        m_pred = self._match_right(kp_l, desc_l, pred_t)
        score_row = self._score_sets(m_gt, m_pred)
        score_row.update({"m_gt": len(m_gt), "m_pred": len(m_pred)})
        return score_row


def affine_align(src: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(src) & np.isfinite(target)
    if not mask.any():
        return 1.0, 0.0
    s = src[mask].astype(np.float64)
    t = target[mask].astype(np.float64)
    var = float(np.var(s))
    if var < 1e-8:
        return 1.0, float(np.mean(t) - np.mean(s))
    cov = float(np.mean((s - s.mean()) * (t - t.mean())))
    a = cov / var
    b = float(t.mean() - a * s.mean())
    return float(a), b


def disparity_compare(pred: np.ndarray, target: np.ndarray) -> dict[str, float | None]:
    a, b = affine_align(pred, target)
    aligned = a * pred + b
    err = np.abs(aligned - target)
    finite = err[np.isfinite(err)]
    if finite.size == 0:
        return {"disp_err": None, "sd": None, "a": a, "b": b}
    return {"disp_err": float(np.mean(finite)), "sd": float(abs(a - 1.0)), "a": a, "b": b}


class FoundationStereoMetric:
    def __init__(self, fs_root: Path, ckpt: Path, cfg: Path, device: torch.device) -> None:
        from omegaconf import OmegaConf

        self.fs_root = fs_root
        self.ckpt = ckpt
        self.cfg = cfg
        self.device = device
        if not ckpt.exists() or not cfg.exists():
            raise FileNotFoundError(f"FoundationStereo checkpoint/cfg missing: {ckpt}, {cfg}")
        sys.path.insert(0, str(fs_root))
        from core.foundation_stereo import FoundationStereo
        from core.utils.utils import InputPadder

        self.InputPadder = InputPadder
        cfg_obj = OmegaConf.load(cfg)
        cfg_obj.setdefault("vit_size", "vits")
        cfg_obj.setdefault("valid_iters", 24)
        cfg_obj.setdefault("hiera", 0)
        cfg_obj.setdefault("scale", 1.0)
        self.args = OmegaConf.create(cfg_obj)
        self.model = FoundationStereo(self.args).to(device)
        state = torch.load(ckpt, map_location=device)
        state = state["model"] if isinstance(state, dict) and "model" in state else state
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        img0 = torch.from_numpy(left).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        img1 = torch.from_numpy(right).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        padder = self.InputPadder(img0.shape, divis_by=32, force_square=False)
        img0, img1 = padder.pad(img0, img1)
        use_amp = bool(getattr(self.args, "mixed_precision", False))
        with torch.cuda.amp.autocast(enabled=use_amp):
            if getattr(self.args, "hiera", 0):
                disp = self.model.run_hierachical(img0, img1, iters=self.args.valid_iters, test_mode=True, small_ratio=0.5)
            else:
                disp = self.model.forward(img0, img1, iters=self.args.valid_iters, test_mode=True)
        disp = padder.unpad(disp.float())
        return disp[0, 0].detach().cpu().numpy().astype(np.float32)


def requested_done(record: dict[str, Any], metrics: set[str], ematch_score: str) -> bool:
    required: list[str] = []
    if "psnr" in metrics:
        if not psnr_record_complete(record):
            return False
    if "ssim" in metrics:
        required.append("ssim")
    if "lpips" in metrics:
        required.append("lpips")
    if "ematch" in metrics:
        required.append("e_match")
        if record.get("e_match_score", EMATCH_DEFAULT_SCORE) != ematch_score:
            return False
    if "p_psnr" in metrics:
        required.append("p_psnr")
    if requires_gt_disparity(metrics):
        required.append("sd_gt")
    if "sd_fs" in metrics:
        required.append("sd_fs")
    return all(record.get(key) is not None for key in required)


def evaluate_sample(
    row: dict[str, str],
    args: argparse.Namespace,
    device: torch.device,
    lpips_metric: LpipsMetric | None,
    match_metric: MatchabilityMetric | None,
    fs_metric: FoundationStereoMetric | None,
) -> dict[str, Any]:
    sample_view_id = row["sample_view_id"]
    pred_video = args.pred_root / sample_view_id / f"generated_{row['target_view']}.mp4"
    left_video = resolve_dataset_path(row["source_rgb"], args.dataset_root, "source_rgb")
    target_video = resolve_dataset_path(row["target_rgb"], args.dataset_root, "target_rgb")
    if not pred_video.exists():
        raise FileNotFoundError(f"missing prediction: {pred_video}")
    if not left_video.exists() or not target_video.exists():
        raise FileNotFoundError(f"missing left/target: {left_video}, {target_video}")

    pred_info = video_info(pred_video)
    left_info = video_info(left_video)
    target_info = video_info(target_video)
    if not pred_info["opened"] or not left_info["opened"] or not target_info["opened"]:
        raise RuntimeError(f"could not open videos for {sample_view_id}")

    left_cap = cv2.VideoCapture(str(left_video))
    target_cap = cv2.VideoCapture(str(target_video))
    pred_cap = cv2.VideoCapture(str(pred_video))

    metrics = set(args.metrics)
    gt_disp_all: np.ndarray | None = None
    gt_disparity_value = row.get("gt_disparity_npz", "")
    if "sd_gt" in metrics:
        gt_disparity_path = resolve_dataset_path(
            gt_disparity_value,
            args.dataset_root,
            "gt_disparity_npz",
        )
        if not gt_disparity_path.is_file():
            raise FileNotFoundError(
                f"sd_gt requested but prepared disparity is missing: "
                f"{gt_disparity_path}"
            )
        gt_disp_all = load_disparity(gt_disparity_path)
    psnr_values: list[float | None] = []
    ssim_values: list[float | None] = []
    lpips_values: list[float | None] = []
    ppsnr_values: list[float | None] = []
    ematch_values: list[float | None] = []
    ematch_gt_counts: list[float | None] = []
    ematch_pred_counts: list[float | None] = []
    ematch_inter_counts: list[float | None] = []
    ematch_union_counts: list[float | None] = []
    sd_gt_values: list[float | None] = []
    sd_fs_values: list[float | None] = []
    disp_err_gt_values: list[float | None] = []
    disp_err_fs_values: list[float | None] = []
    a_gt_values: list[float | None] = []
    b_gt_values: list[float | None] = []
    a_fs_values: list[float | None] = []
    b_fs_values: list[float | None] = []
    frame_metrics: list[dict[str, Any]] = []
    frames_seen = 0
    frames_evaluated = 0

    try:
        frame_limits = [
            int(row["frames"]),
            left_info["frames"],
            target_info["frames"],
            pred_info["frames"],
        ]
        if gt_disp_all is not None:
            frame_limits.append(gt_disp_all.shape[0])
        max_available = min(frame_limits)
        max_frames = min(max_available, args.max_frames) if args.max_frames is not None else max_available
        while frames_seen < max_frames:
            left = read_next_rgb(left_cap)
            target = read_next_rgb(target_cap)
            pred = read_next_rgb(pred_cap)
            if left is None or target is None or pred is None:
                break
            frame_idx = frames_seen
            frames_seen += 1
            if frame_idx % args.frame_stride != 0:
                continue

            left_r = resize_rgb(left, args.width, args.height)
            target_r = resize_rgb(target, args.width, args.height)
            pred_r = resize_rgb(pred, args.width, args.height)
            frame_row: dict[str, Any] = {"frame": frame_idx}

            if "psnr" in metrics:
                value = psnr_uint8(pred_r, target_r)
                psnr_values.append(value)
                frame_row["psnr"] = None if math.isinf(value) else value
                frame_row["psnr_is_infinite"] = bool(math.isinf(value))
            if "ssim" in metrics:
                value = ssim_uint8(pred_r, target_r)
                ssim_values.append(value)
                frame_row["ssim"] = value
            if "lpips" in metrics and lpips_metric is not None:
                value = lpips_metric(pred_r, target_r)
                lpips_values.append(value)
                frame_row["lpips"] = value
            if "p_psnr" in metrics:
                value = patch_psnr_frame(
                    left_r,
                    pred_r,
                    device=device,
                    patch=args.patch_size,
                    stride=args.patch_stride,
                    min_disp=args.min_disp,
                    max_disp=args.max_disp,
                )
                ppsnr_values.append(value)
                frame_row["p_psnr"] = value
            if "ematch" in metrics and match_metric is not None:
                match_row = match_metric(left_r, target_r, pred_r)
                ematch_values.append(match_row["e_match"])
                ematch_gt_counts.append(match_row["m_gt"])
                ematch_pred_counts.append(match_row["m_pred"])
                ematch_inter_counts.append(match_row["m_inter"])
                ematch_union_counts.append(match_row["m_union"])
                frame_row.update(match_row)
            if fs_metric is not None and ("sd_gt" in metrics or "sd_fs" in metrics):
                disp_pred = fs_metric(left_r, pred_r)
                if "sd_gt" in metrics:
                    assert gt_disp_all is not None
                    disp_gt = resize_disparity(
                        gt_disp_all[min(frame_idx, gt_disp_all.shape[0] - 1)],
                        args.width,
                        args.height,
                        source_width=int(row["width"]),
                    )
                    comp = disparity_compare(disp_pred, disp_gt)
                    sd_gt_values.append(comp["sd"])
                    disp_err_gt_values.append(comp["disp_err"])
                    a_gt_values.append(comp["a"])
                    b_gt_values.append(comp["b"])
                    frame_row["sd_gt"] = comp["sd"]
                    frame_row["disp_err_gt"] = comp["disp_err"]
                    frame_row["a_gt"] = comp["a"]
                    frame_row["b_gt"] = comp["b"]
                if "sd_fs" in metrics:
                    disp_gt_fs = fs_metric(left_r, target_r)
                    comp = disparity_compare(disp_pred, disp_gt_fs)
                    sd_fs_values.append(comp["sd"])
                    disp_err_fs_values.append(comp["disp_err"])
                    a_fs_values.append(comp["a"])
                    b_fs_values.append(comp["b"])
                    frame_row["sd_fs"] = comp["sd"]
                    frame_row["disp_err_fs"] = comp["disp_err"]
                    frame_row["a_fs"] = comp["a"]
                    frame_row["b_fs"] = comp["b"]

            frames_evaluated += 1
            if args.save_frame_metrics:
                frame_metrics.append(frame_row)
    finally:
        left_cap.release()
        target_cap.release()
        pred_cap.release()

    if frames_evaluated == 0:
        raise RuntimeError(f"no frames evaluated for {sample_view_id}")

    psnr_summary = aggregate_psnr(psnr_values)
    record: dict[str, Any] = {
        "status": "ok",
        "model_name": args.model_name,
        "variant": args.variant,
        "metric_validity": args.metric_validity,
        "sample_view_id": sample_view_id,
        "sample_id": row["sample_id"],
        "map_name": row["map_name"],
        "scene_name": row["scene_name"],
        "prediction": safe_path_reference(
            pred_video, args.pred_root, "PRED_ROOT"
        ),
        "left_rgb": safe_path_reference(
            left_video, args.dataset_root, "DATASET_ROOT"
        ),
        "target_rgb": safe_path_reference(
            target_video, args.dataset_root, "DATASET_ROOT"
        ),
        "gt_disparity_npz": safe_manifest_reference(gt_disparity_value),
        "frames_expected": int(row["frames"]),
        "frames_evaluated": frames_evaluated,
        "frame_stride": args.frame_stride,
        "max_frames": args.max_frames,
        "metric_height": args.height,
        "metric_width": args.width,
        "pred_frames": pred_info["frames"],
        "left_frames": left_info["frames"],
        "target_frames": target_info["frames"],
        **psnr_summary,
        "ssim": finite_mean(ssim_values),
        "lpips": finite_mean(lpips_values),
        "p_psnr": finite_mean(ppsnr_values),
        "e_match": finite_mean(ematch_values),
        "e_match_m_gt_mean": finite_mean(ematch_gt_counts),
        "e_match_m_pred_mean": finite_mean(ematch_pred_counts),
        "e_match_m_inter_mean": finite_mean(ematch_inter_counts),
        "e_match_m_union_mean": finite_mean(ematch_union_counts),
        "e_match_score": args.ematch_score if match_metric is not None else None,
        "e_match_definition": (
            EMATCH_CONTAINMENT_DEFINITION
            if match_metric is not None and args.ematch_score == "containment"
            else None
        ),
        "e_match_empty_set_semantics": (
            EMATCH_EMPTY_SET_SEMANTICS if match_metric is not None else None
        ),
        "sd": finite_mean(sd_gt_values),
        "sd_gt": finite_mean(sd_gt_values),
        "sd_fs": finite_mean(sd_fs_values),
        "disp_err_gt": finite_mean(disp_err_gt_values),
        "disp_err_fs": finite_mean(disp_err_fs_values),
        "a_gt_mean": finite_mean(a_gt_values),
        "b_gt_mean": finite_mean(b_gt_values),
        "a_fs_mean": finite_mean(a_fs_values),
        "b_fs_mean": finite_mean(b_fs_values),
        "sd_gt_stats": finite_stats(sd_gt_values),
        "sd_fs_stats": finite_stats(sd_fs_values),
        "lpips_net": args.lpips_net if lpips_metric is not None else None,
        "fs_root": "FS_ROOT" if fs_metric is not None else None,
        "fs_ckpt": (
            safe_path_reference(args.fs_ckpt, args.fs_root, "FS_ROOT")
            if fs_metric is not None
            else None
        ),
        "timestamp_unix": time.time(),
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "sd_gt_contract": (
            "legacy-v1: affine fit over finite values after invalid disparity "
            "values are converted to zero; no occlusion or outlier filtering"
            if "sd_gt" in metrics
            else None
        ),
        **machine_provenance(
            args.include_machine_provenance,
            paths={
                "prediction": pred_video,
                "left_rgb": left_video,
                "target_rgb": target_video,
                "dataset_root": args.dataset_root,
                "pred_root": args.pred_root,
                "fs_root": args.fs_root if fs_metric is not None else None,
                "fs_ckpt": args.fs_ckpt if fs_metric is not None else None,
                "fs_cfg": args.fs_cfg if fs_metric is not None else None,
            },
        ),
    }
    if args.save_frame_metrics:
        record["frame_metrics"] = frame_metrics
    return record


def to_jsonable(value: Any) -> Any:
    return to_json_safe(value)


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for record in records:
        for key in record:
            if key == "frame_metrics":
                continue
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: to_jsonable(record.get(key)) for key in fields})


def main() -> int:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must satisfy 0 <= index < num_shards")
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if args.height <= 0 or args.width <= 0:
        raise ValueError("--height/--width must be positive")

    requested_metrics = set(args.metrics)
    if args.dataset_root is not None:
        args.dataset_root = args.dataset_root.expanduser().resolve()
    args.pred_root = args.pred_root.resolve()
    args.output_root = args.output_root.expanduser().resolve()
    out_root = (args.output_root / args.model_name / args.variant).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    status_jsonl = args.status_jsonl or out_root / "logs" / f"status_shard_{args.shard_index}.jsonl"
    rows = load_rows(args)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        print("[warn] CUDA requested but unavailable; using CPU", flush=True)

    lpips_metric = LpipsMetric(args.lpips_net, device) if "lpips" in requested_metrics else None
    match_metric = None
    if "ematch" in requested_metrics:
        match_metric = MatchabilityMetric(
            device=device,
            top_k=args.ematch_top_k,
            ratio=args.ematch_ratio,
            pixel_tol=args.ematch_pixel_tol,
            use_mutual=not args.ematch_no_mutual,
            score=args.ematch_score,
        )
    fs_metric = None
    if "sd_gt" in requested_metrics or "sd_fs" in requested_metrics:
        fs_metric = FoundationStereoMetric(args.fs_root, args.fs_ckpt, args.fs_cfg, device)

    shard_records: list[dict[str, Any]] = []
    failures = 0
    print(
        f"Selected {len(rows)} rows for {args.model_name}/{args.variant} "
        f"shard {args.shard_index}/{args.num_shards}; metrics={','.join(args.metrics)}",
        flush=True,
    )
    for row in rows:
        sample_view_id = row["sample_view_id"]
        sample_dir = out_root / sample_view_id
        sample_json = sample_dir / "metrics.json"
        if args.skip_existing and sample_json.exists() and sample_json.stat().st_size > 0:
            try:
                record = json.loads(sample_json.read_text(encoding="utf-8"))
                if requested_done(record, requested_metrics, args.ematch_score):
                    skip_record: dict[str, Any] = {
                        "sample_view_id": sample_view_id,
                        "status": "skipped_existing",
                        "metrics_json": safe_path_reference(
                            sample_json, args.output_root, "OUTPUT_ROOT"
                        ),
                    }
                    skip_record.update(
                        machine_provenance(
                            args.include_machine_provenance,
                            paths={"metrics_json": sample_json},
                        )
                    )
                    append_jsonl(status_jsonl, skip_record)
                    continue
            except Exception:
                pass
        started = time.time()
        try:
            record = evaluate_sample(row, args, device, lpips_metric, match_metric, fs_metric)
            record["elapsed_seconds"] = time.time() - started
            sample_dir.mkdir(parents=True, exist_ok=True)
            sample_json.write_text(
                json_dumps(record, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            status_record: dict[str, Any] = {
                "sample_view_id": sample_view_id,
                "status": "ok",
                "metrics_json": safe_path_reference(
                    sample_json, args.output_root, "OUTPUT_ROOT"
                ),
                "elapsed_seconds": record["elapsed_seconds"],
            }
            status_record.update(
                machine_provenance(
                    args.include_machine_provenance,
                    paths={"metrics_json": sample_json},
                )
            )
            append_jsonl(status_jsonl, status_record)
            shard_records.append(record)
            print(
                json_dumps(
                    {
                        "sample_view_id": sample_view_id,
                        "status": "ok",
                        "elapsed_seconds": record["elapsed_seconds"],
                    }
                ),
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            allowed_missing = (
                args.allow_missing_predictions
                and isinstance(exc, FileNotFoundError)
                and "missing prediction" in str(exc)
            )
            if not allowed_missing:
                failures += 1
            payload = {
                "sample_view_id": sample_view_id,
                "status": "missing_prediction" if allowed_missing else "error",
                "error_type": type(exc).__name__,
                "error": redact_text(
                    str(exc),
                    roots={
                        "DATASET_ROOT": args.dataset_root,
                        "PRED_ROOT": args.pred_root,
                        "OUTPUT_ROOT": args.output_root,
                        "FS_ROOT": args.fs_root,
                    },
                ),
                "elapsed_seconds": time.time() - started,
            }
            if args.include_machine_provenance:
                payload.update(
                    machine_provenance(
                        True,
                        paths={
                            "dataset_root": args.dataset_root,
                            "pred_root": args.pred_root,
                            "output_root": args.output_root,
                            "fs_root": args.fs_root,
                            "fs_ckpt": args.fs_ckpt,
                            "fs_cfg": args.fs_cfg,
                        },
                    )
                )
                payload["machine_error"] = repr(exc)
                payload["traceback"] = traceback.format_exc()
            append_jsonl(status_jsonl, payload)
            print(json_dumps(payload), flush=True)
            if args.fail_fast and not allowed_missing:
                raise

    write_csv(out_root / "shards" / f"metrics_shard_{args.shard_index}.csv", shard_records)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
