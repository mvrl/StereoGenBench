#!/usr/bin/env python3
from __future__ import annotations
# Stereo metrics evaluation for ReCamMaster outputs.
# Place this file inside ReCamMaster/ and run with the same dataset/prediction layout
# as inference_recammaster.py. Optional deps are handled gracefully (skipped if missing).

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import imageio.v2 as imageio
import pandas as pd
import torchvision.transforms.functional as TF
from tqdm import tqdm
from omegaconf import OmegaConf

# Optional metric libs
try:
    import piq  # PSNR / SSIM
except ImportError:
    piq = None

try:
    import lpips
except ImportError:
    lpips = None

try:
    from kornia.feature import DeDoDe
except ImportError:
    DeDoDe = None

# ----------------- I/O helpers -----------------
def load_video(path: Path, num_frames: int | None = None) -> torch.Tensor:
    """Load video as float tensor (T,C,H,W) in [0,1]. Only decode needed frames."""
    reader = imageio.get_reader(str(path))
    frames = []
    for i, frame in enumerate(reader):
        if num_frames is not None and i >= num_frames:
            break
        frames.append(torch.from_numpy(frame))
    reader.close()
    if not frames:
        raise ValueError(f"No frames loaded from {path}")
    vid = torch.stack(frames)  # (T,H,W,C) uint8
    vid = vid.permute(0, 3, 1, 2).float() / 255.0
    return vid


# ----------------- Basic metrics -----------------
def psnr_ssim(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float | None, float | None]:
    if piq is None:
        return None, None
    # 轻微插值/量化会让值略超 1，先夹紧到 [0,1] 以避免 piq 断言
    pred = pred.clamp(0.0, 1.0)
    gt = gt.clamp(0.0, 1.0)
    p = piq.psnr(pred, gt, reduction="mean").item()
    s = piq.ssim(pred, gt, reduction="mean").item()
    return p, s


def lpips_mean(pred: torch.Tensor, gt: torch.Tensor, model) -> float:
    # pred/gt: (T,C,H,W) in [0,1]
    with torch.no_grad():
        pred = pred * 2 - 1
        gt = gt * 2 - 1
        vals = model(pred, gt)  # shape (T,1,1,1) or (T,1)
        return float(vals.mean().item())


# ----------------- Patch PSNR -----------------
def patch_psnr(
    left: torch.Tensor,
    right: torch.Tensor,
    patch: int = 16,
    stride: int | None = 1,
    max_disp: int = 32,
    min_disp: int = 2,
    eps: float = 1e-10,
) -> float:
    """
    向量化的 Patch-wise PSNR，仅搜索右图相对左图“向右偏移”（x-d）的视差。
    适用于少数反向基线/极近点数据，标准右图向左偏移的分支已移除。
    使用 unfold 代替三重循环，显著加速。
    """
    left = left.clamp(0, 1)
    right = right.clamp(0, 1)
    T, C, H, W = left.shape
    stride = patch if stride is None else stride

    # 提取所有 patch: (T, C*P*P, N)
    l_unf = F.unfold(left, kernel_size=patch, stride=stride)
    N = l_unf.shape[2]
    N_h = (H - patch) // stride + 1
    N_w = (W - patch) // stride + 1
    patch_x = torch.arange(N_w, device=l_unf.device) * stride
    patch_x = patch_x.repeat(N_h)  # 与 unfold 顺序一致

    best_mse = torch.full((T, N), float("inf"), device=l_unf.device)

    for d in range(min_disp, max_disp + 1):
        # 右图向右移 d 像素（x-d），左侧 pad d 列
        r_shift = F.pad(right, (d, 0, 0, 0))[:, :, :, :W]
        r_unf = F.unfold(r_shift, kernel_size=patch, stride=stride)
        valid = patch_x >= d
        if torch.any(valid):
            mse = ((l_unf[:, :, valid] - r_unf[:, :, valid]) ** 2).mean(dim=1)
            best_mse[:, valid] = torch.minimum(best_mse[:, valid], mse)

    mask = torch.isfinite(best_mse)
    if not torch.any(mask):
        return float("nan")

    mean_mse = best_mse[mask].clamp(min=eps).mean()
    psnr_val = 10 * torch.log10(1.0 / mean_mse)
    return float(psnr_val.item())


# ----------------- E_Match using DeDoDe -----------------
class MatchabilityEvaluator:
    def __init__(self, device: str, ratio_thr: float = 0.9, pixel_tol: float = 2.0, use_mutual: bool = True):
        self.device = device
        self.ratio_thr = ratio_thr
        self.pixel_tol = pixel_tol
        self.use_mutual = use_mutual
        self.model = None
        if DeDoDe is not None:
            try:
                # Elastic3D 推荐的 upright 权重
                self.model = DeDoDe.from_pretrained(
                    detector_weights="L-upright",
                    descriptor_weights="B-upright",
                ).to(device).eval()
            except Exception as exc:
                warnings.warn(f"[e_match] init DeDoDe failed: {exc}")

    @torch.no_grad()
    def match_right(
        self,
        kp_l: torch.Tensor,
        desc_l: torch.Tensor,
        img_r: torch.Tensor,
        top_k: int = 2048,
        pixel_tol: float | None = None,
        ratio_thr: float | None = None,
    ) -> set[int]:
        """Match a fixed set of left keypoints to the right image and return the left indices that pass NN-ratio+mutual checks."""
        if self.model is None:
            return set()
        pixel_tol = self.pixel_tol if pixel_tol is None else pixel_tol
        ratio_thr = self.ratio_thr if ratio_thr is None else ratio_thr
        out_r = self.model(img_r, n=top_k)
        kp_r, desc_r = out_r[0][0], out_r[2][0]
        # normalize descriptors before distance
        desc_l_n = F.normalize(desc_l, dim=-1)
        desc_r_n = F.normalize(desc_r, dim=-1)
        dist = torch.cdist(desc_l_n, desc_r_n)  # (Nl, Nr)

        # best and second-best for ratio test; handle rare Nr<2
        if dist.shape[1] >= 2:
            vals, idx = dist.topk(k=2, largest=False, dim=1)
            idx1 = idx[:, 0]
            ratio_ok = (vals[:, 0] / (vals[:, 1] + 1e-8)) < ratio_thr
        else:
            idx1 = dist.argmin(dim=1)
            ratio_ok = torch.ones(dist.size(0), device=dist.device, dtype=torch.bool)

        # mutual NN
        idx_l_of_r = dist.argmin(dim=0)
        mutual_ok = idx_l_of_r[idx1] == torch.arange(dist.size(0), device=dist.device)
        if not self.use_mutual:
            mutual_ok = torch.ones_like(mutual_ok, dtype=torch.bool)

        # epipolar (approx) constraint
        matched_kp_r = kp_r[idx1]
        y_ok = torch.abs(kp_l[:, 1] - matched_kp_r[:, 1]) < pixel_tol

        ok = ratio_ok & mutual_ok & y_ok
        return set(torch.where(ok)[0].tolist())



class MatchabilityEvaluatorLegacy:
    """Legacy version: independent left detection per call, only epipolar filter."""
    def __init__(self, device: str):
        self.device = device
        self.model = None
        if DeDoDe is not None:
            try:
                self.model = DeDoDe.from_pretrained(
                    detector_weights="L-upright",
                    descriptor_weights="B-upright",
                ).to(device).eval()
            except Exception as exc:
                warnings.warn(f"[e_match-legacy] init DeDoDe failed: {exc}")

    @torch.no_grad()
    def match_right(self, kp_l: torch.Tensor, desc_l: torch.Tensor, img_r: torch.Tensor, top_k: int = 2048, pixel_tol: float = 2.0) -> set[int]:
        """Legacy matching: NN + epipolar only, sharing the same kp_l across GT/Pred."""
        if self.model is None:
            return set()
        out_r = self.model(img_r, n=top_k)
        kp_r, desc_r = out_r[0][0], out_r[2][0]
        dist = torch.cdist(desc_l, desc_r)
        idx_r = dist.argmin(dim=-1)
        matched_kp_r = kp_r[idx_r]
        y_diff = torch.abs(kp_l[:, 1] - matched_kp_r[:, 1])
        valid = torch.where(y_diff < pixel_tol)[0]
        return set(valid.tolist())


def e_match(left: torch.Tensor, gt_r: torch.Tensor, pr_r: torch.Tensor, evaluator: MatchabilityEvaluator | None, debug: bool = False):
    if evaluator is None or evaluator.model is None or gt_r is None:
        return None
    # 按帧平均 IoU，避免大样本帧主导
    T = min(len(left), len(gt_r), len(pr_r))
    ious = []
    stats_m_gt, stats_m_pr = [], []
    for t in range(T):
        l_img = left[t:t+1].to(evaluator.device)
        gt_img = gt_r[t:t+1].to(evaluator.device)
        pr_img = pr_r[t:t+1].to(evaluator.device)

        # 左图关键点只检测一次，分别与 GT/Pred 右图匹配，索引在同一批 kp_l 内可比
        out_l = evaluator.model(l_img, n=2048)
        kp_l, desc_l = out_l[0][0], out_l[2][0]
        m_gt = evaluator.match_right(kp_l, desc_l, gt_img)
        m_pr = evaluator.match_right(kp_l, desc_l, pr_img)
        stats_m_gt.append(len(m_gt))
        stats_m_pr.append(len(m_pr))

        if debug:
            # 额外统计：仅极线、ratio+极线、mutual+ratio+极线 三档
            def count_levels(img_r):
                out_r = evaluator.model(img_r, n=2048)
                kp_r, desc_r = out_r[0][0], out_r[2][0]
                desc_l_n = F.normalize(desc_l, dim=-1)
                desc_r_n = F.normalize(desc_r, dim=-1)
                dist = torch.cdist(desc_l_n, desc_r_n)
                idx1 = dist.argmin(dim=1)
                y_ok = torch.abs(kp_l[:, 1] - kp_r[idx1][:, 1]) < evaluator.pixel_tol
                if dist.shape[1] >= 2:
                    vals, idx = dist.topk(k=2, largest=False, dim=1)
                    ratio_ok = (vals[:, 0] / (vals[:, 1] + 1e-8)) < evaluator.ratio_thr
                else:
                    ratio_ok = torch.ones(dist.size(0), device=dist.device, dtype=torch.bool)
                idx_l_of_r = dist.argmin(dim=0)
                mutual_ok = idx_l_of_r[idx1] == torch.arange(dist.size(0), device=dist.device)
                if not evaluator.use_mutual:
                    mutual_ok = torch.ones_like(mutual_ok, dtype=torch.bool)
                loose = torch.where(y_ok)[0]
                ratio = torch.where(ratio_ok & y_ok)[0]
                strict = torch.where(ratio_ok & mutual_ok & y_ok)[0]
                return len(loose), len(ratio), len(strict)

            gt_loose, gt_ratio, gt_strict = count_levels(gt_img)
            pr_loose, pr_ratio, pr_strict = count_levels(pr_img)
            print(f"[ematch-debug] t={t}: GT loose/ratio/strict = {gt_loose}/{gt_ratio}/{gt_strict}, "
                  f"PR loose/ratio/strict = {pr_loose}/{pr_ratio}/{pr_strict}")

        if not m_gt and not m_pr:
            continue
        inter = len(m_gt.intersection(m_pr))
        union = len(m_gt.union(m_pr))
        if union > 0:
            ious.append(inter / union)
    if not ious:
        return None
    err = float((1.0 - (sum(ious) / len(ious))) * 100.0)
    return {
        "e_match": err,
        "m_gt_mean": float(np.mean(stats_m_gt)) if stats_m_gt else None,
        "m_pr_mean": float(np.mean(stats_m_pr)) if stats_m_pr else None,
    }


def e_match_legacy(left: torch.Tensor, gt_r: torch.Tensor, pr_r: torch.Tensor, evaluator: MatchabilityEvaluatorLegacy | None):
    if evaluator is None or evaluator.model is None or gt_r is None:
        return None
    T = min(len(left), len(gt_r), len(pr_r))
    ious = []
    for t in range(T):
        l_img = left[t:t+1].to(evaluator.device)
        gt_img = gt_r[t:t+1].to(evaluator.device)
        pr_img = pr_r[t:t+1].to(evaluator.device)

        # 左图关键点只检测一次，GT/Pred 共用同一批 kp_l（避免索引不一致的老问题）
        out_l = evaluator.model(l_img, n=2048)
        kp_l, desc_l = out_l[0][0], out_l[2][0]
        m_gt = evaluator.match_right(kp_l, desc_l, gt_img)
        m_pr = evaluator.match_right(kp_l, desc_l, pr_img)
        if not m_gt and not m_pr:
            continue
        inter = len(m_gt.intersection(m_pr))
        union = len(m_gt.union(m_pr))
        if union > 0:
            ious.append(inter / union)
    if not ious:
        return None
    return float((1.0 - (sum(ious) / len(ious))) * 100.0)


# ----------------- Disparity error -----------------
def disparity_map(left: torch.Tensor, right: torch.Tensor, device: str):
    """Estimate disparity using local FoundationStereo checkout.

    Requires repo + weights at FoundationStereo/pretrained_models/11-33-40/.
    """
    fs_root = Path(__file__).resolve().parent / "FoundationStereo"
    sys.path.insert(0, str(fs_root))
    try:
        from core.foundation_stereo import FoundationStereo
        from core.utils.utils import InputPadder
    except Exception as exc:  # import failed
        warnings.warn(f"[disp] import FoundationStereo failed: {exc}")
        return None

    ckpt_path = fs_root / "pretrained_models" / "11-33-40" / "model_best_bp2.pth"
    cfg_path = ckpt_path.parent / "cfg.yaml"
    if not ckpt_path.exists() or not cfg_path.exists():
        warnings.warn(f"[disp] checkpoint or cfg missing under {ckpt_path.parent}")
        return None

    global _FS_MODEL, _FS_ARGS
    try:
        _ = _FS_MODEL  # noqa
    except NameError:
        _FS_MODEL = None
        _FS_ARGS = None

    if _FS_MODEL is None:
        try:
            cfg = OmegaConf.load(cfg_path)
            if "vit_size" not in cfg:
                cfg["vit_size"] = "vitl"
            cfg.setdefault("valid_iters", 24)
            cfg.setdefault("hiera", 0)
            cfg.setdefault("scale", 1.0)
            _FS_ARGS = OmegaConf.create(cfg)
            _FS_MODEL = FoundationStereo(_FS_ARGS).to(device)
            ckpt = torch.load(ckpt_path, map_location=device)
            state = ckpt["model"] if "model" in ckpt else ckpt
            _FS_MODEL.load_state_dict(state, strict=True)
            _FS_MODEL.eval()
        except Exception as exc:
            warnings.warn(f"[disp] init FS model failed: {exc}")
            return None

    with torch.no_grad():
        img0 = left.unsqueeze(0).to(device) * 255.0
        img1 = right.unsqueeze(0).to(device) * 255.0
        padder = InputPadder(img0.shape, divis_by=32, force_square=False)
        img0, img1 = padder.pad(img0, img1)
        use_amp = bool(getattr(_FS_ARGS, "mixed_precision", False))
        with torch.cuda.amp.autocast(enabled=use_amp):
            if getattr(_FS_ARGS, "hiera", 0):
                disp = _FS_MODEL.run_hierachical(img0, img1, iters=_FS_ARGS.valid_iters, test_mode=True, small_ratio=0.5)
            else:
                disp = _FS_MODEL.forward(img0, img1, iters=_FS_ARGS.valid_iters, test_mode=True)
        disp = padder.unpad(disp.float())
    return disp[0, 0].detach().cpu()


def disparity_error(gt_left: torch.Tensor, gt_right: torch.Tensor, pr_left: torch.Tensor, pr_right: torch.Tensor, device: str):
    d_gt = disparity_map(gt_left, gt_right, device)
    d_pr = disparity_map(pr_left, pr_right, device)
    if d_gt is None or d_pr is None:
        return None

    mask = torch.isfinite(d_gt) & torch.isfinite(d_pr)
    if mask.sum() == 0:
        return None

    a = torch.stack([d_pr[mask], torch.ones_like(d_pr[mask])], dim=1)  # (N,2)
    b = d_gt[mask].unsqueeze(1)  # (N,1)
    # torch.linalg.lstsq returns solution with shape (2,1)
    sol = torch.linalg.lstsq(a, b, rcond=None).solution.squeeze()
    scale, shift = sol[0], sol[1]
    d_align = d_pr * scale + shift
    return torch.mean(torch.abs(d_align - d_gt)[mask]).item()


# ----------------- Temporal error -----------------
class RaftWrapper:
    def __init__(self, device: str, variant: str = "small"):
        self.device = device
        self.model = None
        # 使用 torchvision RAFT small/large
        try:
            from torchvision.models.optical_flow import (
                raft_small, Raft_Small_Weights,
                raft_large, Raft_Large_Weights,
            )
            if variant == "large":
                weights = Raft_Large_Weights.DEFAULT
                self.model = raft_large(weights=weights, progress=False).to(device)
            else:
                weights = Raft_Small_Weights.DEFAULT
                self.model = raft_small(weights=weights, progress=False).to(device)
            self.model.eval()
        except Exception as e:
            warnings.warn(f"[raft] init failed ({variant}): {e}")
            self.model = None

    @torch.no_grad()
    def flow_batch(self, imgs1: torch.Tensor, imgs2: torch.Tensor):
        """imgs1/imgs2: (T,C,H,W)"""
        if self.model is None:
            return None
        # torchvision RAFT 期望输入范围 [-1,1]（官方示例：Normalize(mean=0.5,std=0.5)）
        i1 = imgs1.to(self.device) * 2.0 - 1.0
        i2 = imgs2.to(self.device) * 2.0 - 1.0
        # pad to multiples of 8 (RAFT encoder stride=8)
        _, _, H, W = i1.shape
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        pad = (0, pad_w, 0, pad_h)  # left,right,top,bottom
        if pad_h or pad_w:
            i1 = F.pad(i1, pad, mode="replicate")
            i2 = F.pad(i2, pad, mode="replicate")
        flow = self.model(i1, i2)
        if isinstance(flow, (list, tuple)):
            flow = flow[-1]
        if pad_h or pad_w:
            flow = flow[:, :, :H, :W]
        return flow.detach().cpu()  # (T,2,H,W)


def temporal_error(gt_right: torch.Tensor, pr_right: torch.Tensor, raft: RaftWrapper):
    if raft is None or raft.model is None:
        return None
    if len(gt_right) < 2:
        return None
    try:
        f_gt = raft.flow_batch(gt_right[:-1], gt_right[1:])
        f_pr = raft.flow_batch(pr_right[:-1], pr_right[1:])
    except RuntimeError:
        # OOM fallback: 逐帧计算
        epes = []
        motions = []
        for t in range(len(gt_right) - 1):
            fg = raft.flow_batch(gt_right[t:t+1], gt_right[t+1:t+2])
            fp = raft.flow_batch(pr_right[t:t+1], pr_right[t+1:t+2])
            if fg is None or fp is None:
                return None
            epes.append(torch.norm(fg - fp, dim=1).mean().item())
            motions.append(torch.norm(fg, dim=1).mean().item())
        if not epes:
            return None
        epe_mean = float(np.mean(epes))
        gt_motion = float(np.mean(motions)) if motions else 0.0
        n_epe = epe_mean / (gt_motion + 1e-8) if gt_motion > 0 else None
        return {"epe": epe_mean, "n_epe": n_epe}

    if f_gt is None or f_pr is None:
        return None
    
    epe = torch.norm(f_gt - f_pr, dim=1)
    epe_mean = epe.mean().item()

    gt_motion = torch.norm(f_gt, dim=1).mean().item()
    n_epe = epe_mean / (gt_motion + 1e-8)  # 归一化 EPE，避免视频本身运动较小导致数值不稳定

    return {"epe": float(epe_mean), "n_epe": float(n_epe)}


# ----------------- Main loop -----------------
def build_index_with_metadata(dataset_path: Path) -> list[dict]:
    meta_path = dataset_path / "metadata.csv"
    df = pd.read_csv(meta_path)
    items = []
    for idx, row in df.iterrows():
        # 两种兼容格式：
        # 1) file_name 列（推荐）
        # 2) left_path 列（Stereo4D 元数据），用其文件名作为相对路径
        if "file_name" in row:
            rel = Path(row["file_name"])
        elif "left_path" in row:
            rel = Path(row["left_path"]).name
        else:
            raise KeyError("metadata.csv needs file_name or left_path column")
        items.append({
            "rel": rel,
            "text": row.get("text", ""),
        })
    return items


def build_index_from_dirs(left_dir: Path) -> list[dict]:
    """Fallback: scan left_dir for videos, keep relative path to left_dir."""
    cand_ext = {".mp4", ".mov", ".mkv"}
    items = []
    for p in sorted(left_dir.rglob("*")):
        if p.suffix.lower() in cand_ext and p.is_file():
            rel = p.relative_to(left_dir)
            items.append({"rel": rel, "text": ""})
    if not items:
        raise FileNotFoundError(f"No video files found under {left_dir}")
    return items


def main():
    parser = argparse.ArgumentParser(description="Evaluate stereo metrics for ReCamMaster outputs")
    parser.add_argument("--dataset_path", required=True, help="Path containing videos/ and/or metadata.csv")
    parser.add_argument("--left_dir", default=None, help="Override: directory for GT left videos (default: dataset_path/videos or dataset_path/left)")
    parser.add_argument("--right_dir", default=None, help="Override: directory for GT right videos (default: dataset_path/right_videos or dataset_path/right)")
    parser.add_argument("--pred_dir", required=True, help="Dir with predicted right videos (mirrors left/right relative paths)")
    parser.add_argument("--use_pred_names", action="store_true", help="If set, match pred file names to left file relative path (default: video{idx}.mp4)")
    parser.add_argument("--max_videos", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="/u/yangzhicui/SVD_pred_new/eval_new.json")
    parser.add_argument("--eval_frames", type=int, default=16, help="Number of frames (from start) used for metrics")
    parser.add_argument("--pred_concat", action="store_true", help="Prediction video is (left|right) concat; take right half.")
    parser.add_argument("--skip_existing", action="store_true", help="若 out 已存在，则跳过已完成样本并追加剩余结果")
    parser.add_argument("--raft_variant", choices=["small", "large"], default="large", help="RAFT model size for temp_err")
    parser.add_argument("--metrics", nargs="+", default=["patch_psnr", "psnr", "ssim", "lpips", "e_match", "disp_err", "temp_err"],
                        help="Select which metrics to compute")
    parser.add_argument("--target_height", type=int, default=480, help="Force resize height for all inputs")
    parser.add_argument("--target_width", type=int, default=832, help="Force resize width for all inputs")
    parser.add_argument("--patch_size", type=int, default=16, help="Patch size for patch PSNR")
    parser.add_argument("--patch_stride", type=int, default=None, help="Stride for patch PSNR; default equals patch size")
    parser.add_argument("--max_disp", type=int, default=48, help="Max disparity search for patch PSNR")
    parser.add_argument("--min_disp", type=int, default=2, help="Min disparity search for patch PSNR")
    parser.add_argument("--ematch_ratio", type=float, default=0.9, help="Ratio test threshold for e_match (best/second-best)")
    parser.add_argument("--ematch_pixel_tol", type=float, default=2.0, help="Vertical tolerance (px) for epipolar check in e_match")
    parser.add_argument("--ematch_no_mutual", action="store_true", help="Disable mutual NN check in e_match")
    parser.add_argument("--ematch_legacy", action="store_true", help="Use legacy e_match (only epipolar on separate left detections)")
    parser.add_argument("--debug_ematch", action="store_true", help="Print per-frame e_match debug counts (loose/ratio/strict)")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    # pick left/right roots
    left_root = Path(args.left_dir) if args.left_dir else (
        dataset_path / "videos" if (dataset_path / "videos").exists() else dataset_path / "left"
    )
    right_root = Path(args.right_dir) if args.right_dir else (
        dataset_path / "right_videos" if (dataset_path / "right_videos").exists() else dataset_path / "right"
    )
    if not left_root.exists():
        raise FileNotFoundError(f"Left root not found: {left_root}")
    right_root_exists = right_root.exists()

    if (dataset_path / "metadata.csv").exists():
        items = build_index_with_metadata(dataset_path)
    else:
        items = build_index_from_dirs(left_root)

    lpips_model = lpips.LPIPS(net="alex").to(args.device) if (lpips and "lpips" in args.metrics) else None
    raft = RaftWrapper(args.device, args.raft_variant) if "temp_err" in args.metrics else None
    match_eval = MatchabilityEvaluator(
        args.device,
        ratio_thr=args.ematch_ratio,
        pixel_tol=args.ematch_pixel_tol,
        use_mutual=not args.ematch_no_mutual,
    ) if ("e_match" in args.metrics and not args.ematch_legacy) else None
    match_eval_legacy = MatchabilityEvaluatorLegacy(args.device) if ("e_match" in args.metrics and args.ematch_legacy) else None

    # 断点续评：读取已有结果，后续仅评测缺失项
    existing = {}
    if args.skip_existing and Path(args.out).exists():
        try:
            with open(args.out, "r") as f:
                data = json.load(f)
            for row in data:
                existing[row["file"]] = row
            print(f"[resume] loaded {len(existing)} entries from {args.out}")
        except Exception as exc:
            print(f"[resume] failed to load {args.out}: {exc}")

    results = [] if not existing else list(existing.values())
    for idx, row in tqdm(enumerate(items), total=len(items)):
        if args.max_videos is not None and idx >= args.max_videos:
            break
        rel = row["rel"]
        fname = str(rel)

        if args.skip_existing and fname in existing:
            row_exist = existing[fname]
            # 认为这些关键指标都有即视为完成；若缺失视差则继续补齐
            done = all(row_exist.get(k) is not None for k in ["patch_psnr", "psnr", "ssim", "lpips", "temp_err", "disp_err"])
            if done:
                continue
        left_path = left_root / rel
        gt_right_path = right_root / rel if right_root_exists else None
        # Stereo4D: GT 右眼文件名为 *_right_rectified.mp4，与左眼 *_left_rectified.mp4 匹配
        if right_root_exists and (gt_right_path is None or not gt_right_path.exists()):
            alt_name = str(rel).replace("left_rectified", "right_rectified").replace("-left", "-right")
            alt_path = right_root / alt_name
            if alt_path.exists():
                gt_right_path = alt_path
        pred_path = Path(args.pred_dir) / (fname if args.use_pred_names else f"video{idx}.mp4")

        if not left_path.exists():
            warnings.warn(f"Left video missing: {left_path}, skip")
            continue
        if not pred_path.exists():
            warnings.warn(f"Prediction missing: {pred_path}, skip")
            continue

        left = load_video(left_path, num_frames=args.eval_frames)

        gt_r = None
        if gt_right_path and gt_right_path.exists():
            gt_r = load_video(gt_right_path, num_frames=args.eval_frames)
        else:
            warnings.warn(f"GT right missing for {fname}, will skip ref metrics.")
        pr_r = load_video(pred_path, num_frames=args.eval_frames)

        T = min(left.shape[0], pr_r.shape[0], gt_r.shape[0] if gt_r is not None else 10**9)
        left = left[:T]
        pr_r = pr_r[:T]
        if gt_r is not None:
            gt_r = gt_r[:T]

        # 处理拼接预测：(left|right) -> right，仅在 pred_concat=True 时裁右半
        if args.pred_concat:
            pr_r = pr_r[:, :, :, pr_r.shape[-1] // 2 :]

        # 统一分辨率：无论输入多少，强制到 target_height/target_width
        tgt_h, tgt_w = args.target_height, args.target_width
        if pr_r.shape[2] != tgt_h or pr_r.shape[3] != tgt_w:
            pr_r = TF.resize(pr_r, [tgt_h, tgt_w], antialias=False)
        if left.shape[2] != tgt_h or left.shape[3] != tgt_w:
            left = TF.resize(left, [tgt_h, tgt_w], antialias=False)
        if gt_r is not None and (gt_r.shape[2] != tgt_h or gt_r.shape[3] != tgt_w):
            gt_r = TF.resize(gt_r, [tgt_h, tgt_w], antialias=False)

        # e_match 使用与 eval_frames 相同的帧数（统一参数）
        if "e_match" in args.metrics and args.eval_frames is not None:
            T_e = min(len(left), len(pr_r), len(gt_r) if gt_r is not None else 10**9, args.eval_frames)
            left_e = left[:T_e]
            pr_r_e = pr_r[:T_e]
            gt_r_e = gt_r[:T_e] if gt_r is not None else None
        else:
            left_e, pr_r_e, gt_r_e = left, pr_r, gt_r

        metrics = {"file": fname}

        # Patch-PSNR can be computed without GT right (uses left as reference along epipolar)
        if "patch_psnr" in args.metrics:
            patch_sz = max(1, int(args.patch_size))
            stride_val = patch_sz if args.patch_stride is None else max(1, int(args.patch_stride))
            max_disp = max(1, int(args.max_disp))
            min_disp = max(1, int(args.min_disp))
            metrics["patch_psnr"] = patch_psnr(
                left.to(args.device),
                pr_r.to(args.device),
                patch=patch_sz,
                stride=stride_val,
                max_disp=max_disp,
                min_disp=min_disp,
            )

        if gt_r is not None:
            if "psnr" in args.metrics or "ssim" in args.metrics:
                p, s = psnr_ssim(pr_r, gt_r)
                if "psnr" in args.metrics:
                    metrics["psnr"] = p
                if "ssim" in args.metrics:
                    metrics["ssim"] = s
            if "lpips" in args.metrics and lpips_model:
                metrics["lpips"] = lpips_mean(pr_r.to(args.device), gt_r.to(args.device), lpips_model)
            if "e_match" in args.metrics:
                if args.ematch_legacy:
                    metrics["e_match"] = e_match_legacy(left_e, gt_r_e, pr_r_e, match_eval_legacy)
                else:
                    em = e_match(left_e, gt_r_e, pr_r_e, match_eval, debug=args.debug_ematch)
                    if isinstance(em, dict):
                        metrics["e_match"] = em.get("e_match")
                        metrics["e_match_mgt"] = em.get("m_gt_mean")
                        metrics["e_match_mpr"] = em.get("m_pr_mean")
                    else:
                        metrics["e_match"] = em
            if "disp_err" in args.metrics:
                metrics["disp_err"] = disparity_error(
                    left[0].to(args.device),
                    gt_r[0].to(args.device),
                    left[0].to(args.device),
                    pr_r[0].to(args.device),
                    args.device,
                )
            if "temp_err" in args.metrics:
                t_err = temporal_error(gt_r.to(args.device), pr_r.to(args.device), raft)
                if isinstance(t_err, dict):
                    metrics["temp_err"] = t_err.get("epe")
                    metrics["n_epe"] = t_err.get("n_epe")
                else:
                    metrics["temp_err"] = t_err
                    metrics["n_epe"] = None
        else:
            # 没有右视 GT 时仍尝试跑一次视差，便于调试模型是否正常工作
            if "disp_err" in args.metrics:
                d_pr = disparity_map(left[0].to(args.device), pr_r[0].to(args.device), args.device)
                disp_dbg = None
                if d_pr is not None and torch.isfinite(d_pr).any():
                    disp_dbg = float(torch.abs(d_pr[torch.isfinite(d_pr)]).mean().item())
                metrics.update({"disp_err": disp_dbg})

        results.append(metrics)

    results_sorted = sorted(results, key=lambda r: r["file"])
    with open(args.out, "w") as f:
        json.dump(results_sorted, f, indent=2)
    print(f"Saved {len(results_sorted)} samples to {args.out}")

    # -------- Print simple averages on stdout --------
    def is_number(x):
        return isinstance(x, (int, float)) and math.isfinite(x)

    metrics_to_report = []
    # gather metric keys except filename/text helpers
    for row in results_sorted:
        for k in row.keys():
            if k in {"file", "text"}:
                continue
            if k not in metrics_to_report:
                metrics_to_report.append(k)

    print("Averages (skip None/NaN):")
    for k in metrics_to_report:
        vals = [row[k] for row in results_sorted if k in row and is_number(row[k])]
        if not vals:
            print(f"  {k}: n/a")
            continue
        mean_val = float(np.mean(vals))
        print(f"  {k}: {mean_val:.4f}  (n={len(vals)}/{len(results_sorted)})")


if __name__ == "__main__":
    main()
