"""
Run FoundationStereo on side-by-side stereo videos, compute pixel-wise
disparity ratio across crop_ratios with proper spatial alignment.

Each mp4: [LEFT 832px | RIGHT 832px], height 480px.

Alignment logic for comparing disp(r) vs disp(1.0):
  1. disp_1.0: disparity map at full FOV (832x480)
  2. Center-crop disp_1.0 by ratio r → region (r*832, r*480)
  3. Resize back to (832, 480), multiply values by 1/r
     (disparity is horizontal pixel offset, scales with spatial resize)
  4. Now disp_r and disp_1.0_aligned are pixel-wise comparable
  5. ratio_map = disp_r / disp_1.0_aligned, expect ≈ 1.0 if model is perfect

Usage:
  python run_foundation_stereo.py \
      --base_dir /path/to/SVD \
      --crop_ratios 0.5 0.6 0.7 0.8 0.9 1.0 --first_frame
"""

import os
import sys
import glob
import argparse
import json
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from omegaconf import OmegaConf
from core.utils.utils import InputPadder
from core.foundation_stereo import FoundationStereo
TARGET_W, TARGET_H = 832, 480
def load_model(args):
    ckpt_dir = args.ckpt_path
    cfg = OmegaConf.load(f'{os.path.dirname(ckpt_dir)}/cfg.yaml')
    if 'vit_size' not in cfg:
        cfg['vit_size'] = 'vitl'
    for k in args.__dict__:
        cfg[k] = args.__dict__[k]
    model_args = OmegaConf.create(cfg)

    model = FoundationStereo(model_args)
    ckpt = torch.load(ckpt_dir, map_location="cpu")
    model.load_state_dict(ckpt['model'])
    model.cuda().eval()
    return model


@torch.no_grad()
def infer_disparity(model, left_np, right_np, valid_iters=32, remove_invisible=True):
    """
    left_np, right_np: H x W x 3, uint8, RGB.
    Returns: disparity map np.float32 (H x W). Invalid = np.inf.
    """
    H, W = left_np.shape[:2]
    img0 = torch.as_tensor(left_np).cuda().float()[None].permute(0, 3, 1, 2)
    img1 = torch.as_tensor(right_np).cuda().float()[None].permute(0, 3, 1, 2)

    padder = InputPadder(img0.shape, divis_by=32, force_square=False)
    img0, img1 = padder.pad(img0, img1)

    with torch.cuda.amp.autocast(True):
        disp = model.forward(img0, img1, iters=valid_iters, test_mode=True)

    disp = padder.unpad(disp.float())
    disp_np = disp.data.cpu().numpy().reshape(H, W)

    if remove_invisible:
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        disp_np[xx - disp_np < 0] = np.inf

    return disp_np
def split_and_resize(frame_bgr):
    """Split side-by-side BGR frame, resize each half to TARGET, return RGB."""
    H, W = frame_bgr.shape[:2]
    mid = W // 2
    left = cv2.resize(frame_bgr[:, :mid], (TARGET_W, TARGET_H))
    right = cv2.resize(frame_bgr[:, mid:], (TARGET_W, TARGET_H))
    left = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    right = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
    return left, right


def read_video_frames(video_path, first_frame_only=False):
    """Read frames from video, return list of BGR numpy arrays."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if first_frame_only:
            break
    cap.release()
    return frames


def collect_videos(folder):
    """Collect all mp4s, including in subdirectories."""
    videos = sorted(glob.glob(os.path.join(folder, "*.mp4")))
    if not videos:
        videos = sorted(glob.glob(os.path.join(folder, "*", "*.mp4")))
    return videos


def get_video_keys(folder):
    """Get set of video keys (subdir/name) without reading frames."""
    keys = set()
    for vpath in collect_videos(folder):
        vname = os.path.basename(vpath)
        rel = os.path.relpath(os.path.dirname(vpath), folder)
        vkey = os.path.join(rel, vname) if rel != "." else vname
        keys.add(vkey)
    return keys


def resolve_path(base_folder, vkey):
    return os.path.join(base_folder, vkey)
def center_crop_image(img, crop_ratio):
    """Center-crop an RGB image by crop_ratio, resize back to original size.
    For visual verification that alignment is correct."""
    if crop_ratio >= 1.0:
        return img.copy()
    H, W = img.shape[:2]
    cH, cW = int(H * crop_ratio), int(W * crop_ratio)
    top = (H - cH) // 2
    left = (W - cW) // 2
    cropped = img[top:top + cH, left:left + cW]
    return cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)


def vis_disparity(disp, vmin=None, vmax=None):
    """Visualize disparity map as a color image (RGB uint8)."""
    d = disp.copy()
    d[~np.isfinite(d)] = 0
    d[d < 0] = 0
    if vmin is None:
        vmin = 0
    if vmax is None:
        vmax = np.percentile(d[d > 0], 95) if np.any(d > 0) else 1.0
    d = np.clip((d - vmin) / (vmax - vmin + 1e-8), 0, 1)
    d_u8 = (d * 255).astype(np.uint8)
    colored = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)  # return RGB


def center_crop_disparity(disp, crop_ratio):
    """
    Center-crop a disparity map by crop_ratio, resize back to original size,
    and scale disparity values by 1/crop_ratio.

    This aligns disp(1.0) with disp(r): after this operation, the pixels
    correspond to the same scene region as disp(r).

    Args:
        disp: (H, W) disparity map from crop_ratio=1.0 (no inf, no mask)
        crop_ratio: float in (0, 1]
    Returns:
        aligned disparity map (H, W)
    """
    if crop_ratio >= 1.0:
        return disp.copy()

    H, W = disp.shape
    cH, cW = int(H * crop_ratio), int(W * crop_ratio)
    top = (H - cH) // 2
    left = (W - cW) // 2

    # crop
    cropped = disp[top:top + cH, left:left + cW].copy()

    # resize back to (H, W)
    resized = cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)

    # scale disparity: pixels stretched by 1/r horizontally → disp × (1/r)
    resized = resized / crop_ratio

    return resized


def compute_pixelwise_ratio(disp_r, disp_ref_aligned, grad_threshold=2.0,
                            disp_max_percentile=95, ratio_range=(0.2, 5.0)):
    """
    Compute pixel-wise ratio disp_r / disp_ref_aligned.
    Filters:
      1. Non-finite values
      2. Near-zero disparity (< 0.1)
      3. Invisible/occluded regions (xx - disp < 0)
      4. Object edges (high disparity gradient on either map)
      5. Disparity outliers (above percentile threshold)
      6. Extreme ratio values (outside ratio_range)
    Returns: mean, trimmed_mean, median, mode, valid_count
    """
    H, W = disp_r.shape
    xx = np.arange(W)[None, :].repeat(H, axis=0)  # (H, W)

    # 1-3: basic validity + occlusion
    visible_r = (xx - disp_r) >= 0
    visible_ref = (xx - disp_ref_aligned) >= 0

    valid = (np.isfinite(disp_r) & np.isfinite(disp_ref_aligned) &
             (disp_r > 0.1) & (disp_ref_aligned > 0.1) &
             visible_r & visible_ref)

    # 4: object edge mask — exclude pixels with high disparity gradient
    # (depth discontinuities where stereo matching is unreliable)
    def get_gradient_magnitude(disp):
        """Sobel gradient magnitude of disparity map."""
        d = disp.copy()
        d[~np.isfinite(d)] = 0
        gx = cv2.Sobel(d, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(d, cv2.CV_64F, 0, 1, ksize=3)
        return np.sqrt(gx**2 + gy**2)

    grad_r = get_gradient_magnitude(disp_r)
    grad_ref = get_gradient_magnitude(disp_ref_aligned)
    not_edge = (grad_r < grad_threshold) & (grad_ref < grad_threshold)
    valid &= not_edge

    # 5: disparity outlier mask (cap at percentile, computed on current valid set)
    if np.sum(valid) > 0:
        disp_cap_r = np.percentile(disp_r[valid], disp_max_percentile)
        disp_cap_ref = np.percentile(disp_ref_aligned[valid], disp_max_percentile)
        valid &= (disp_r <= disp_cap_r) & (disp_ref_aligned <= disp_cap_ref)

    valid_count = int(np.sum(valid))
    if valid_count == 0:
        return 0., 0., 0., 0., 0

    ratio_map = disp_r[valid] / disp_ref_aligned[valid]

    # 6: filter extreme ratios
    ratio_valid = (ratio_map >= ratio_range[0]) & (ratio_map <= ratio_range[1])
    ratio_map = ratio_map[ratio_valid]
    valid_count = len(ratio_map)

    if valid_count == 0:
        return 0., 0., 0., 0., 0

    mean_ratio = float(np.mean(ratio_map))
    median_ratio = float(np.median(ratio_map))

    # trimmed mean (5%-95%)
    p5, p95 = np.percentile(ratio_map, 5), np.percentile(ratio_map, 95)
    trimmed = ratio_map[(ratio_map >= p5) & (ratio_map <= p95)]
    trimmed_mean = float(np.mean(trimmed)) if len(trimmed) > 0 else mean_ratio

    # mode (round to 2 decimals)
    rounded = np.round(ratio_map, 2)
    values, counts = np.unique(rounded, return_counts=True)
    mode_ratio = float(values[np.argmax(counts)])

    return mean_ratio, trimmed_mean, median_ratio, mode_ratio, valid_count
def main():
    global args
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, required=True)
    parser.add_argument("--crop_ratios", type=float, nargs="+", required=True,
                        help="Must include 1.0 as reference")
    parser.add_argument("--folder_pattern", type=str,
                        default="stereo_global_baseline_embed_huberloss_ours_focal_length_test_{ratio}/2338")
    parser.add_argument("--save_root", type=str, default=None)
    parser.add_argument("--first_frame", action="store_true")
    parser.add_argument("--all_frames", dest="first_frame", action="store_false")
    parser.set_defaults(first_frame=False)
    parser.add_argument("--ckpt_path", type=str,
                        default="pretrained_models/23-51-11/model_best_bp2.pth")
    parser.add_argument("--iters", type=int, default=32)
    args = parser.parse_args()

    assert 1.0 in args.crop_ratios, "crop_ratios must include 1.0 as reference!"

    save_root = args.save_root or os.path.join(args.base_dir, "disparity_results")
    os.makedirs(save_root, exist_ok=True)
    folder_video_keys = {}
    for ratio in args.crop_ratios:
        ratio_str = f"{ratio}"
        folder_name = args.folder_pattern.format(ratio=ratio_str)
        pred_dir = os.path.join(args.base_dir, folder_name)
        if os.path.isdir(pred_dir):
            keys = get_video_keys(pred_dir)
            folder_video_keys[ratio_str] = keys
            print(f"  ratio={ratio_str}: {len(keys)} videos")
        else:
            print(f"  [WARN] Not found: {pred_dir}")

    common_videos = sorted(set.intersection(*folder_video_keys.values()))
    print(f"\nCommon videos: {len(common_videos)}")
    for v in common_videos:
        print(f"  {v}")
    print()

    if not common_videos:
        print("[ERROR] No common videos!")
        return
    torch.autograd.set_grad_enabled(False)
    print("Loading FoundationStereo model...")
    model = load_model(args)
    print("Model loaded.\n")
    ref_ratio_str = "1.0"
    ref_folder = os.path.join(args.base_dir,
                              args.folder_pattern.format(ratio=ref_ratio_str))
    ref_save = os.path.join(save_root, args.folder_pattern.format(ratio=ref_ratio_str))
    os.makedirs(ref_save, exist_ok=True)

    print(f"{'='*60}")
    print(f"Step 1: Computing reference disparity (ratio=1.0)")
    print(f"{'='*60}")

    # ref_disps[vkey] = list of disp maps, ref_lefts[vkey] = list of left RGB images
    ref_disps = {}
    ref_lefts = {}
    for vkey in tqdm(common_videos, desc="  ratio=1.0"):
        vpath = resolve_path(ref_folder, vkey)
        frames = read_video_frames(vpath, first_frame_only=args.first_frame)
        disps = []
        lefts = []
        for frame in frames:
            left, right = split_and_resize(frame)
            # ref: no remove_invisible, avoid inf contamination during crop+resize
            d = infer_disparity(model, left, right, valid_iters=args.iters,
                                remove_invisible=False)
            disps.append(d)
            lefts.append(left)
        ref_disps[vkey] = disps
        ref_lefts[vkey] = lefts

        # save npy
        stem = Path(os.path.basename(vkey)).stem
        rel = os.path.dirname(vkey)
        out_dir = os.path.join(ref_save, rel) if rel else ref_save
        os.makedirs(out_dir, exist_ok=True)
        for i, d in enumerate(disps):
            np.save(os.path.join(out_dir, f"{stem}_frame{i:04d}_disp.npy"), d)

    print()
    csv_path = os.path.join(save_root, "ratio_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["crop_ratio", "video", "frame", "valid_pixels",
                         "mean_ratio", "trimmed_mean", "median_ratio", "mode_ratio"])

    all_summary = {}

    for ratio in sorted(args.crop_ratios):
        ratio_str = f"{ratio}"
        folder_name = args.folder_pattern.format(ratio=ratio_str)
        pred_dir = os.path.join(args.base_dir, folder_name)
        pred_save = os.path.join(save_root, folder_name)
        os.makedirs(pred_save, exist_ok=True)

        print(f"{'='*60}")
        print(f"Processing ratio={ratio_str}")
        print(f"{'='*60}")

        ratio_results = []

        for vkey in tqdm(common_videos, desc=f"  ratio={ratio_str}"):
            vpath = resolve_path(pred_dir, vkey)
            frames = read_video_frames(vpath, first_frame_only=args.first_frame)
            ref_disp_list = ref_disps[vkey]
            ref_left_list = ref_lefts[vkey]

            n_frames = min(len(frames), len(ref_disp_list))

            for fi in range(n_frames):
                left, right = split_and_resize(frames[fi])
                disp_r = infer_disparity(model, left, right, valid_iters=args.iters,
                                        remove_invisible=False)

                # save disp_r
                stem = Path(os.path.basename(vkey)).stem
                rel = os.path.dirname(vkey)
                out_dir = os.path.join(pred_save, rel) if rel else pred_save
                os.makedirs(out_dir, exist_ok=True)
                np.save(os.path.join(out_dir, f"{stem}_frame{fi:04d}_disp.npy"), disp_r)

                # DEBUG: save alignment verification image + disparity vis
                debug_dir = os.path.join(save_root, "debug", ratio_str)
                os.makedirs(debug_dir, exist_ok=True)
                ref_left_aligned = center_crop_image(ref_left_list[fi], ratio)

                # align ref disparity
                disp_ref_aligned = center_crop_disparity(ref_disp_list[fi], ratio)

                # shared colormap range for fair comparison
                all_valid = np.concatenate([
                    disp_r[np.isfinite(disp_r) & (disp_r > 0)],
                    disp_ref_aligned[np.isfinite(disp_ref_aligned) & (disp_ref_aligned > 0)]
                ])
                vmax = float(np.percentile(all_valid, 95)) if len(all_valid) > 0 else 1.0

                vis_disp_r = vis_disparity(disp_r, vmax=vmax)
                vis_disp_ref = vis_disparity(disp_ref_aligned, vmax=vmax)

                # [ref_left_aligned | current_left | disp_ref_aligned | disp_r]
                debug_img = np.concatenate([
                    ref_left_aligned, left, vis_disp_ref, vis_disp_r
                ], axis=1)
                cv2.imwrite(
                    os.path.join(debug_dir, f"{stem}_f{fi:04d}_align_check.png"),
                    cv2.cvtColor(debug_img, cv2.COLOR_RGB2BGR))

                # pixel-wise ratio
                mean_r, trim_r, med_r, mode_r, valid_n = compute_pixelwise_ratio(
                    disp_r, disp_ref_aligned)

                ratio_results.append({
                    "video": vkey, "frame": fi,
                    "mean": mean_r, "trimmed_mean": trim_r,
                    "median": med_r, "mode": mode_r,
                    "valid_pixels": valid_n,
                })

                # append to CSV
                with open(csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([ratio_str, vkey, fi, valid_n,
                                     f"{mean_r:.4f}", f"{trim_r:.4f}",
                                     f"{med_r:.4f}", f"{mode_r:.4f}"])

                print(f"    {vkey} f{fi} | median_ratio={med_r:.4f} "
                      f"trimmed_mean={trim_r:.4f} valid={valid_n}")

        # aggregate for this ratio
        if ratio_results:
            all_medians = [r["median"] for r in ratio_results if r["valid_pixels"] > 0]
            all_trimmed = [r["trimmed_mean"] for r in ratio_results if r["valid_pixels"] > 0]
            overall_median = float(np.mean(all_medians)) if all_medians else 0
            overall_trimmed = float(np.mean(all_trimmed)) if all_trimmed else 0
        else:
            overall_median = 0
            overall_trimmed = 0

        all_summary[ratio_str] = {
            "num_videos": len(common_videos),
            "overall_median_ratio": overall_median,
            "overall_trimmed_mean_ratio": overall_trimmed,
            "per_video": ratio_results,
        }
        print(f"\n  >>> ratio={ratio_str}: avg median pixel-wise ratio = "
              f"{overall_median:.4f} (expect ≈1.0)\n")
    # For each ratio, find median valid_pixels; if a video is below 50% of that
    # in ANY ratio, exclude it from ALL ratios
    print(f"\n{'='*60}")
    print("Filtering bad videos (low valid_pixels)...")
    print(f"{'='*60}")

    bad_videos = set()
    for ratio_str, entry in all_summary.items():
        per_video = entry["per_video"]
        valid_counts = [r["valid_pixels"] for r in per_video if r["valid_pixels"] > 0]
        if not valid_counts:
            continue
        median_valid = float(np.median(valid_counts))
        threshold = median_valid * 0.5
        for r in per_video:
            if r["valid_pixels"] < threshold:
                bad_videos.add(r["video"])
                print(f"  [EXCLUDE] {r['video']} at ratio={ratio_str}: "
                      f"valid_pixels={r['valid_pixels']} < threshold={threshold:.0f}")

    if bad_videos:
        print(f"\nExcluded {len(bad_videos)} videos: {sorted(bad_videos)}")
    else:
        print("\nNo bad videos found.")

    # Recompute aggregates without bad videos
    for ratio_str in all_summary:
        per_video = all_summary[ratio_str]["per_video"]
        filtered = [r for r in per_video if r["video"] not in bad_videos and r["valid_pixels"] > 0]
        all_medians = [r["median"] for r in filtered]
        all_trimmed = [r["trimmed_mean"] for r in filtered]
        all_summary[ratio_str]["num_videos_filtered"] = len(filtered)
        all_summary[ratio_str]["filtered_median_ratio"] = float(np.mean(all_medians)) if all_medians else 0
        all_summary[ratio_str]["filtered_trimmed_mean"] = float(np.mean(all_trimmed)) if all_trimmed else 0
    summary_path = os.path.join(save_root, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_summary, f, indent=2, default=str)
    print(f"Summary saved to {summary_path}")
    print(f"CSV saved to {csv_path}")
    csv_filtered_path = os.path.join(save_root, "ratio_summary_filtered.csv")
    with open(csv_filtered_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["crop_ratio", "video", "frame", "valid_pixels",
                         "mean_ratio", "trimmed_mean", "median_ratio", "mode_ratio"])
        for ratio_str in sorted(all_summary.keys(), key=float):
            for r in all_summary[ratio_str]["per_video"]:
                if r["video"] not in bad_videos and r["valid_pixels"] > 0:
                    writer.writerow([ratio_str, r["video"], r["frame"], r["valid_pixels"],
                                     f"{r['mean']:.4f}", f"{r['trimmed_mean']:.4f}",
                                     f"{r['median']:.4f}", f"{r['mode']:.4f}"])
    print(f"Filtered CSV saved to {csv_filtered_path}")
    print(f"\n{'='*80}")
    print(f"RAW (all videos):")
    print(f"{'Ratio':<10} {'#Vids':<8} {'Median Ratio':<15} {'Trimmed Mean':<15} {'Expected'}")
    print(f"{'-'*80}")
    for ratio_str in sorted(all_summary.keys(), key=float):
        s = all_summary[ratio_str]
        print(f"{ratio_str:<10} {s['num_videos']:<8} "
              f"{s['overall_median_ratio']:<15.4f} "
              f"{s['overall_trimmed_mean_ratio']:<15.4f} "
              f"≈1.0")
    print(f"\n{'='*80}")
    print(f"FILTERED (excluded {len(bad_videos)} bad videos):")
    print(f"{'Ratio':<10} {'#Vids':<8} {'Median Ratio':<15} {'Trimmed Mean':<15} {'Expected'}")
    print(f"{'-'*80}")
    for ratio_str in sorted(all_summary.keys(), key=float):
        s = all_summary[ratio_str]
        print(f"{ratio_str:<10} {s['num_videos_filtered']:<8} "
              f"{s['filtered_median_ratio']:<15.4f} "
              f"{s['filtered_trimmed_mean']:<15.4f} "
              f"≈1.0")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()