#!/usr/bin/env python
"""Build M2SVid's four-video evaluation layout from Phase-1 disparities.

The input selection.csv and disparity/<scene_id>.npy are immutable Phase-1
artifacts.  This script deterministically copies their first 16 resized frames,
forward-splats left to right with M2SVid's own scatter_image implementation,
and writes a small manifest for auditability.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m2svid_overlay/data_preprocess"))
from sgb_video_io import mp4_ok, write_mp4

REPO = Path(os.environ.get("M2SVID_ROOT", Path(__file__).resolve().parents[3] / "third_party/M2SVid"))


def read_frames(path: Path, nframes: int, size: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while len(frames) < nframes:
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != nframes:
        raise ValueError(f"{path}: expected {nframes} frames, read {len(frames)}")
    return np.stack(frames)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase1", type=Path, required=True, help=".../sim2real_eval/SVD or Argoverse")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nframes", type=int, default=16)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--fps", type=int, default=5)
    args = p.parse_args()

    sys.path.insert(0, str(REPO))
    from m2svid.warping.warping import scatter_image

    rows = list(csv.DictReader((args.phase1 / "selection.csv").open()))
    if not rows:
        raise ValueError("selection.csv is empty")
    ids: list[str] = []
    audit: list[dict[str, object]] = []
    for i, row in enumerate(rows, 1):
        sid = row["scene_id"]
        disp = np.load(args.phase1 / "disparity" / f"{sid}.npy")
        if disp.shape != (args.nframes, args.size, args.size):
            raise ValueError(f"{sid}: unexpected disparity shape {disp.shape}")
        if not np.isfinite(disp).all():
            raise ValueError(f"{sid}: disparity contains non-finite values")
        left = read_frames(Path(row["left_path"]), args.nframes, args.size)
        right = read_frames(Path(row["right_path"]), args.nframes, args.size)
        reproj, masks = [], []
        for left_frame, disparity in zip(left, disp):
            warped, mask, _ = scatter_image(
                left_frame, disparity.astype(np.float32), direction=-1,
                scale_factor=1.0, reproject_depth=True,
            )
            reproj.append(warped)
            masks.append(mask)
        reproj_np = np.stack(reproj)
        masks_np = np.stack(masks)
        outputs = [
            (left, args.out / "left_rectified" / f"{sid}-left_rectified.mp4", False),
            (right, args.out / "right_rectified" / f"{sid}-right_rectified.mp4", False),
            (reproj_np, args.out / "reprojected" / f"{sid}.mp4", False),
            (masks_np, args.out / "reprojected_mask" / f"{sid}.mp4", True),
        ]
        for frames, output_path, is_mask in outputs:
            if not mp4_ok(output_path):
                write_mp4(frames, output_path, args.fps, is_mask=is_mask)
        ids.append(sid)
        audit.append({
            "scene_id": sid, "left_path": row["left_path"], "right_path": row["right_path"],
            "baseline": row.get("baseline", ""), "frames": args.nframes,
            "median_disparity_px": float(np.median(disp)),
            "hole_fraction": float(np.mean(masks_np > 0)),
        })
        print(f"[{i}/{len(rows)}] {sid}: hole={audit[-1]['hole_fraction']:.3%}", flush=True)

    subset_dir = args.out / "subsets"
    subset_dir.mkdir(parents=True, exist_ok=True)
    (subset_dir / "test.json").write_text(json.dumps(ids, indent=2) + "\n")
    (args.out / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"DONE {len(ids)} clips -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
