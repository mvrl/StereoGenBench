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

REPO = Path(__file__).resolve().parents[1] / "M2SVid_code"
sys.path.insert(0, str(REPO))
from m2svid.warping.warping import scatter_image  # noqa: E402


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


def write_mp4(frames: np.ndarray, path: Path, fps: int, is_mask: bool = False) -> None:
    """Atomically write visually lossless RGB/mp4; masks retain 0/255 semantics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_mask and frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=3)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected uint8 (T,H,W,3), got {frames.shape} {frames.dtype}")
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        # The temporary name intentionally does not end in .mp4; tell PyAV the
        # muxer explicitly instead of relying on a filename extension.
        container = av.open(str(tmp), mode="w", format="mp4")
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0" if is_mask else "12"}
        for frame in frames:
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def mp4_ok(path: Path) -> bool:
    try:
        container = av.open(str(path))
        ok = bool(container.streams.video)
        container.close()
        return ok
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase1", type=Path, required=True, help=".../sim2real_eval/SVD or Argoverse")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nframes", type=int, default=16)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--fps", type=int, default=5)
    args = p.parse_args()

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
