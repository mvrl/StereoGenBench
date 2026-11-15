"""
StereoGenBench -> M2SVid training quads (left / right / reprojected / mask).

M2SVid trains on four folders (see m2svid.data.datasets.Stereo4dDataset):
    left_rectified/{id}-left_rectified.mp4
    right_rectified/{id}-right_rectified.mp4
    reprojected/{id}.mp4
    reprojected_mask/{id}.mp4      (mask_root)
plus a subsets/{split}.json list of ids.

StereoGenBench's rig is already a rectified lateral array with GT metric depth,
so we skip rectification/stereo-matching entirely:
  * left_rectified / right_rectified  -> symlink the raw cam_L / cam_R RGB mp4
  * reprojected / mask                -> forward-splat cam_L with PHYSICALLY EXACT
                                         disparity  d_px = fx_px * B_m / z_m
                                         through M2SVid's own `scatter_image`.

Depth codec (verified): ffv1/gray16le/1280x1280, log-compressed uint16
    q==0 -> invalid(NaN); q>=1 -> z = exp((q-1)/65534*(ln5000-ln0.1)+ln0.1) [m]

Usage:
    python stereogenbench_prepare.py smoke  --scene_dir <scene> [--pairs 0-1,0-5]
    python stereogenbench_prepare.py build  --src_root <train_root> --out_root <out>
                                            [--pair_mode narrow_wide] [--limit N] [--val_frac 0.05]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import av
import cv2

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
from m2svid.warping.warping import scatter_image  # noqa: E402

# --- StereoGenBench log-mkv depth codec -------------------------------------
LOG_LEVELS = 65534.0
LOG_MIN_M, LOG_MAX_M = 0.1, 5000.0
_LN_LO, _LN_HI = np.log(LOG_MIN_M), np.log(LOG_MAX_M)


def decode_depth_mkv(path: Path) -> np.ndarray:
    frames = []
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            q = f.to_ndarray().astype(np.float64)
            z = np.full(q.shape, np.nan, dtype=np.float32)
            m = q > 0
            z[m] = np.exp((q[m] - 1.0) / LOG_LEVELS * (_LN_HI - _LN_LO) + _LN_LO)
            frames.append(z)
    return np.stack(frames, axis=0)


def read_rgb(path: Path) -> np.ndarray:
    frames = []
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
    return np.stack(frames, axis=0)


def _mp4_ok(path: Path) -> bool:
    """True iff the mp4 opens and has a video stream (i.e. write reached container.close()
    -> moov atom present). A task killed mid-write leaves no moov -> av.open fails -> False,
    so the resume-skip regenerates it instead of trusting a truncated file."""
    try:
        c = av.open(str(path))
        ok = len(c.streams.video) > 0
        c.close()
        return ok
    except Exception:  # noqa: BLE001
        return False


def write_mp4(frames: np.ndarray, path: Path, fps: int, is_mask: bool = False):
    """frames: (T,H,W,3) uint8, or (T,H,W) uint8 when is_mask.
    Atomic: encode to a per-pid .tmp then os.replace onto the final path, so a killed
    write (incl. SIGTERM from scancel/preemption) can never leave a truncated final file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_mask and frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=3)
    T, H, W = frames.shape[:3]
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        container = av.open(str(tmp), mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = W, H
        stream.pix_fmt = "yuv420p"
        # near-lossless for masks (binary edges), visually lossless for reprojected
        stream.options = {"crf": "0" if is_mask else "12"}
        for t in range(T):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[t]), format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
        os.replace(tmp, path)  # atomic swap onto the real path
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def fx_px_from_intrinsics(bj: dict, width: int) -> float:
    k = bj["camera_intrinsics"]
    return k["focal_length_mm"] / k["sensor_width_mm"] * width


def pair_baseline_cm(bj: dict, a: int, b: int) -> float:
    lo, hi = sorted((a, b))
    for e in bj["pairwise_pairs"]:
        if sorted((e["camera_index_a"], e["camera_index_b"])) == [lo, hi]:
            return e["baseline_cm"]
    raise KeyError((a, b))


def warp_left_to_right(left_rgb, z_m, fx_px, baseline_cm):
    B_m = baseline_cm / 100.0
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = fx_px * B_m / z_m
    disp[~np.isfinite(disp)] = 0.0
    reproj, mask, _ = scatter_image(
        left_rgb, disp.astype(np.float32), direction=-1, scale_factor=1.0, reproject_depth=True
    )
    return reproj, mask, disp


def select_pairs(bj: dict, mode: str):
    pp = sorted(bj["pairwise_pairs"], key=lambda e: e["baseline_cm"])
    if mode == "primary":
        p = bj["primary_stereo_pair"]
        cam = lambda n: int(re.search(r"(\d+)$", str(n)).group(1))
        return [(cam(p["left_camera"]), cam(p["right_camera"]))]
    if mode == "all":
        return [(e["camera_index_a"], e["camera_index_b"]) for e in pp]
    # narrow_wide: closest to IPD (narrowest) + widest
    narrow = pp[0]
    wide = pp[-1]
    out = [(narrow["camera_index_a"], narrow["camera_index_b"])]
    if wide is not narrow:
        out.append((wide["camera_index_a"], wide["camera_index_b"]))
    return out


def scene_tag(scene_dir: Path) -> str:
    # .../<Family>/<Map>/scene_XXXXXX
    fam, mp, sc = scene_dir.parts[-3], scene_dir.parts[-2], scene_dir.name
    return f"{fam}__{mp}__{sc}"


def build_scene(scene_dir: Path, out_root: Path, pair_mode: str, fps: int, out_res: int = 512) -> list[str]:
    bj = json.loads((scene_dir / "baseline.json").read_text())
    ids = []
    fx = None
    # cache per-left-cam depth+rgb: all-pairs reuses each cam_L across up to 5 pairs,
    # so decode/read once per cam instead of once per pair (~2/3 fewer decodes).
    # When out_res is set, resize to out_res^2 BEFORE warping: reproj/mask stored at
    # out_res (6x less storage than native 1280, ~6x faster warp, smaller dataloader RAM).
    # depth uses NEAREST (preserve metric values, no NaN spread); rgb uses AREA (clean downscale).
    # fx is derived from out_res width so disparity is in out_res pixels.
    depth_cache: dict[int, np.ndarray] = {}
    rgb_cache: dict[int, np.ndarray] = {}
    for (L, R) in select_pairs(bj, pair_mode):
        vid = f"{scene_tag(scene_dir)}__{L:02d}{R:02d}"
        left_src = scene_dir / f"cam_{L:02d}_rgb.mp4"
        right_src = scene_dir / f"cam_{R:02d}_rgb.mp4"
        if not left_src.exists() or not right_src.exists():
            continue
        rep_out = out_root / "reprojected" / f"{vid}.mp4"
        mask_out = out_root / "reprojected_mask" / f"{vid}.mp4"
        # resume-safe: skip clips already fully generated (array reruns / requeue).
        # Verify integrity (moov present), not just existence, so a truncated file from an
        # earlier kill/preemption is rebuilt rather than trusted.
        if rep_out.exists() and mask_out.exists() and _mp4_ok(rep_out) and _mp4_ok(mask_out):
            ids.append(vid)
            continue
        # symlink left/right (no re-encode)
        for sub, src in [("left_rectified", left_src), ("right_rectified", right_src)]:
            d = out_root / sub
            d.mkdir(parents=True, exist_ok=True)
            link = d / f"{vid}-{sub}.mp4"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src.resolve())
        # warp reprojected + mask (cached depth/rgb per left cam)
        if L not in depth_cache:
            zc = decode_depth_mkv(scene_dir / f"cam_{L:02d}_depth.mkv")
            rc = read_rgb(left_src)
            if out_res:
                zc = np.stack([cv2.resize(f, (out_res, out_res), interpolation=cv2.INTER_NEAREST) for f in zc])
                rc = np.stack([cv2.resize(f, (out_res, out_res), interpolation=cv2.INTER_AREA) for f in rc])
            depth_cache[L] = zc
            rgb_cache[L] = rc
        z = depth_cache[L]
        left = rgb_cache[L]
        H, W = left.shape[1:3]
        if fx is None:
            fx = fx_px_from_intrinsics(bj, W)
        B = pair_baseline_cm(bj, L, R)
        T = min(left.shape[0], z.shape[0])
        reproj = np.empty((T, H, W, 3), np.uint8)
        mask = np.empty((T, H, W), np.uint8)
        for t in range(T):
            rp, mk, _ = warp_left_to_right(left[t], z[t], fx, B)
            reproj[t] = rp
            mask[t] = mk
        write_mp4(reproj, rep_out, fps)
        write_mp4(mask, mask_out, fps, is_mask=True)
        ids.append(vid)
    return ids


def _split_and_write(all_ids, out_root: Path, val_frac: float, tag: str):
    all_ids = sorted(set(all_ids))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(all_ids))
    n_val = max(1, int(len(all_ids) * val_frac)) if all_ids else 0
    val_ids = [all_ids[j] for j in perm[:n_val]]
    train_ids = [all_ids[j] for j in perm[n_val:]]
    sub = out_root / "subsets"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "train.json").write_text(json.dumps(sorted(train_ids), indent=1))
    (sub / "val.json").write_text(json.dumps(sorted(val_ids), indent=1))
    print(f"{tag}: {len(train_ids)} train / {len(val_ids)} val -> {sub}", flush=True)


def build(src_root: Path, out_root: Path, pair_mode: str, fps: int, limit: int,
          val_frac: float, shard=None, nshards=None, out_res=512):
    scenes = sorted(p.parent for p in src_root.rglob("_scene_complete.json"))
    if shard is not None and nshards:
        # interleaved sharding: each array task takes scenes[shard::nshards],
        # which spans all families (sorted list is IPD.../Pairwise.../Uniform... contiguous).
        scenes = scenes[shard::nshards]
        print(f"[shard {shard}/{nshards}] {len(scenes)} scenes -> {out_root} (pair_mode={pair_mode})", flush=True)
    elif limit and scenes:
        # balanced pilot subset across families (narrow + wide).
        from collections import defaultdict
        buckets = defaultdict(list)
        for s in scenes:
            rel = s.relative_to(src_root)
            fam = rel.parts[0] if len(rel.parts) > 1 else "_"
            buckets[fam].append(s)
        per = max(1, limit // len(buckets))
        picked = []
        for fam in sorted(buckets):
            picked += buckets[fam][:per]
        scenes = picked[:limit] if len(picked) >= limit else picked
        print(f"{len(scenes)} balanced scenes -> {out_root} (pair_mode={pair_mode})", flush=True)
    else:
        print(f"{len(scenes)} scenes (full) -> {out_root} (pair_mode={pair_mode})", flush=True)

    all_ids = []
    for i, sc in enumerate(scenes):
        try:
            ids = build_scene(sc, out_root, pair_mode, fps, out_res)
            all_ids += ids
            if (i + 1) % 5 == 0 or i + 1 == len(scenes):
                print(f"[{i+1}/{len(scenes)}] +{len(ids)} (total {len(all_ids)})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{i+1}/{len(scenes)}] {sc}: ERROR {e}", flush=True)

    if shard is not None and nshards:
        # each array task writes its own id-list; `finalize` merges + splits later.
        sub = out_root / "subsets"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / f"_shard_{shard:04d}.json").write_text(json.dumps(sorted(all_ids)))
        print(f"SHARD {shard} DONE: {len(all_ids)} clips", flush=True)
    else:
        _split_and_write(all_ids, out_root, val_frac, "DONE")


def finalize(out_root: Path, val_frac: float):
    """Merge all _shard_*.json id-lists from a completed array into train/val split."""
    sub = out_root / "subsets"
    shard_files = sorted(sub.glob("_shard_*.json"))
    all_ids = []
    for f in shard_files:
        all_ids += json.loads(f.read_text())
    print(f"finalize: {len(shard_files)} shard files, {len(all_ids)} ids", flush=True)
    _split_and_write(all_ids, out_root, val_frac, "FINALIZE")


# ---------------------------------------------------------------------------
def smoke(scene_dir: Path, pairs, frame_idx: int, out_dir: Path):
    bj = json.loads((scene_dir / "baseline.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    for (L, R) in pairs:
        z = decode_depth_mkv(scene_dir / f"cam_{L:02d}_depth.mkv")
        left = read_rgb(scene_dir / f"cam_{L:02d}_rgb.mp4")
        right = read_rgb(scene_dir / f"cam_{R:02d}_rgb.mp4")
        H, W = left.shape[1:3]
        fx = fx_px_from_intrinsics(bj, W)
        B = pair_baseline_cm(bj, L, R)
        t = min(frame_idx, left.shape[0] - 1, z.shape[0] - 1)
        reproj, mask, disp = warp_left_to_right(left[t], z[t], fx, B)
        d = disp[np.isfinite(disp) & (disp > 0)]
        print(f"  {L:02d}->{R:02d} B={B:7.2f}cm disp[med/p95]={np.median(d):6.1f}/{np.percentile(d,95):6.1f}px "
              f"disocc={100*mask.mean()/255:5.2f}%")
        panels.append((f"{L:02d}->{R:02d} B={B:.0f}cm", left[t], right[t], reproj, mask))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(panels); fig, ax = plt.subplots(n, 4, figsize=(16, 4 * n))
        if n == 1: ax = ax[None, :]
        for i, (tag, l, r, rp, mk) in enumerate(panels):
            for j, img in enumerate([l, r, rp, mk]):
                ax[i, j].imshow(img, cmap="gray" if j == 3 else None); ax[i, j].axis("off")
                ax[i, j].set_title(tag, fontsize=8)
        fig.tight_layout(); fig.savefig(out_dir / "smoke_warp.png", dpi=90)
        print(f"saved {out_dir/'smoke_warp.png'}")
    except Exception as e:  # noqa: BLE001
        print(f"(viz skipped: {e})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--scene_dir", required=True)
    s.add_argument("--pairs", default="0-1,0-5")
    s.add_argument("--frame", type=int, default=40)
    s.add_argument("--out", default="smoke_out")
    b = sub.add_parser("build")
    b.add_argument("--src_root", required=True)
    b.add_argument("--out_root", required=True)
    b.add_argument("--pair_mode", default="narrow_wide", choices=["narrow_wide", "all", "primary"])
    b.add_argument("--fps", type=int, default=15)
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--val_frac", type=float, default=0.05)
    b.add_argument("--shard", type=int, default=None, help="array task index (0-based)")
    b.add_argument("--nshards", type=int, default=None, help="total tasks; this one does scenes[shard::nshards]")
    b.add_argument("--out_res", type=int, default=512, help="resize to out_res^2 before warp (0=native)")
    fn = sub.add_parser("finalize")
    fn.add_argument("--out_root", required=True)
    fn.add_argument("--val_frac", type=float, default=0.05)
    a = ap.parse_args()
    if a.cmd == "smoke":
        pairs = [tuple(int(x) for x in p.split("-")) for p in a.pairs.split(",")]
        smoke(Path(a.scene_dir), pairs, a.frame, Path(a.out))
    elif a.cmd == "finalize":
        finalize(Path(a.out_root), a.val_frac)
    else:
        build(Path(a.src_root), Path(a.out_root), a.pair_mode, a.fps, a.limit, a.val_frac,
              shard=a.shard, nshards=a.nshards, out_res=a.out_res)
