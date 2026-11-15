#!/usr/bin/env python
"""
Step 1 of the M2SVid sim2real eval: run FoundationStereo on real stereo pairs
(camera_0 = left, camera_1 = right/GT) to get pseudo-disparity, since these real
datasets ship no GT depth. Reuses FoundationStereo's load_model + infer_disparity.

Per selected scene we save disparity for the first --nframes frames at --size^2,
so the disparity is already at the eval resolution the warp step will use.
"""
import argparse, os, sys, csv, random
import numpy as np
import cv2

FS_DIR = "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/StereoVideo/FoundationStereo"
sys.path.insert(0, FS_DIR)
os.chdir(FS_DIR)  # so `core` package imports resolve and cfg.yaml is found
from run_foundation_stereo import load_model, infer_disparity  # noqa: E402


def read_frames(path, n, size):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < n:
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="FINAL/<ds>/metadata.csv (left_path,right_path,baseline)")
    ap.add_argument("--out", required=True, help="output dir for this dataset")
    ap.add_argument("--n", type=int, default=20, help="random videos to select")
    ap.add_argument("--nframes", type=int, default=16)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=os.path.join(FS_DIR, "pretrained_models/11-33-40/model_best_bp2.pth"))
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.meta)))
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    rows = rows[: a.n]
    print(f"[disp] {a.meta}: {len(rows)} scenes selected (seed {a.seed})", flush=True)

    class MArgs:  # load_model merges __dict__ into cfg; only ckpt_path is required
        pass
    margs = MArgs()
    margs.ckpt_path = a.ckpt
    model = load_model(margs)
    print(f"[disp] model loaded: {a.ckpt}", flush=True)

    disp_dir = os.path.join(a.out, "disparity")
    os.makedirs(disp_dir, exist_ok=True)
    selection = []
    for i, r in enumerate(rows):
        lp, rp = r["left_path"], r["right_path"]
        sid = os.path.splitext(os.path.basename(lp))[0]
        try:
            L = read_frames(lp, a.nframes, a.size)
            R = read_frames(rp, a.nframes, a.size)
            T = min(len(L), len(R))
            if T == 0:
                print(f"  [{i+1}/{len(rows)}] {sid}: SKIP (no frames)", flush=True)
                continue
            disps = np.empty((T, a.size, a.size), np.float16)
            meds = []
            for t in range(T):
                d = infer_disparity(model, L[t], R[t], valid_iters=32)  # HxW, inf=invalid
                valid = np.isfinite(d)
                if valid.any():
                    meds.append(float(np.median(d[valid])))
                d = np.where(valid, d, 0.0)  # invalid -> 0 (handled as no-shift/hole in warp)
                disps[t] = d.astype(np.float16)
            np.save(os.path.join(disp_dir, f"{sid}.npy"), disps)
            selection.append([sid, lp, rp, r.get("baseline", ""), T])
            med = np.median(meds) if meds else float("nan")
            print(f"  [{i+1}/{len(rows)}] {sid}: {T}f  median disp {med:.1f}px", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i+1}/{len(rows)}] {sid}: ERROR {type(e).__name__}: {e}", flush=True)

    with open(os.path.join(a.out, "selection.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene_id", "left_path", "right_path", "baseline", "frames"])
        w.writerows(selection)
    print(f"[disp] DONE {len(selection)}/{len(rows)} scenes -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
