#!/usr/bin/env python3
"""Evaluate StereoGenBench uniform right-view predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
DEFAULT_MANIFEST = ROOT / "benchmark_model_evaluation/image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
DEFAULT_OUTPUT_ROOT = ROOT / "benchmark_model_evaluation/image_models/uniform/evaluation/metrics_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument(
        "--metric-validity",
        choices=["target_view_aligned", "scale_calibrated", "unaligned_diagnostic"],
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
    parser.add_argument("--border", type=int, default=3)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def load_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    with args.manifest.open("r", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("source_view") == args.source_view]
    rows = sorted(rows, key=lambda row: row["sample_view_id"])
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if row["sample_view_id"] in wanted or row.get("sample_id") in wanted]
    rows = [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_index]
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


def load_disparity(path: Path) -> np.ndarray:
    with np.load(path) as handle:
        key = "disp_gt" if "disp_gt" in handle.files else handle.files[0]
        disp = handle[key].astype(np.float32)
    if disp.ndim != 3:
        raise ValueError(f"expected T,H,W disparity in {path}, got {disp.shape}")
    return np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)


def valid_area_mask(height: int, width: int, border: int) -> np.ndarray:
    mask = np.ones((height, width), dtype=bool)
    if border > 0:
        mask[:border, :] = False
        mask[-border:, :] = False
        mask[:, :border] = False
        mask[:, -border:] = False
    return mask


def non_disocclusion_mask(disp: np.ndarray, height: int, width: int, border: int) -> tuple[np.ndarray, np.ndarray]:
    if disp.shape != (height, width):
        disp = cv2.resize(disp, (width, height), interpolation=cv2.INTER_LINEAR)
    disp = np.nan_to_num(disp.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    yy, xx = np.indices((height, width), dtype=np.int32)
    xr = np.rint(xx.astype(np.float32) - disp).astype(np.int32)
    valid = np.isfinite(disp) & (disp > 0.0) & (xr >= 0) & (xr < width)
    hit = np.zeros((height, width), dtype=bool)
    ys, xs = np.nonzero(valid)
    hit[ys, xr[ys, xs]] = True
    area = valid_area_mask(height, width, border)
    non_disocclusion = hit & area
    disocclusion = (~hit) & area
    return non_disocclusion, disocclusion


def masked_mse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    diff = pred.astype(np.float32) - target.astype(np.float32)
    if mask is not None:
        if not np.any(mask):
            return None
        diff = diff[mask]
    return float(np.mean(diff * diff))


def psnr_from_mse(mse: float | None) -> float | None:
    if mse is None:
        return None
    if mse <= 0.0:
        return float("inf")
    return 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)


def mean_or_none(values: list[float]) -> float | None:
    finite = [value for value in values if value is not None and not math.isnan(value)]
    if not finite:
        return None
    if any(math.isinf(value) for value in finite):
        return float("inf")
    return float(np.mean(finite))


def to_jsonable(value: Any) -> Any:
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return value


class LpipsMetric:
    def __init__(self, net: str, device: str) -> None:
        import lpips
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.torch = torch
        self.device = torch.device(device)
        self.loss = lpips.LPIPS(net=net).to(self.device).eval()

    def __call__(self, pred: np.ndarray, target: np.ndarray) -> float:
        torch = self.torch
        pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float()
        target_t = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).float()
        pred_t = (pred_t / 127.5 - 1.0).to(self.device)
        target_t = (target_t / 127.5 - 1.0).to(self.device)
        with torch.inference_mode():
            value = self.loss(pred_t, target_t)
        return float(value.detach().cpu().item())


def evaluate_sample(row: dict[str, str], args: argparse.Namespace, lpips_metric: LpipsMetric | None) -> dict[str, Any]:
    sample_view_id = row["sample_view_id"]
    pred_video = args.pred_root / sample_view_id / f"generated_{row['target_view']}.mp4"
    target_video = Path(row["target_rgb"])
    if not pred_video.exists():
        raise FileNotFoundError(f"missing prediction: {pred_video}")
    if not target_video.exists():
        raise FileNotFoundError(f"missing target: {target_video}")

    pred_info = video_info(pred_video)
    target_info = video_info(target_video)
    if not pred_info["opened"] or not target_info["opened"]:
        raise RuntimeError(f"could not open prediction/target video for {sample_view_id}")

    pred_cap = cv2.VideoCapture(str(pred_video))
    target_cap = cv2.VideoCapture(str(target_video))
    disp = load_disparity(Path(row["gt_disparity_npz"]))
    height = int(row["height"])
    width = int(row["width"])

    psnr_full: list[float] = []
    psnr_non: list[float] = []
    psnr_dis: list[float] = []
    ssim_full: list[float] = []
    ssim_non: list[float] = []
    ssim_dis: list[float] = []
    lpips_full: list[float] = []
    frames_used = 0
    frames_seen = 0
    try:
        max_frames = args.max_frames or min(int(row["frames"]), pred_info["frames"], target_info["frames"], disp.shape[0])
        while frames_seen < max_frames:
            pred = read_next_rgb(pred_cap)
            target = read_next_rgb(target_cap)
            if pred is None or target is None:
                break
            frame_idx = frames_seen
            frames_seen += 1
            if frame_idx % args.frame_stride != 0:
                continue
            if target.shape[:2] != (height, width):
                target = cv2.resize(target, (width, height), interpolation=cv2.INTER_AREA)
            if pred.shape[:2] != (height, width):
                pred = cv2.resize(pred, (width, height), interpolation=cv2.INTER_CUBIC)
            non_mask, dis_mask = non_disocclusion_mask(disp[min(frame_idx, disp.shape[0] - 1)], height, width, args.border)

            psnr_full.append(psnr_from_mse(masked_mse(pred, target)) or float("nan"))
            non_value = psnr_from_mse(masked_mse(pred, target, non_mask))
            dis_value = psnr_from_mse(masked_mse(pred, target, dis_mask))
            if non_value is not None:
                psnr_non.append(non_value)
            if dis_value is not None:
                psnr_dis.append(dis_value)

            ssim_value, ssim_map = structural_similarity(
                target,
                pred,
                channel_axis=2,
                data_range=255,
                full=True,
            )
            ssim_full.append(float(ssim_value))
            ssim_map_2d = np.mean(ssim_map, axis=2) if ssim_map.ndim == 3 else ssim_map
            if np.any(non_mask):
                ssim_non.append(float(np.mean(ssim_map_2d[non_mask])))
            if np.any(dis_mask):
                ssim_dis.append(float(np.mean(ssim_map_2d[dis_mask])))

            if lpips_metric is not None:
                lpips_full.append(lpips_metric(pred, target))
            frames_used += 1
    finally:
        pred_cap.release()
        target_cap.release()

    if frames_used == 0:
        raise RuntimeError(f"no frames evaluated for {sample_view_id}")

    return {
        "status": "ok",
        "model_name": args.model_name,
        "variant": args.variant,
        "metric_validity": args.metric_validity,
        "sample_view_id": sample_view_id,
        "sample_id": row["sample_id"],
        "map_name": row["map_name"],
        "scene_name": row["scene_name"],
        "prediction": str(pred_video),
        "target_rgb": str(target_video),
        "gt_disparity_npz": row["gt_disparity_npz"],
        "frames_expected": int(row["frames"]),
        "frames_evaluated": frames_used,
        "frame_stride": args.frame_stride,
        "pred_frames": pred_info["frames"],
        "target_frames": target_info["frames"],
        "psnr_full": mean_or_none(psnr_full),
        "psnr_non_disocclusion": mean_or_none(psnr_non),
        "psnr_disocclusion": mean_or_none(psnr_dis),
        "ssim_full": mean_or_none(ssim_full),
        "ssim_non_disocclusion": mean_or_none(ssim_non),
        "ssim_disocclusion": mean_or_none(ssim_dis),
        "lpips_full": mean_or_none(lpips_full) if lpips_metric is not None else None,
        "lpips_net": args.lpips_net if lpips_metric is not None else None,
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "timestamp_unix": time.time(),
    }


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for record in records:
        for key in record:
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

    args.pred_root = args.pred_root.resolve()
    out_root = (args.output_root / args.model_name / args.variant).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    status_jsonl = args.status_jsonl or out_root / "logs" / f"status_shard_{args.shard_index}.jsonl"
    rows = load_rows(args)
    lpips_metric = None if args.no_lpips else LpipsMetric(args.lpips_net, args.device)
    shard_records: list[dict[str, Any]] = []
    failures = 0

    print(f"Selected {len(rows)} rows for {args.model_name}/{args.variant} shard {args.shard_index}/{args.num_shards}", flush=True)
    for row in rows:
        sample_view_id = row["sample_view_id"]
        sample_dir = out_root / sample_view_id
        sample_json = sample_dir / "metrics.json"
        if args.skip_existing and sample_json.exists() and sample_json.stat().st_size > 0:
            append_jsonl(status_jsonl, {"sample_view_id": sample_view_id, "status": "skipped_existing", "metrics_json": str(sample_json)})
            continue
        started = time.time()
        try:
            record = evaluate_sample(row, args, lpips_metric)
            record["elapsed_seconds"] = time.time() - started
            sample_dir.mkdir(parents=True, exist_ok=True)
            sample_json.write_text(json.dumps(record, indent=2, sort_keys=True, default=to_jsonable), encoding="utf-8")
            append_jsonl(status_jsonl, {"sample_view_id": sample_view_id, "status": "ok", "metrics_json": str(sample_json), "elapsed_seconds": record["elapsed_seconds"]})
            shard_records.append(record)
            print(json.dumps({"sample_view_id": sample_view_id, "status": "ok", "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            payload = {
                "sample_view_id": sample_view_id,
                "status": "error",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "elapsed_seconds": time.time() - started,
            }
            append_jsonl(status_jsonl, payload)
            print(json.dumps(payload), flush=True)
            if args.fail_fast:
                raise

    write_csv(out_root / "shards" / f"metrics_shard_{args.shard_index}.csv", shard_records)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
