#!/usr/bin/env python3
"""Prepare a seen-map metric-calibration manifest from raw StereoGenBench eval data."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path

WORKSPACE = Path(os.environ.get("STEREOGENBENCH_WORKSPACE", Path(__file__).resolve().parents[2]))
from typing import Any


ROOT = WORKSPACE
DEFAULT_SOURCE_ROOT = ROOT / 'data/stereo_video/eval/MapSeenInTrain'
DEFAULT_OUTPUT_ROOT = ROOT / 'runs/baselines/evaluation/metric_calibration_controls_20260507/GenStereo'
BASE_PREP_SCRIPT = ROOT / 'baselines/IPD_gaussian/scripts/prepare_ipd_gaussian_left_manifest.py'

CONDITIONS = ("IPD_Gaussian", "Uniform")
VIEW_FIELDS = [
    "sample_view_id",
    "sample_id",
    "map_name",
    "scene_name",
    "scene_dir",
    "source_view",
    "target_view",
    "source_rgb",
    "target_rgb",
    "depth_mkv",
    "depth_npz",
    "depth_report_json",
    "baseline_json",
    "gt_disparity_npz",
    "preview_disp_png",
    "frames",
    "width",
    "height",
    "fps",
    "baseline_m",
    "fx_px",
    "needs_hflip_for_genstereo",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--condition", action="append", choices=CONDITIONS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--generate-disparity", action="store_true")
    parser.add_argument("--save-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--preview-frame-index", type=int, default=40)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--fps", default="15/1")
    return parser.parse_args()


def load_base_module() -> Any:
    spec = importlib.util.spec_from_file_location("ipd_prepare", BASE_PREP_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {BASE_PREP_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def depth_report(depth_path: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    return {
        "frame_count": int(frames),
        "frame_shape": [int(height), int(width)],
        "array_key": "depth",
        "meters_per_unit": 0.01,
        "encoding": "log",
        "min_depth_meters_supported": 0.1,
        "max_depth_meters_supported": 5000.0,
        "codec": "ffv1",
        "pixel_format": "gray16le",
        "output_mkv": str(depth_path),
    }


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=VIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def build_rows(args: argparse.Namespace, base: Any) -> list[dict[str, str]]:
    wanted = set(args.condition or CONDITIONS)
    rows: list[dict[str, str]] = []
    for condition in CONDITIONS:
        if condition not in wanted:
            continue
        branch_root = args.source_root / condition
        if not branch_root.exists():
            continue
        for map_dir in sorted(path for path in branch_root.iterdir() if path.is_dir()):
            for scene_dir in sorted(path for path in map_dir.iterdir() if path.is_dir() and path.name.startswith("scene_")):
                baseline_path = scene_dir / "baseline.json"
                if not baseline_path.exists():
                    continue
                baseline = read_json(baseline_path)
                baseline_m = base.primary_baseline_m(baseline)
                fx_px = base.focal_px_from_scene(baseline, args.width)
                if baseline_m is None or fx_px is None:
                    continue
                map_name = f"{condition}__{map_dir.name}"
                scene_name = scene_dir.name
                sample_id = f"{map_name}__{scene_name}"
                sample_view_id = f"{sample_id}__left"
                report_path = args.output_root / "depth_reports" / "left" / map_name / f"{scene_name}.json"
                gt_path = args.output_root / "gt_disparity" / "left" / map_name / f"{scene_name}.npz"
                preview_path = args.output_root / "gt_disparity_preview" / "left" / f"{sample_view_id}.png"
                row = {
                    "sample_view_id": sample_view_id,
                    "sample_id": sample_id,
                    "map_name": map_name,
                    "scene_name": scene_name,
                    "scene_dir": str(scene_dir),
                    "source_view": "left",
                    "target_view": "right",
                    "source_rgb": str(scene_dir / "cam_00_rgb.mp4"),
                    "target_rgb": str(scene_dir / "cam_01_rgb.mp4"),
                    "depth_mkv": str(scene_dir / "cam_00_depth.mkv"),
                    "depth_npz": "",
                    "depth_report_json": str(report_path),
                    "baseline_json": str(baseline_path),
                    "gt_disparity_npz": str(gt_path),
                    "preview_disp_png": str(preview_path),
                    "frames": str(args.frames),
                    "width": str(args.width),
                    "height": str(args.height),
                    "fps": args.fps,
                    "baseline_m": f"{baseline_m:.12f}",
                    "fx_px": f"{fx_px:.12f}",
                    "needs_hflip_for_genstereo": "0",
                }
                rows.append(row)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                if args.overwrite or not report_path.exists():
                    report_path.write_text(
                        json.dumps(depth_report(scene_dir / "cam_00_depth.mkv", args.frames, args.width, args.height), indent=2) + "\n",
                        encoding="utf-8",
                    )
                if args.limit is not None and len(rows) >= args.limit:
                    return sorted(rows, key=lambda item: item["sample_view_id"])
    return sorted(rows, key=lambda item: item["sample_view_id"])


def main() -> int:
    args = parse_args()
    args.source_root = args.source_root.resolve()
    args.output_root = args.output_root.resolve()
    base = load_base_module()
    rows = build_rows(args, base)
    manifest_path = args.output_root / "manifests" / "metric_calibration_seen_left_right_views.csv"
    write_rows(manifest_path, rows)
    print(f"Wrote manifest: {manifest_path}")
    print(f"Rows: {len(rows)}")
    if not args.generate_disparity:
        return 0

    status_path = args.output_root / "logs" / "prepare_gt_disparity_status.jsonl"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with status_path.open("a", encoding="utf-8") as status:
        for index, row in enumerate(rows, start=1):
            print(f"[{index}/{len(rows)}] {row['sample_view_id']}", flush=True)
            result = base.generate_one(
                row=row,
                overwrite=args.overwrite,
                save_dtype=args.save_dtype,
                preview_frame_index=args.preview_frame_index,
            )
            status.write(json.dumps(result, ensure_ascii=True, sort_keys=True) + "\n")
    print(f"Status log: {status_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
