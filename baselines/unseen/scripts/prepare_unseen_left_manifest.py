#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import time
from fractions import Fraction
from pathlib import Path

WORKSPACE = Path(os.environ.get("STEREOGENBENCH_WORKSPACE", Path(__file__).resolve().parents[3]))
from typing import Any


ROOT = WORKSPACE
DATASET_ROOT = ROOT / 'data/stereo_benchmark'
SOURCE_ROOT = DATASET_ROOT / "MapUnseenInTrain"
STANDARD_ROOT = DATASET_ROOT / "StereoGenBench_unseen"
WORK_ROOT = ROOT / 'runs/baselines/unseen'
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "GenStereo"
BASE_PREP_SCRIPT = (
    ROOT
    / 'baselines/IPD_gaussian/scripts/prepare_ipd_gaussian_left_manifest.py'
)
CONDITIONS = ("IPD_Gaussian", "Uniform")
CAMERA_INDICES = range(6)
DEFAULT_TEXT_PROMPT = "a realistic stereo view of the source scene"


def load_base_module() -> Any:
    spec = importlib.util.spec_from_file_location("ipd_prepare", BASE_PREP_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load base preparation script: {BASE_PREP_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standardize MapUnseenInTrain scenes into StereoGenBench_unseen and prepare "
            "the left-to-right primary-view manifest used by baseline inference."
        )
    )
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--standard-root", type=Path, default=STANDARD_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--condition", action="append", choices=CONDITIONS)
    parser.add_argument("--map-name", action="append")
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite-links", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--save-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--preview-frame-index", type=int, default=40)
    parser.add_argument("--text-prompt", default=DEFAULT_TEXT_PROMPT)
    return parser.parse_args()


def parse_values(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                out.add(part)
    return out or None


def required_files(scene_dir: Path) -> list[Path]:
    files = [
        scene_dir / "_scene_complete.json",
        scene_dir / "baseline.json",
        scene_dir / "trajectory.json",
    ]
    for idx in CAMERA_INDICES:
        files.append(scene_dir / f"cam_{idx:02d}_rgb.mp4")
        files.append(scene_dir / f"cam_{idx:02d}_depth.mkv")
    return files


def missing_required(scene_dir: Path) -> list[str]:
    missing: list[str] = []
    for path in required_files(scene_dir):
        if not path.exists():
            missing.append(path.name)
        elif path.is_file() and path.stat().st_size == 0:
            missing.append(f"{path.name}:empty")
    return missing


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def parse_fps_rate(value: str) -> str:
    if not value or value == "0/0":
        return "15/1"
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            fps = float(num) / float(den)
        else:
            fps = float(value)
    except (ValueError, ZeroDivisionError):
        return value
    if fps <= 0:
        return "15/1"
    return str(Fraction(fps).limit_denominator(1000))


def ffprobe_video_info(video_path: Path, timeout_s: int = 20) -> tuple[int, int, int, str]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout_s)
    data = json.loads(result.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe found no video stream: {video_path}")
    stream = streams[0]
    frames_text = stream.get("nb_frames")
    if not frames_text or str(frames_text).upper() == "N/A":
        raise RuntimeError(f"ffprobe could not determine frame count: {video_path}")
    frames = int(frames_text)
    width = int(stream["width"])
    height = int(stream["height"])
    fps = parse_fps_rate(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "15/1")
    return frames, width, height, fps


def assert_primary_pair(scene_dir: Path) -> None:
    baseline = read_json(scene_dir / "baseline.json")
    primary = baseline.get("primary_stereo_pair", {})
    left = str(primary.get("left_camera", ""))
    right = str(primary.get("right_camera", ""))
    if not left.endswith("_Cam_00") or not right.endswith("_Cam_01"):
        raise ValueError(
            f"Expected primary Cam_00/Cam_01 in {scene_dir / 'baseline.json'}, "
            f"got left={left!r}, right={right!r}"
        )


def link_file(src: Path, dst: Path, overwrite_links: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if Path(os.readlink(dst)) == src:
            return
        if dst.resolve(strict=False) == src:
            return
        if not overwrite_links:
            raise FileExistsError(f"Existing symlink points elsewhere: {dst} -> {os.readlink(dst)}")
        dst.unlink()
    elif dst.exists():
        if not overwrite_links:
            return
        raise FileExistsError(f"Refusing to overwrite non-symlink path: {dst}")
    os.symlink(src, dst)


def write_text_prompt(path: Path, prompt: str, overwrite_links: bool) -> None:
    if path.exists() and not overwrite_links:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prompt.strip() + "\n", encoding="utf-8")


def standardize_scene(
    source_scene: Path,
    standard_scene: Path,
    overwrite_links: bool,
    text_prompt: str,
) -> None:
    for name in ("_scene_complete.json", "baseline.json", "trajectory.json", "raw_pose_data.json", "postprocess.log"):
        src = source_scene / name
        if src.exists():
            link_file(src, standard_scene / name, overwrite_links=overwrite_links)
    for idx in CAMERA_INDICES:
        link_file(source_scene / f"cam_{idx:02d}_rgb.mp4", standard_scene / f"cam_{idx:02d}_rgb.mp4", overwrite_links)
        link_file(source_scene / f"cam_{idx:02d}_depth.mkv", standard_scene / f"cam_{idx:02d}_depth.mkv", overwrite_links)
    link_file(source_scene / "cam_00_rgb.mp4", standard_scene / "left_rgb.mp4", overwrite_links)
    link_file(source_scene / "cam_01_rgb.mp4", standard_scene / "right_rgb.mp4", overwrite_links)
    link_file(source_scene / "cam_00_depth.mkv", standard_scene / "left_depth.mkv", overwrite_links)
    link_file(source_scene / "cam_01_depth.mkv", standard_scene / "right_depth.mkv", overwrite_links)
    write_text_prompt(standard_scene / "text_prompt", text_prompt, overwrite_links=overwrite_links)


def iter_source_scenes(source_root: Path, conditions: set[str] | None, map_filter: set[str] | None):
    wanted_conditions = conditions or set(CONDITIONS)
    for condition in CONDITIONS:
        if condition not in wanted_conditions:
            continue
        condition_root = source_root / condition
        if not condition_root.exists():
            continue
        for map_dir in sorted(path for path in condition_root.iterdir() if path.is_dir()):
            if map_filter and map_dir.name not in map_filter:
                continue
            for scene_dir in sorted(path for path in map_dir.iterdir() if path.is_dir() and path.name.startswith("scene_")):
                yield condition, map_dir.name, scene_dir


def build_scene_rows(
    base: Any,
    args: argparse.Namespace,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    condition_filter = parse_values(args.condition)
    map_filter = parse_values(args.map_name)
    sample_filter = parse_values(args.sample_id)
    scene_rows: list[dict[str, str]] = []
    incomplete_rows: list[dict[str, str]] = []

    for condition, map_name_raw, source_scene in iter_source_scenes(args.source_root, condition_filter, map_filter):
        scene_name = source_scene.name
        map_name = f"{condition}__{map_name_raw}"
        sample_id = f"{map_name}__{scene_name}"
        if sample_filter and sample_id not in sample_filter:
            continue
        missing = missing_required(source_scene)
        if missing:
            incomplete_rows.append(
                {
                    "condition": condition,
                    "map_name": map_name_raw,
                    "scene_name": scene_name,
                    "scene_dir": str(source_scene),
                    "reason": ";".join(missing),
                }
            )
            continue
        try:
            assert_primary_pair(source_scene)
        except Exception as exc:
            incomplete_rows.append(
                {
                    "condition": condition,
                    "map_name": map_name_raw,
                    "scene_name": scene_name,
                    "scene_dir": str(source_scene),
                    "reason": f"primary_pair:{exc}",
                }
            )
            continue

        try:
            frames, width, height, fps = ffprobe_video_info(source_scene / "cam_00_rgb.mp4")
        except Exception as exc:
            incomplete_rows.append(
                {
                    "condition": condition,
                    "map_name": map_name_raw,
                    "scene_name": scene_name,
                    "scene_dir": str(source_scene),
                    "reason": f"video_probe:{exc}",
                }
            )
            continue
        standard_scene = args.standard_root / condition / map_name_raw / scene_name
        standardize_scene(
            source_scene=source_scene,
            standard_scene=standard_scene,
            overwrite_links=args.overwrite_links,
            text_prompt=args.text_prompt,
        )
        scene_rows.append(
            {
                "sample_id": sample_id,
                "map_name": map_name,
                "scene_name": scene_name,
                "scene_dir": str(standard_scene),
                "left_rgb": str(standard_scene / "left_rgb.mp4"),
                "right_rgb": str(standard_scene / "right_rgb.mp4"),
                "left_depth_mkv": str(standard_scene / "left_depth.mkv"),
                "right_depth_mkv": str(standard_scene / "right_depth.mkv"),
                "baseline_json": str(standard_scene / "baseline.json"),
                "source_link_json": "",
                "frames": str(frames),
                "width": str(width),
                "height": str(height),
                "fps": fps,
            }
        )
        if args.limit is not None and len(scene_rows) >= args.limit:
            break

    scene_rows.sort(key=lambda row: row["sample_id"])
    incomplete_rows.sort(key=lambda row: (row["condition"], row["map_name"], row["scene_name"]))
    return scene_rows, incomplete_rows


def write_incomplete(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["condition", "map_name", "scene_name", "scene_dir", "reason"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    args.source_root = args.source_root.resolve()
    args.standard_root = args.standard_root.resolve()
    args.output_root = args.output_root.resolve()
    base = load_base_module()

    scene_rows, incomplete_rows = build_scene_rows(base, args)
    view_rows = base.build_view_rows(scene_rows, args.output_root)

    manifest_dir = WORK_ROOT / "manifests"
    scene_manifest = manifest_dir / "unseen_active_scenes.csv"
    view_manifest = args.output_root / "manifests" / "unseen_left_right_views.csv"
    incomplete_manifest = manifest_dir / "unseen_incomplete_scenes.csv"

    base.write_rows(scene_manifest, scene_rows, base.SCENE_FIELDS)
    base.write_rows(view_manifest, view_rows, base.VIEW_FIELDS)
    write_incomplete(incomplete_manifest, incomplete_rows)
    base.write_depth_reports(view_rows, overwrite=args.overwrite_links)

    print(f"Wrote scene manifest: {scene_manifest}")
    print(f"Wrote view manifest: {view_manifest}")
    print(f"Wrote incomplete manifest: {incomplete_manifest}")
    print(f"Complete scene rows: {len(scene_rows)}")
    print(f"Incomplete scene rows: {len(incomplete_rows)}")
    if args.manifest_only:
        print("Manifest-only mode: skipped GT disparity generation.")
        return

    status_path = args.output_root / "logs" / "prepare_gt_disparity_status.jsonl"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(view_rows, start=1):
        print(f"[{index}/{len(view_rows)}] {row['sample_view_id']} from {row['depth_mkv']}", flush=True)
        result = base.generate_one(
            row=row,
            overwrite=args.overwrite_links,
            save_dtype=args.save_dtype,
            preview_frame_index=args.preview_frame_index,
        )
        result["timestamp_unix"] = time.time()
        with status_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=True, sort_keys=True) + "\n")
    print(f"Status log: {status_path}")


if __name__ == "__main__":
    main()
