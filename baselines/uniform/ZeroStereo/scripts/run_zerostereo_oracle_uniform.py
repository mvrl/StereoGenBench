#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import socket
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


WORK_ROOT = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/ZeroStereo"
)
DEFAULT_MANIFEST = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/benchmark_model_evaluation/"
    "image_models/uniform/GenStereo/manifests/uniform_left_right_views.csv"
)
DEFAULT_OUTPUT_ROOT = WORK_ROOT / "predictions" / "ZeroStereoOracleGT"
DEFAULT_WORK_ROOT = WORK_ROOT / "work" / "ZeroStereoOracleGT"
DEFAULT_REPO = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/repos/ZeroStereo"
)
DEFAULT_PYTHON = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/"
    "conda_envs/osstereo_zerostereo/bin/python"
)
DEFAULT_STEREOGEN = Path(
    "/storage1/fs1/jacobsn/Active/user_f.qiao/projects/Ice_temp/OpenSourceStereoModels/"
    "weights/zerostereo/StereoGen"
)


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def parse_fps(value: str) -> float:
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        return float(numerator) / float(denominator)
    return float(value)


def fps_for_ffmpeg(value: str) -> str:
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        return f"{int(float(numerator))}/{int(float(denominator))}"
    parsed = float(value)
    return str(int(parsed)) if parsed.is_integer() else str(parsed)


def select_rows(
    rows: list[dict[str, str]],
    source_view: str,
    num_shards: int,
    shard_index: int,
    limit: int | None,
    sample_ids: set[str] | None = None,
) -> tuple[list[dict[str, str]], int]:
    filtered = [
        row
        for row in sorted(rows, key=lambda item: item["sample_view_id"])
        if row["source_view"] == source_view
    ]
    if sample_ids:
        filtered = [
            row
            for row in filtered
            if row["sample_view_id"] in sample_ids or row.get("sample_id") in sample_ids
        ]
    sharded = [row for index, row in enumerate(filtered) if index % num_shards == shard_index]
    if limit is not None:
        sharded = sharded[:limit]
    return sharded, len(filtered)


def chunks(items: list[dict[str, str]], size: int) -> list[list[dict[str, str]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def valid_video(path: Path, expected_frames: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frames >= expected_frames


def load_disparity_video(path: Path) -> np.ndarray:
    with np.load(path) as handle:
        key = "disp_gt" if "disp_gt" in handle.files else handle.files[0]
        disp = handle[key].astype(np.float32)
    if disp.ndim != 3:
        raise ValueError(f"Expected T x H x W disparity in {path}, got {disp.shape}")
    disp = np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)
    disp[disp < 0] = 0
    return disp


def stage_sample(row: dict[str, str], chunk_root: Path, max_frames: int | None) -> dict:
    sample_view_id = row["sample_view_id"]
    sample_root = chunk_root / sample_view_id
    left_dir = sample_root / "left"
    disp_dir = sample_root / "disparity"
    left_dir.mkdir(parents=True, exist_ok=True)
    disp_dir.mkdir(parents=True, exist_ok=True)

    disparity = load_disparity_video(Path(row["gt_disparity_npz"]))
    expected_frames = int(row["frames"])
    total_frames = min(expected_frames, disparity.shape[0])
    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    cap = cv2.VideoCapture(row["source_rgb"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {row['source_rgb']}")

    frames_staged = 0
    try:
        for frame_index in range(total_frames):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_path = left_dir / f"frame_{frame_index:06d}.png"
            disp_path = disp_dir / f"frame_{frame_index:06d}.npy"
            if not cv2.imwrite(str(frame_path), frame_bgr):
                raise RuntimeError(f"Failed to write staged frame: {frame_path}")
            np.save(disp_path, disparity[frame_index].astype(np.float32))
            frames_staged += 1
    finally:
        cap.release()

    if frames_staged == 0:
        raise RuntimeError(f"No frames staged for {sample_view_id}")
    return {
        "sample_view_id": sample_view_id,
        "sample_root": sample_root,
        "left_dir": left_dir,
        "right_dir": sample_root / "right",
        "mask_nocc_dir": sample_root / "mask_nocc",
        "mask_inpaint_dir": sample_root / "mask_inpaint",
        "frames_staged": frames_staged,
    }


def write_filelist(staged: list[dict], chunk_root: Path, filelist: Path) -> None:
    lines: list[str] = []
    for item in staged:
        left_dir = Path(item["left_dir"])
        disp_dir = left_dir.parent / "disparity"
        for frame_index in range(int(item["frames_staged"])):
            left = left_dir / f"frame_{frame_index:06d}.png"
            disp = disp_dir / f"frame_{frame_index:06d}.npy"
            lines.append(
                f"{left.relative_to(chunk_root)} dummy {disp.relative_to(chunk_root)}"
            )
    filelist.write_text("\n".join(lines) + "\n", encoding="utf-8")


def zerostereo_command(args: argparse.Namespace, chunk_root: Path, filelist: Path) -> list[str]:
    return [
        str(args.python),
        "-m",
        "accelerate.commands.launch",
        "generate_stereo.py",
        f"model.instance.pretrained_model_name_or_path={args.stereogen_weights}",
        f"dataset.MfS35K.instance.root={chunk_root}",
        f"dataset.MfS35K.instance.filelist={filelist}",
        f"seed={args.seed}",
        "dataloader.batch_size_per_gpu=1",
    ]


def assemble_video(
    right_dir: Path,
    output_video: Path,
    fps_text: str,
    frames: int,
) -> None:
    first_frame = right_dir / "frame_000000.png"
    if not first_frame.exists():
        raise FileNotFoundError(f"Missing generated first frame: {first_frame}")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = output_video.with_name(f".{output_video.name}.tmp.mp4")
    if tmp_video.exists():
        tmp_video.unlink()
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        fps_for_ffmpeg(fps_text),
        "-i",
        str(right_dir / "frame_%06d.png"),
        "-frames:v",
        str(frames),
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(tmp_video),
    ]
    subprocess.run(command, check=True)
    tmp_video.replace(output_video)


def copy_preview(staged_item: dict, output_dir: Path, preview_frame_index: int) -> None:
    frame_index = min(max(preview_frame_index, 0), int(staged_item["frames_staged"]) - 1)
    for label, directory in [
        ("source", staged_item["left_dir"]),
        ("generated", staged_item["right_dir"]),
        ("mask_nocc", staged_item["mask_nocc_dir"]),
        ("mask_inpaint", staged_item["mask_inpaint_dir"]),
    ]:
        src = Path(directory) / f"frame_{frame_index:06d}.png"
        if src.exists():
            shutil.copy2(src, output_dir / f"{label}_frame{frame_index:03d}.png")


def write_run_info(
    row: dict[str, str],
    staged_item: dict,
    output_dir: Path,
    output_video: Path,
    args: argparse.Namespace,
    command: list[str],
    elapsed_seconds: float,
    chunk_index: int,
) -> None:
    run_info = {
        "model": "ZeroStereo",
        "variant": "ZeroStereoOracleGT",
        "benchmark_tier": "G0_target_geometry",
        "metric_validity": "target_view_aligned",
        "geometry_source": "benchmark_gt_disparity",
        "target_rgb_usage": "metrics_only_not_inference",
        "sample_view_id": row["sample_view_id"],
        "sample_id": row["sample_id"],
        "source_view": row["source_view"],
        "target_view": row["target_view"],
        "source_rgb": row["source_rgb"],
        "target_rgb": row["target_rgb"],
        "gt_disparity_npz": row["gt_disparity_npz"],
        "baseline_json": row["baseline_json"],
        "baseline_m": float(row["baseline_m"]),
        "fx_px": float(row["fx_px"]),
        "source_resolution": [int(row["width"]), int(row["height"])],
        "model_working_resolution": "native unless ZeroStereo WarpDataset OOM retry downscales internally",
        "resize_mode": "native_input; ZeroStereo internal OOM retry may downscale and bicubic-upsample",
        "resize_interpolation": "none before ZeroStereo; internal downscale uses cv2 INTER_CUBIC and disparity INTER_LINEAR",
        "output_resolution": [int(row["width"]), int(row["height"])],
        "frames_rendered": int(staged_item["frames_staged"]),
        "fps": parse_fps(row["fps"]),
        "output_video": str(output_video),
        "repo": str(args.repo),
        "env_python": str(args.python),
        "stereogen_weights": str(args.stereogen_weights),
        "seed": int(args.seed),
        "command": " ".join(shlex.quote(part) for part in command),
        "chunk_index": chunk_index,
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "chunk_samples": int(args.chunk_samples),
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "output_codec": "libx264 crf18 yuv420p",
        "elapsed_seconds": elapsed_seconds,
        "timestamp_unix": time.time(),
    }
    (output_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")


def run_chunk(
    rows: list[dict[str, str]],
    args: argparse.Namespace,
    chunk_index: int,
    status_jsonl: Path,
) -> int:
    chunk_root = args.work_root / f"shard_{args.shard_index:02d}" / f"chunk_{chunk_index:04d}"
    if chunk_root.exists():
        shutil.rmtree(chunk_root)
    chunk_root.mkdir(parents=True, exist_ok=True)
    filelist = chunk_root / "filelist.txt"

    staged_by_sample: dict[str, dict] = {}
    command: list[str] | None = None
    started = time.time()
    try:
        staged = []
        for row in rows:
            item = stage_sample(row=row, chunk_root=chunk_root, max_frames=args.max_frames)
            staged.append(item)
            staged_by_sample[row["sample_view_id"]] = item
        write_filelist(staged=staged, chunk_root=chunk_root, filelist=filelist)
        command = zerostereo_command(args=args, chunk_root=chunk_root, filelist=filelist)

        if args.dry_run:
            print("Dry run command:")
            print(" ".join(shlex.quote(part) for part in command), flush=True)
            return 0

        env = os.environ.copy()
        env.setdefault("PYTHONNOUSERSITE", "1")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        subprocess.run(command, cwd=args.repo, env=env, check=True)

        failures = 0
        for row in rows:
            sample_view_id = row["sample_view_id"]
            staged_item = staged_by_sample[sample_view_id]
            output_dir = args.output_root / sample_view_id
            output_dir.mkdir(parents=True, exist_ok=True)
            output_video = output_dir / f"generated_{row['target_view']}.mp4"
            try:
                assemble_video(
                    right_dir=Path(staged_item["right_dir"]),
                    output_video=output_video,
                    fps_text=row["fps"],
                    frames=int(staged_item["frames_staged"]),
                )
                copy_preview(staged_item=staged_item, output_dir=output_dir, preview_frame_index=args.preview_frame_index)
                write_run_info(
                    row=row,
                    staged_item=staged_item,
                    output_dir=output_dir,
                    output_video=output_video,
                    args=args,
                    command=command,
                    elapsed_seconds=time.time() - started,
                    chunk_index=chunk_index,
                )
                append_jsonl(
                    status_jsonl,
                    {
                        "sample_view_id": sample_view_id,
                        "status": "generated",
                        "output_video": str(output_video),
                        "run_info_json": str(output_dir / "run_info.json"),
                        "frames_rendered": int(staged_item["frames_staged"]),
                        "timestamp_unix": time.time(),
                    },
                )
            except Exception as exc:
                failures += 1
                append_jsonl(
                    status_jsonl,
                    {
                        "sample_view_id": sample_view_id,
                        "status": "failed",
                        "stage": "assemble_or_run_info",
                        "error": repr(exc),
                        "timestamp_unix": time.time(),
                    },
                )
                if args.fail_fast:
                    raise
        return failures
    except Exception as exc:
        for row in rows:
            append_jsonl(
                status_jsonl,
                {
                    "sample_view_id": row["sample_view_id"],
                    "status": "failed",
                    "stage": "stage_or_generate",
                    "error": repr(exc),
                    "command": " ".join(shlex.quote(part) for part in command) if command else None,
                    "timestamp_unix": time.time(),
                },
            )
        if args.fail_fast:
            raise
        return len(rows)
    finally:
        if not args.keep_work and not args.dry_run and chunk_root.exists():
            shutil.rmtree(chunk_root)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ZeroStereo on StereoGenBench uniform left-to-right videos with GT disparity."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--stereogen-weights", type=Path, default=DEFAULT_STEREOGEN)
    parser.add_argument("--source-view", choices=["left"], default="left")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--sample-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--chunk-samples", type=int, default=4)
    parser.add_argument("--preview-frame-index", type=int, default=40)
    parser.add_argument("--status-jsonl", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.manifest = args.manifest.resolve()
    args.output_root = args.output_root.resolve()
    args.work_root = args.work_root.resolve()
    args.repo = args.repo.resolve()
    args.python = args.python.resolve()
    args.stereogen_weights = args.stereogen_weights.resolve()
    if args.status_jsonl is not None:
        args.status_jsonl = args.status_jsonl.resolve()

    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"Invalid shard index {args.shard_index} for {args.num_shards} shards")
    if args.chunk_samples < 1:
        raise ValueError("--chunk-samples must be >= 1")
    if not args.repo.exists():
        raise FileNotFoundError(f"ZeroStereo repo not found: {args.repo}")
    if not args.python.exists():
        raise FileNotFoundError(f"ZeroStereo python not found: {args.python}")
    if not args.stereogen_weights.exists():
        raise FileNotFoundError(f"ZeroStereo StereoGen weights not found: {args.stereogen_weights}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    status_jsonl = (
        args.status_jsonl
        or WORK_ROOT / "logs" / "zerostereo" / f"status_oracle_gt_shard_{args.shard_index:02d}.jsonl"
    )

    rows, total_filtered = select_rows(
        rows=load_manifest(args.manifest),
        source_view=args.source_view,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        limit=args.limit,
        sample_ids=set(args.sample_id or []),
    )
    selected_rows: list[dict[str, str]] = []
    for row in rows:
        expected_frames = int(row["frames"]) if args.max_frames is None else min(int(row["frames"]), args.max_frames)
        output_video = args.output_root / row["sample_view_id"] / f"generated_{row['target_view']}.mp4"
        run_info = args.output_root / row["sample_view_id"] / "run_info.json"
        if args.skip_existing and valid_video(output_video, expected_frames) and run_info.exists():
            append_jsonl(
                status_jsonl,
                {
                    "sample_view_id": row["sample_view_id"],
                    "status": "skipped_existing",
                    "output_video": str(output_video),
                    "timestamp_unix": time.time(),
                },
            )
            continue
        selected_rows.append(row)

    print(
        f"Selected {len(selected_rows)} rows for shard {args.shard_index}/{args.num_shards} "
        f"from {total_filtered} left-view rows.",
        flush=True,
    )
    failures = 0
    for chunk_index, chunk_rows in enumerate(chunks(selected_rows, args.chunk_samples)):
        print(
            f"Chunk {chunk_index + 1}: {len(chunk_rows)} samples "
            f"({chunk_rows[0]['sample_view_id']} ... {chunk_rows[-1]['sample_view_id']})",
            flush=True,
        )
        failures += run_chunk(
            rows=chunk_rows,
            args=args,
            chunk_index=chunk_index,
            status_jsonl=status_jsonl,
        )

    print(f"Status log: {status_jsonl}", flush=True)
    if failures:
        raise SystemExit(f"{failures} samples failed")


if __name__ == "__main__":
    main()
