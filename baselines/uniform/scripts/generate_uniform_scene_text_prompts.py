#!/usr/bin/env python3
"""Generate one English text prompt per StereoGenBench uniform scene."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

WORKSPACE = Path(os.environ.get("STEREOGENBENCH_WORKSPACE", Path(__file__).resolve().parents[3]))
from typing import Any

import decord
import torch
from transformers import AutoModelForCausalLM, AutoProcessor


DEFAULT_MANIFEST = (
    str(WORKSPACE / 'runs/baselines/uniform/GenStereo/manifests/uniform_left_right_views.csv')
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate scene-level text_prompt files for StereoGenBench uniform "
            "using a video-to-text captioning model."
        )
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--model-id", default="microsoft/git-base-vatex")
    parser.add_argument("--output-name", default="text_prompt")
    parser.add_argument("--num-frames", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=40)
    parser.add_argument("--min-length", type=int, default=5)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status-jsonl", default=None)
    return parser.parse_args()


def load_unique_scenes(manifest: str) -> list[dict[str, str]]:
    scenes: OrderedDict[str, dict[str, str]] = OrderedDict()
    with open(manifest, newline="") as f:
        for row in csv.DictReader(f):
            scene_dir = row["scene_dir"]
            if scene_dir in scenes:
                continue
            scenes[scene_dir] = {
                "scene_dir": scene_dir,
                "source_rgb": row["source_rgb"],
                "sample_id": row.get("sample_id", ""),
                "map_name": row.get("map_name", ""),
                "scene_name": row.get("scene_name", ""),
            }
    return list(scenes.values())


def scene_shard(scenes: list[dict[str, str]], shard_index: int, num_shards: int) -> list[dict[str, str]]:
    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= shard_index < num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")
    return [scene for idx, scene in enumerate(scenes) if idx % num_shards == shard_index]


def sample_video_frames(video_path: str, num_frames: int) -> Any:
    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
    if len(vr) == 0:
        raise ValueError(f"video has no frames: {video_path}")
    if num_frames <= 1:
        indices = [len(vr) // 2]
    else:
        indices = [round(i * (len(vr) - 1) / (num_frames - 1)) for i in range(num_frames)]
    return vr.get_batch(indices).asnumpy(), indices, len(vr)


def clean_caption(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" .")
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text.rstrip() + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_status(path: str | None, record: dict[str, Any]) -> None:
    if not path:
        return
    status_path = Path(path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with status_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def main() -> int:
    args = parse_args()
    scenes = load_unique_scenes(args.manifest)
    scenes = scene_shard(scenes, args.shard_index, args.num_shards)
    if args.limit is not None:
        scenes = scenes[: args.limit]

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(
        f"Loading {args.model_id} on {device}; scenes={len(scenes)} "
        f"shard={args.shard_index}/{args.num_shards}",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    model.eval().to(device)

    ok = 0
    skipped = 0
    failed = 0
    started = time.time()

    for scene_idx, scene in enumerate(scenes):
        scene_dir = Path(scene["scene_dir"])
        output_path = scene_dir / args.output_name
        record: dict[str, Any] = {
            "scene_dir": str(scene_dir),
            "source_rgb": scene["source_rgb"],
            "model_id": args.model_id,
            "output_path": str(output_path),
            "scene_index": scene_idx,
        }
        if output_path.exists() and not args.overwrite:
            skipped += 1
            record.update({"status": "skipped_existing"})
            append_status(args.status_jsonl, record)
            print(f"[skip] {scene_dir}", flush=True)
            continue

        try:
            frames, frame_indices, video_frames = sample_video_frames(scene["source_rgb"], args.num_frames)
            inputs = processor(images=list(frames), return_tensors="pt")
            pixel_values = inputs.pixel_values.to(device)
            with torch.inference_mode():
                generated = model.generate(
                    pixel_values=pixel_values,
                    max_length=args.max_length,
                    min_length=args.min_length,
                    num_beams=args.num_beams,
                )
            decoded = processor.batch_decode(generated, skip_special_tokens=True)
            prompt = clean_caption(decoded[0] if decoded else "")
            if not prompt:
                raise RuntimeError("caption model returned an empty prompt")
            if not args.dry_run:
                write_atomic(output_path, prompt)
            ok += 1
            record.update(
                {
                    "status": "ok",
                    "prompt": prompt,
                    "frame_indices": frame_indices,
                    "video_frames": video_frames,
                    "device": device,
                }
            )
            append_status(args.status_jsonl, record)
            print(f"[ok] {scene_dir}: {prompt}", flush=True)
        except Exception as exc:
            failed += 1
            record.update({"status": "error", "error": repr(exc)})
            append_status(args.status_jsonl, record)
            print(f"[error] {scene_dir}: {exc!r}", file=sys.stderr, flush=True)

    elapsed = time.time() - started
    print(f"Done: ok={ok} skipped={skipped} failed={failed} elapsed_sec={elapsed:.1f}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
