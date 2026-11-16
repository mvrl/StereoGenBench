#!/usr/bin/env python3
"""Decode and freeze StereoSpace-aligned source/target RGB inputs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from dataset_path_map import load_path_map, resolve_mapped_path

from g1_utils import (
    file_sha256,
    require_new_output,
    require_sha256,
    resolve_under,
    safe_error_text,
    write_csv_exclusive,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-g1-rgb-preparation-v1"
REQUIRED_COLUMNS = {
    "sample_id",
    "scene_label",
    "frame_index",
    "width",
    "height",
    "source_rgb_relpath",
    "target_rgb_relpath",
}
INDEX_FIELDS = [
    "sample_id",
    "scene_label",
    "frame_index",
    "source_png_relpath",
    "target_png_relpath",
    "source_png_sha256",
    "target_png_sha256",
    "source_video_sha256",
    "target_video_sha256",
]
FAILURE_FIELDS = ["sample_id", "scene_label", "stage", "error_type", "error"]


def decode_rgb_frame(path: Path, frame_index: int) -> np.ndarray:
    if frame_index < 0:
        raise ValueError("frame_index must be nonnegative")
    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required to decode benchmark RGB video") from error
    with av.open(str(path), mode="r") as container:
        streams = [stream for stream in container.streams if stream.type == "video"]
        if len(streams) != 1:
            raise ValueError(f"Expected exactly one video stream: {path}")
        for decoded_index, frame in enumerate(container.decode(streams[0])):
            if decoded_index == frame_index:
                image = frame.to_ndarray(format="rgb24")
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError(f"Decoded RGB frame is malformed: {path}")
                return image
    raise IndexError(f"Frame {frame_index} is unavailable: {path}")


def stereospace_preprocess(image: np.ndarray, crop_size: int = 768) -> Image.Image:
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or crop_size <= 0
    ):
        raise ValueError("Invalid RGB image or crop size")
    source = Image.fromarray(image, mode="RGB")
    width, height = source.size
    scale = crop_size / min(width, height)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    resized = source.resize(
        (resized_width, resized_height),
        Image.Resampling.LANCZOS,
    )
    left = (resized_width - crop_size) // 2
    top = (resized_height - crop_size) // 2
    return resized.crop((left, top, left + crop_size, top + crop_size))


def _read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - set(fieldnames)
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest contains no rows")
    ids = [row["sample_id"].strip() for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Manifest sample IDs are empty or duplicated")
    return fieldnames, rows


def _selected_rows(
    rows: list[dict[str, str]],
    selection_path: Path | None,
) -> list[dict[str, str]]:
    if selection_path is None:
        return rows
    selected = [
        line.strip()
        for line in selection_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Selection is empty or contains duplicate IDs")
    by_id = {row["sample_id"].strip(): row for row in rows}
    unknown = set(selected) - set(by_id)
    if unknown:
        raise ValueError(f"Selection contains unknown IDs: {sorted(unknown)}")
    selected_set = set(selected)
    return [row for row in rows if row["sample_id"].strip() in selected_set]


def _write_sample(
    *,
    output_root: Path,
    sample_id: str,
    source: Image.Image,
    target: Image.Image,
    provenance: dict[str, object],
) -> tuple[str, str, str, str]:
    final = output_root / "samples" / sample_id
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite prepared sample: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=final.parent))
    try:
        source_path = temporary / "source.png"
        target_path = temporary / "target.png"
        source.save(source_path, format="PNG")
        target.save(target_path, format="PNG")
        source_hash = file_sha256(source_path)
        target_hash = file_sha256(target_path)
        provenance["outputs"] = {
            "source_png_sha256": source_hash,
            "target_png_sha256": target_hash,
        }
        (temporary / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        temporary.rename(final)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return (
        str((final / "source.png").relative_to(output_root).as_posix()),
        str((final / "target.png").relative_to(output_root).as_posix()),
        source_hash,
        target_hash,
    )


def prepare(
    *,
    manifest_path: Path,
    expected_manifest_sha256: str,
    dataset_root: Path,
    path_map_path: Path,
    expected_path_map_sha256: str,
    output_root: Path,
    allowed_write_root: Path,
    selection_path: Path | None = None,
    crop_size: int = 768,
) -> dict[str, object]:
    manifest_hash = require_sha256(
        manifest_path, expected_manifest_sha256, "execution manifest"
    )
    output_root = resolve_under(allowed_write_root, output_root, "prepared root")
    if output_root.exists():
        raise FileExistsError(f"Refusing to reuse prepared root: {output_root}")
    output_root.mkdir(parents=True)
    dataset_root = dataset_root.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    path_map, path_map_hash = load_path_map(
        path_map_path,
        expected_sha256=expected_path_map_sha256,
        expected_manifest_sha256=manifest_hash,
        raw_dataset_root=dataset_root,
    )
    _, rows = _read_manifest(manifest_path)
    rows = _selected_rows(rows, selection_path)

    video_hashes: dict[Path, str] = {}
    index_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for row in rows:
        sample_id = row["sample_id"].strip()
        scene_label = row["scene_label"].strip()
        stage = "validate_row"
        try:
            if not scene_label:
                raise ValueError("scene_label is empty")
            frame_index = int(row["frame_index"])
            width = int(row["width"])
            height = int(row["height"])
            if width <= 0 or height <= 0:
                raise ValueError("Manifest dimensions must be positive")
            stage = "resolve_source"
            source_video = resolve_mapped_path(
                dataset_root, path_map, row["source_rgb_relpath"]
            )
            stage = "resolve_target"
            target_video = resolve_mapped_path(
                dataset_root, path_map, row["target_rgb_relpath"]
            )
            stage = "hash_videos"
            for video in (source_video, target_video):
                if video not in video_hashes:
                    video_hashes[video] = file_sha256(video)
            stage = "decode_source"
            source_native = decode_rgb_frame(source_video, frame_index)
            stage = "decode_target"
            target_native = decode_rgb_frame(target_video, frame_index)
            if source_native.shape[:2] != (height, width):
                raise ValueError("Decoded source dimensions disagree with manifest")
            if target_native.shape[:2] != (height, width):
                raise ValueError("Decoded target dimensions disagree with manifest")
            stage = "preprocess"
            source = stereospace_preprocess(source_native, crop_size)
            target = stereospace_preprocess(target_native, crop_size)
            stage = "write_sample"
            provenance: dict[str, object] = {
                "schema_version": SCHEMA_VERSION,
                "sample_id": sample_id,
                "scene_label": scene_label,
                "frame_index": frame_index,
                "manifest_sha256": manifest_hash,
                "dataset_path_map_sha256": path_map_hash,
                "source_video": {
                    "manifest_relpath": row["source_rgb_relpath"].strip(),
                    "sha256": video_hashes[source_video],
                    "bytes": source_video.stat().st_size,
                },
                "target_video": {
                    "manifest_relpath": row["target_rgb_relpath"].strip(),
                    "sha256": video_hashes[target_video],
                    "bytes": target_video.stat().st_size,
                },
                "preprocess": {
                    "native_width": width,
                    "native_height": height,
                    "resize_rule": "crop_size/min(width,height), rounded dimensions",
                    "resampling": "PIL.Image.Resampling.LANCZOS",
                    "crop": "integer centered crop",
                    "crop_size": crop_size,
                },
            }
            (
                source_relative,
                target_relative,
                source_hash,
                target_hash,
            ) = _write_sample(
                output_root=output_root,
                sample_id=sample_id,
                source=source,
                target=target,
                provenance=provenance,
            )
            index_rows.append(
                {
                    "sample_id": sample_id,
                    "scene_label": scene_label,
                    "frame_index": frame_index,
                    "source_png_relpath": source_relative,
                    "target_png_relpath": target_relative,
                    "source_png_sha256": source_hash,
                    "target_png_sha256": target_hash,
                    "source_video_sha256": video_hashes[source_video],
                    "target_video_sha256": video_hashes[target_video],
                }
            )
        except BaseException as error:
            failures.append(
                {
                    "sample_id": sample_id,
                    "scene_label": scene_label,
                    "stage": stage,
                    "error_type": type(error).__name__,
                    "error": safe_error_text(error),
                }
            )

    index_hash = write_csv_exclusive(
        output_root / "preparation_index.csv",
        INDEX_FIELDS,
        index_rows,
        allowed_write_root,
    )
    failure_hash = write_csv_exclusive(
        output_root / "failures.csv",
        FAILURE_FIELDS,
        failures,
        allowed_write_root,
    )
    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if len(index_rows) == len(rows) and not failures else "PARTIAL",
        "manifest_sha256": manifest_hash,
        "dataset_path_map_sha256": path_map_hash,
        "selection_sha256": (
            file_sha256(selection_path) if selection_path is not None else None
        ),
        "expected_count": len(rows),
        "prepared_count": len(index_rows),
        "failure_count": len(failures),
        "crop_size": crop_size,
        "preparation_index_sha256": index_hash,
        "failure_csv_sha256": failure_hash,
    }
    summary_hash = write_json_exclusive(
        output_root / "preparation.summary.json",
        summary,
        allowed_write_root,
    )
    summary["summary_sha256"] = summary_hash
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-path-map", type=Path, required=True)
    parser.add_argument("--expected-dataset-path-map-sha256", required=True)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=768)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = prepare(
        manifest_path=args.manifest,
        expected_manifest_sha256=args.expected_manifest_sha256,
        dataset_root=args.dataset_root,
        path_map_path=args.dataset_path_map,
        expected_path_map_sha256=args.expected_dataset_path_map_sha256,
        output_root=args.output_root,
        allowed_write_root=args.allowed_write_root,
        selection_path=args.selection_file,
        crop_size=args.crop_size,
    )
    print(summary["summary_sha256"])
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

