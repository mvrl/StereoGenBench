#!/usr/bin/env python3
"""Map frozen release-manifest paths to the read-only raw server dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from dataset_path_map import PATH_MAP_SCHEMA_VERSION, file_sha256


PATH_FIELDS = (
    "source_rgb_relpath",
    "target_rgb_relpath",
    "source_depth_relpath",
    "target_depth_relpath",
    "baseline_relpath",
    "trajectory_relpath",
)
REQUIRED_COLUMNS = {"scene_path", "scene_label", *PATH_FIELDS}


def require_manifest(path: Path, expected_sha256: str) -> tuple[list[dict[str, str]], str]:
    actual = file_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(f"Manifest SHA256 mismatch: {actual} != {expected_sha256}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    return rows, actual


def parse_release_scene_path(value: str) -> tuple[str, str]:
    parts = Path(value).parts
    if (
        len(parts) != 5
        or parts[0] != "eval"
        or parts[1] != "MapSeenInTrain"
        or parts[2] != "Uniform"
        or not parts[3]
        or not parts[4].startswith("scene_")
    ):
        raise ValueError(f"Unexpected frozen Uniform scene path: {value!r}")
    return parts[3], parts[4]


def index_raw_scenes(
    raw_dataset_root: Path, map_names: set[str]
) -> dict[str, tuple[Path, Path, str]]:
    indexed: dict[str, tuple[Path, Path, str]] = {}
    for map_name in sorted(map_names):
        map_root = raw_dataset_root / "StereoGenBench_uniform" / map_name
        if not map_root.is_dir():
            raise FileNotFoundError(map_root)
        metadata_paths = sorted(
            map_root.glob("scene_*/_stereogenbench_uniform_source.json")
        )
        if not metadata_paths:
            raise FileNotFoundError(f"No raw scene metadata under {map_root}")
        for metadata_path in metadata_paths:
            payload = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
            label = payload.get("source_scene_label")
            if not isinstance(label, str) or not label:
                raise ValueError(f"Missing source_scene_label in {metadata_path}")
            if label in indexed:
                raise ValueError(f"Duplicate raw source_scene_label: {label}")
            indexed[label] = (
                metadata_path.parent.resolve(),
                metadata_path.resolve(),
                file_sha256(metadata_path),
            )
    return indexed


def raw_filename(release_filename: str) -> str:
    replacements = {
        "cam_00_rgb.mp4": "left_rgb.mp4",
        "cam_01_rgb.mp4": "right_rgb.mp4",
        "cam_00_depth.mkv": "left_depth.mkv",
        "cam_01_depth.mkv": "right_depth.mkv",
    }
    return replacements.get(release_filename, release_filename)


def resolve_under_root(root: Path, path: Path) -> str:
    resolved_root = root.resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Raw asset escapes dataset root: {resolved}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--raw-dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    rows, manifest_hash = require_manifest(
        args.manifest, args.expected_manifest_sha256
    )
    map_names = {parse_release_scene_path(row["scene_path"])[0] for row in rows}
    raw_index = index_raw_scenes(args.raw_dataset_root, map_names)

    scene_map: dict[str, dict[str, object]] = {}
    entries: dict[str, dict[str, object]] = {}
    for row_number, row in enumerate(rows, start=2):
        map_name, release_scene_name = parse_release_scene_path(row["scene_path"])
        scene_label = row["scene_label"].strip()
        indexed = raw_index.get(scene_label)
        if indexed is None:
            raise KeyError(
                f"No raw Uniform scene for {scene_label!r} at manifest row {row_number}"
            )
        raw_scene, metadata_path, metadata_hash = indexed
        if raw_scene.parent.name != map_name:
            raise ValueError(
                f"Scene-label map mismatch for {scene_label}: "
                f"{raw_scene.parent.name} != {map_name}"
            )
        scene_map.setdefault(
            row["scene_path"],
            {
                "scene_label": scene_label,
                "release_map_name": map_name,
                "release_scene_name": release_scene_name,
                "raw_scene_relpath": resolve_under_root(
                    args.raw_dataset_root, raw_scene
                ),
                "source_metadata_relpath": resolve_under_root(
                    args.raw_dataset_root, metadata_path
                ),
                "source_metadata_sha256": metadata_hash,
            },
        )
        if scene_map[row["scene_path"]]["scene_label"] != scene_label:
            raise ValueError(f"Conflicting release scene mapping: {row['scene_path']}")

        for field in PATH_FIELDS:
            release_relpath = row[field].strip()
            if not release_relpath:
                continue
            release_parent = Path(release_relpath).parent.as_posix()
            if release_parent != row["scene_path"]:
                raise ValueError(
                    f"{field} is outside its release scene at row {row_number}"
                )
            actual = raw_scene / raw_filename(Path(release_relpath).name)
            if not actual.is_file():
                raise FileNotFoundError(actual)
            actual_relpath = resolve_under_root(args.raw_dataset_root, actual)
            entry = {
                "actual_relpath": actual_relpath,
                "bytes": actual.stat().st_size,
                "scene_label": scene_label,
                "source_metadata_sha256": metadata_hash,
            }
            previous = entries.setdefault(release_relpath, entry)
            if previous != entry:
                raise ValueError(f"Conflicting mapping for {release_relpath}")

    payload = {
        "schema_version": PATH_MAP_SCHEMA_VERSION,
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": manifest_hash,
        "raw_dataset_root": str(args.raw_dataset_root.resolve()),
        "mapping_rule": {
            "release_scope": "eval/MapSeenInTrain/Uniform",
            "raw_scope": "StereoGenBench_uniform",
            "scene_join_key": "_stereogenbench_uniform_source.json::source_scene_label",
            "camera_aliases": {
                "cam_00": "left",
                "cam_01": "right",
                "cam_02_to_cam_05": "unchanged",
            },
        },
        "scene_count": len(scene_map),
        "entry_count": len(entries),
        "scene_map": dict(sorted(scene_map.items())),
        "entries": dict(sorted(entries.items())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(file_sha256(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
