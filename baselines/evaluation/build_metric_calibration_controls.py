#!/usr/bin/env python3
"""Build symlink prediction roots for StereoGenBench metric calibration controls."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


CONTROL_SPECS = (
    ("RenderedTarget", "target_rgb"),
    ("CopiedLeft", "source_rgb"),
    ("WrongBaselineCam02", "cam_02_rgb"),
    ("RandomRight", "random_target_rgb"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path, source_view: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("source_view") == source_view]
    return sorted(rows, key=lambda row: row["sample_view_id"])


def scene_cam(row: dict[str, str], camera: int) -> Path:
    return Path(row["scene_dir"]) / f"cam_{camera:02d}_rgb.mp4"


def link_file(src: Path, dst: Path, overwrite: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve(strict=False) == src.resolve(strict=True):
            return
        if not overwrite:
            raise FileExistsError(f"existing symlink points elsewhere: {dst}")
        dst.unlink()
    elif dst.exists():
        if not overwrite:
            return
        raise FileExistsError(f"refusing to overwrite non-symlink path: {dst}")
    os.symlink(src, dst)


def main() -> int:
    args = parse_args()
    rows = read_rows(args.manifest, args.source_view)
    if not rows:
        raise RuntimeError(f"no rows found in {args.manifest}")

    random_targets: dict[str, Path] = {}
    shift = max(1, len(rows) // 2)
    for index, row in enumerate(rows):
        other = rows[(index + shift) % len(rows)]
        if other["sample_view_id"] == row["sample_view_id"]:
            other = rows[(index + 1) % len(rows)]
        random_targets[row["sample_view_id"]] = Path(other["target_rgb"])

    counts = {name: 0 for name, _ in CONTROL_SPECS}
    for row in rows:
        sample_view_id = row["sample_view_id"]
        sources = {
            "target_rgb": Path(row["target_rgb"]),
            "source_rgb": Path(row["source_rgb"]),
            "cam_02_rgb": scene_cam(row, 2),
            "random_target_rgb": random_targets[sample_view_id],
        }
        for control_name, key in CONTROL_SPECS:
            dst = args.pred_root / control_name / sample_view_id / f"generated_{row['target_view']}.mp4"
            link_file(sources[key], dst, args.overwrite)
            counts[control_name] += 1

    for control_name, count in counts.items():
        print(f"{control_name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
