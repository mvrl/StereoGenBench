#!/usr/bin/env python3
"""Compare the public HF Uniform release with mapped read-only server assets."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import BinaryIO


PUBLIC_PREFIX = "eval/MapSeenInTrain/Uniform"
RELEASE_ONLY_FILENAMES = {
    "scene_description_qwen_dataset_level.json",
    "scene_description_qwen_dataset_level.txt",
}
RAW_ALIASES = {
    "cam_00_rgb.mp4": "left_rgb.mp4",
    "cam_01_rgb.mp4": "right_rgb.mp4",
    "cam_00_depth.mkv": "left_depth.mkv",
    "cam_01_depth.mkv": "right_depth.mkv",
}


def stream_digest(stream: BinaryIO, digest: object) -> str:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return stream_digest(stream, hashlib.sha256())


def git_blob_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        return stream_digest(stream, digest)


def require_under(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Mapped asset escapes dataset root: {resolved}") from exc
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--path-map", type=Path, required=True)
    parser.add_argument("--expected-path-map-sha256", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-mismatch-examples", type=int, default=50)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.workers < 1 or args.workers > 8:
        raise ValueError("workers must be in [1, 8]")
    dataset_root = args.dataset_root.resolve()
    path_map_path = args.path_map.resolve()
    if file_sha256(path_map_path) != args.expected_path_map_sha256:
        raise ValueError("Dataset path-map SHA256 mismatch")
    path_map = json.loads(path_map_path.read_text(encoding="utf-8"))
    if path_map.get("status") != "PASS":
        raise ValueError("Dataset path map is not PASS")
    if Path(str(path_map["raw_dataset_root"])).resolve() != dataset_root:
        raise ValueError("Dataset path map raw root mismatch")
    scene_map = path_map.get("scene_map")
    if not isinstance(scene_map, dict):
        raise ValueError("Dataset path map has no scene map")

    public_index = json.load(sys.stdin)
    if public_index.get("prefix") != PUBLIC_PREFIX:
        raise ValueError("Unexpected public index prefix")
    records = public_index.get("files")
    if not isinstance(records, list):
        raise ValueError("Public index files must be a list")
    public_paths = [str(record["path"]) for record in records]
    if len(public_paths) != len(set(public_paths)):
        raise ValueError("Duplicate paths in public index")

    mapped: list[dict[str, object]] = []
    release_only: list[str] = []
    structural_errors: list[dict[str, object]] = []
    for record in records:
        public_path = PurePosixPath(str(record["path"]))
        if not public_path.as_posix().startswith(PUBLIC_PREFIX + "/"):
            raise ValueError(f"Public path escapes Uniform prefix: {public_path}")
        basename = public_path.name
        if basename in RELEASE_ONLY_FILENAMES:
            release_only.append(public_path.as_posix())
            continue
        scene_path = public_path.parent.as_posix()
        scene = scene_map.get(scene_path)
        if not isinstance(scene, dict):
            structural_errors.append(
                {
                    "public_path": public_path.as_posix(),
                    "error": "no_scene_mapping",
                }
            )
            continue
        raw_scene = require_under(
            dataset_root / str(scene["raw_scene_relpath"]), dataset_root
        )
        raw_path = require_under(
            raw_scene / RAW_ALIASES.get(basename, basename), dataset_root
        )
        mapped.append({**record, "raw_path": str(raw_path)})

    def compare(record: dict[str, object]) -> dict[str, object]:
        public_path = str(record["path"])
        raw_path = Path(str(record["raw_path"]))
        expected_size = int(record["size"])
        if not raw_path.is_file():
            return {
                "status": "missing",
                "public_path": public_path,
                "raw_path": str(raw_path),
                "expected_size": expected_size,
            }
        actual_size = raw_path.stat().st_size
        if actual_size != expected_size:
            return {
                "status": "size_mismatch",
                "public_path": public_path,
                "raw_path": str(raw_path),
                "expected_size": expected_size,
                "actual_size": actual_size,
            }
        digest_kind = str(record["digest_kind"])
        if digest_kind == "sha256":
            actual_digest = file_sha256(raw_path)
        elif digest_kind == "git_blob_sha1":
            actual_digest = git_blob_sha1(raw_path)
        else:
            raise ValueError(f"Unexpected digest kind: {digest_kind}")
        expected_digest = str(record["digest"])
        return {
            "status": (
                "match" if actual_digest == expected_digest else "hash_mismatch"
            ),
            "public_path": public_path,
            "raw_path": str(raw_path),
            "bytes_hashed": actual_size,
            "digest_kind": digest_kind,
            "expected_digest": expected_digest,
            "actual_digest": actual_digest,
        }

    started = time.monotonic()
    results: list[dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = [executor.submit(compare, record) for record in mapped]
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
    elapsed = time.monotonic() - started
    counts = Counter(str(result["status"]) for result in results)
    mismatches = [
        result for result in results if result.get("status") != "match"
    ]
    mapped_raw_scenes = {
        str(scene["raw_scene_relpath"])
        for scene in scene_map.values()
        if isinstance(scene, dict)
    }
    raw_uniform_root = dataset_root / "StereoGenBench_uniform"
    all_raw_scenes = {
        path.relative_to(dataset_root).as_posix()
        for map_root in raw_uniform_root.iterdir()
        if map_root.is_dir()
        for path in map_root.glob("scene_*")
        if path.is_dir()
    }
    mapped_public_filenames = {
        RAW_ALIASES.get(PurePosixPath(path).name, PurePosixPath(path).name)
        for path in public_paths
        if PurePosixPath(path).name not in RELEASE_ONLY_FILENAMES
    }
    raw_extra_names = Counter()
    for raw_scene_relpath in mapped_raw_scenes:
        for path in (dataset_root / raw_scene_relpath).iterdir():
            if path.is_file() and path.name not in mapped_public_filenames:
                raw_extra_names[path.name] += 1

    payload = {
        "schema_version": "stereogenbench-hf-server-uniform-audit-v1",
        "status": "MATCH" if not mismatches and not structural_errors else "MISMATCH",
        "public_repo_id": public_index.get("repo_id"),
        "public_revision": public_index.get("revision"),
        "public_prefix": PUBLIC_PREFIX,
        "public_file_count": len(records),
        "public_total_bytes": sum(int(record["size"]) for record in records),
        "mapped_common_file_count": len(mapped),
        "release_only_derived_file_count": len(release_only),
        "release_only_derived_filenames": sorted(RELEASE_ONLY_FILENAMES),
        "mapped_raw_scene_count": len(mapped_raw_scenes),
        "all_raw_uniform_scene_count": len(all_raw_scenes),
        "raw_uniform_scenes_outside_public_mapping": sorted(
            all_raw_scenes - mapped_raw_scenes
        ),
        "raw_extra_filename_counts_in_mapped_scenes": dict(
            sorted(raw_extra_names.items())
        ),
        "comparison_counts": dict(sorted(counts.items())),
        "structural_error_count": len(structural_errors),
        "structural_error_examples": structural_errors[
            : args.max_mismatch_examples
        ],
        "mismatch_count": len(mismatches),
        "mismatch_examples": mismatches[: args.max_mismatch_examples],
        "bytes_hashed": sum(
            int(result.get("bytes_hashed", 0)) for result in results
        ),
        "workers": args.workers,
        "elapsed_seconds": elapsed,
        "path_map": str(path_map_path),
        "path_map_sha256": args.expected_path_map_sha256,
        "dataset_root": str(dataset_root),
        "write_operations": 0,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "MATCH" else 2


if __name__ == "__main__":
    raise SystemExit(main())
