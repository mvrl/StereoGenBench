#!/usr/bin/env python3
"""Validate expected release canonicalization after the full media hash audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath


LEFT_TOKEN = b'"output_stem": "left"'
RIGHT_TOKEN = b'"output_stem": "right"'
PUBLIC_LEFT_TOKEN = b'"output_stem": "cam_00"'
PUBLIC_RIGHT_TOKEN = b'"output_stem": "cam_01"'
PUBLIC_PREFIX = "eval/MapSeenInTrain/Uniform"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA256 mismatch: {actual} != {expected}")
    return actual


def require_under(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes root: {resolved}") from exc
    return resolved


def git_blob_sha1(content: bytes) -> str:
    digest = hashlib.sha1()
    digest.update(b"blob " + str(len(content)).encode("ascii") + b"\0")
    digest.update(content)
    return digest.hexdigest()


def canonicalize_trajectory(raw: bytes) -> bytes:
    if raw.count(LEFT_TOKEN) != 1 or raw.count(RIGHT_TOKEN) != 1:
        raise ValueError("Trajectory output_stem tokens are not unique")
    transformed = raw.replace(LEFT_TOKEN, PUBLIC_LEFT_TOKEN)
    transformed = transformed.replace(RIGHT_TOKEN, PUBLIC_RIGHT_TOKEN)
    if not transformed.endswith(b"\r\n"):
        transformed += b"\r\n"
    return transformed


def write_json_atomic_exclusive(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--path-map", type=Path, required=True)
    parser.add_argument("--expected-path-map-sha256", required=True)
    parser.add_argument("--hf-index", type=Path, required=True)
    parser.add_argument("--expected-hf-index-sha256", required=True)
    parser.add_argument("--raw-audit", type=Path, required=True)
    parser.add_argument("--expected-raw-audit-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_root = args.run_root.resolve()
    output = require_under(args.output, run_root, "output")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    path_map_path = require_under(args.path_map, run_root, "path map")
    index_path = require_under(args.hf_index, run_root, "HF index")
    raw_audit_path = require_under(args.raw_audit, run_root, "raw audit")
    path_map_hash = require_hash(
        path_map_path, args.expected_path_map_sha256, "path map"
    )
    index_hash = require_hash(
        index_path, args.expected_hf_index_sha256, "HF index"
    )
    raw_audit_hash = require_hash(
        raw_audit_path, args.expected_raw_audit_sha256, "raw audit"
    )

    raw_audit = json.loads(raw_audit_path.read_text(encoding="utf-8"))
    if raw_audit.get("structural_error_count") != 0:
        raise ValueError("Raw audit contains structural errors")
    if raw_audit.get("comparison_counts") != {
        "match": 3934,
        "size_mismatch": 281,
    }:
        raise ValueError("Unexpected raw-audit comparison counts")
    if raw_audit.get("mismatch_count") != 281:
        raise ValueError("Unexpected raw-audit mismatch count")
    if raw_audit.get("mapped_raw_scene_count") != 281:
        raise ValueError("Unexpected mapped scene count")
    if raw_audit.get("release_only_derived_file_count") != 562:
        raise ValueError("Unexpected release-only file count")

    hf_index = json.loads(index_path.read_text(encoding="utf-8"))
    records = hf_index.get("files")
    if not isinstance(records, list):
        raise ValueError("HF index files must be a list")
    trajectories = {
        str(record["path"]): record
        for record in records
        if PurePosixPath(str(record["path"])).name == "trajectory.json"
    }
    media = [
        record
        for record in records
        if PurePosixPath(str(record["path"])).suffix in {".mp4", ".mkv"}
    ]
    direct_metadata = [
        record
        for record in records
        if PurePosixPath(str(record["path"])).name
        in {"baseline.json", "_scene_complete.json"}
    ]
    if len(trajectories) != 281 or len(media) != 3372:
        raise ValueError("Unexpected HF Uniform inventory")
    if len(direct_metadata) != 562:
        raise ValueError("Unexpected direct metadata inventory")

    path_map = json.loads(path_map_path.read_text(encoding="utf-8"))
    dataset_root = args.dataset_root.resolve()
    if Path(str(path_map["raw_dataset_root"])).resolve() != dataset_root:
        raise ValueError("Dataset root mismatch")
    scene_map = path_map["scene_map"]
    canonicalized = []
    for public_path, record in sorted(trajectories.items()):
        scene_path = PurePosixPath(public_path).parent.as_posix()
        scene = scene_map.get(scene_path)
        if not isinstance(scene, dict):
            raise ValueError(f"No scene mapping for {scene_path}")
        raw_path = require_under(
            dataset_root
            / str(scene["raw_scene_relpath"])
            / "trajectory.json",
            dataset_root,
            "raw trajectory",
        )
        raw = raw_path.read_bytes()
        transformed = canonicalize_trajectory(raw)
        expected_size = int(record["size"])
        expected_digest = str(record["digest"])
        actual_digest = git_blob_sha1(transformed)
        if len(transformed) != expected_size:
            raise ValueError(f"Canonical trajectory size mismatch: {public_path}")
        if actual_digest != expected_digest:
            raise ValueError(f"Canonical trajectory hash mismatch: {public_path}")
        canonicalized.append(
            {
                "public_path": public_path,
                "raw_relpath": raw_path.relative_to(dataset_root).as_posix(),
                "raw_bytes": len(raw),
                "public_bytes": len(transformed),
                "public_git_blob_sha1": actual_digest,
            }
        )

    extra_scenes = raw_audit.get(
        "raw_uniform_scenes_outside_public_mapping"
    )
    if not isinstance(extra_scenes, list) or len(extra_scenes) != 5:
        raise ValueError("Unexpected raw-only Uniform scene count")
    payload = {
        "schema_version": "stereogenbench-hf-server-uniform-final-audit-v1",
        "status": "MATCH_IN_EXPERIMENT_SCOPE",
        "whole_server_tree_is_public_mirror": False,
        "public_repo_id": hf_index["repo_id"],
        "public_revision": hf_index["revision"],
        "public_scope": PUBLIC_PREFIX,
        "mapped_scene_count": 281,
        "media_byte_identical": {
            "status": "PASS",
            "file_count": 3372,
            "bytes_hashed": sum(int(record["size"]) for record in media),
            "comparison": "server SHA256 equals public HF LFS SHA256",
        },
        "direct_metadata_byte_identical": {
            "status": "PASS",
            "file_count": 562,
            "bytes_hashed": sum(
                int(record["size"]) for record in direct_metadata
            ),
            "filenames": ["_scene_complete.json", "baseline.json"],
        },
        "trajectory_release_canonicalization": {
            "status": "PASS",
            "file_count": len(canonicalized),
            "rule": (
                "exact output_stem left/right aliases become cam_00/cam_01; "
                "append CRLF; no JSON reserialization"
            ),
            "records": canonicalized,
        },
        "release_only_derived_description_file_count": 562,
        "raw_uniform_scene_count": raw_audit[
            "all_raw_uniform_scene_count"
        ],
        "raw_only_scene_count": len(extra_scenes),
        "raw_only_scenes": extra_scenes,
        "raw_extra_filename_counts_in_mapped_scenes": raw_audit[
            "raw_extra_filename_counts_in_mapped_scenes"
        ],
        "inputs": {
            "path_map": str(path_map_path),
            "path_map_sha256": path_map_hash,
            "hf_index": str(index_path),
            "hf_index_sha256": index_hash,
            "raw_audit": str(raw_audit_path),
            "raw_audit_sha256": raw_audit_hash,
        },
        "write_scope": str(run_root),
        "dataset_access": "read_only",
    }
    write_json_atomic_exclusive(output, payload)
    print(file_sha256(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
