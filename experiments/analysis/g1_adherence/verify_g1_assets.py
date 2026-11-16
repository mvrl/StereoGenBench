#!/usr/bin/env python3
"""Verify the frozen StereoSpace source, weights, and Python environment once."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import platform
from pathlib import Path
from typing import Any

from g1_utils import (
    file_sha256,
    load_json_object,
    require_sha256,
    resolve_under,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-g1-stereospace-asset-verification-v1"
LOCK_SCHEMA_VERSION = "stereogenbench-g1-stereospace-asset-lock-v1"
EXCLUDED_SOURCE_NAMES = {".source_url", ".source_branch"}


def source_tree_hash(root: Path) -> tuple[str, int]:
    """Match `sha256sum` over sorted `sha256sum` lines from the audited server."""
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in EXCLUDED_SOURCE_NAMES
        and path.suffix != ".pyc"
        and "__pycache__" not in path.parts
    )
    if not files:
        raise ValueError("StereoSpace source tree is empty")
    aggregate = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix()
        aggregate.update(f"{file_sha256(path)}  ./{relative}\n".encode("utf-8"))
    return aggregate.hexdigest(), len(files)


def _module_version(module_name: str) -> str:
    module = importlib.import_module(module_name)
    value = getattr(module, "__version__", None)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{module_name} has no string __version__")
    return value


def verify_assets(
    lock_path: Path,
    *,
    expected_lock_sha256: str,
    source_root: Path,
    weight_root: Path,
    allowed_read_root: Path,
) -> dict[str, object]:
    lock_hash = require_sha256(lock_path, expected_lock_sha256, "asset lock")
    source_root = resolve_under(allowed_read_root, source_root, "source root")
    weight_root = resolve_under(allowed_read_root, weight_root, "weight root")
    if not source_root.is_dir() or not weight_root.is_dir():
        raise FileNotFoundError("StereoSpace source or weight root is absent")

    lock = load_json_object(lock_path, "asset lock")
    if lock.get("schema_version") != LOCK_SCHEMA_VERSION:
        raise ValueError("Unexpected asset-lock schema")
    if lock.get("source_revision") != "573b97da370648a630ce56605ef1862ec22a72ac":
        raise ValueError("Asset lock does not bind the audited StereoSpace revision")
    if lock.get("model_revision") != "2601da3a3177c57433146e486e9a4ed790d2391a":
        raise ValueError("Asset lock does not bind the audited model revision")

    observed_tree_hash, file_count = source_tree_hash(source_root)
    expected_tree_hash = lock.get("source_tree_sha256sum_sha256")
    if observed_tree_hash != expected_tree_hash:
        raise ValueError(
            "StereoSpace source-tree aggregate mismatch: "
            f"{observed_tree_hash} != {expected_tree_hash}"
        )
    if file_count != lock.get("source_file_count"):
        raise ValueError("StereoSpace source file count changed")

    locked_weights = lock.get("weight_files")
    if not isinstance(locked_weights, list) or not locked_weights:
        raise ValueError("Asset lock has no weight files")
    verified_weights: list[dict[str, object]] = []
    seen: set[str] = set()
    for index, entry in enumerate(locked_weights):
        if not isinstance(entry, dict):
            raise ValueError(f"weight_files[{index}] is not an object")
        relative = entry.get("relative_path")
        expected_hash = entry.get("sha256")
        expected_bytes = entry.get("bytes")
        if (
            not isinstance(relative, str)
            or not relative
            or relative in seen
            or not isinstance(expected_hash, str)
            or isinstance(expected_bytes, bool)
            or not isinstance(expected_bytes, int)
            or expected_bytes < 1
        ):
            raise ValueError(f"Malformed or duplicate weight_files[{index}]")
        seen.add(relative)
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"Unsafe weight path: {relative}")
        path = resolve_under(weight_root, weight_root / candidate, "weight file")
        if path.stat().st_size != expected_bytes:
            raise ValueError(f"Weight byte size changed: {relative}")
        actual_hash = require_sha256(path, expected_hash, f"weight {relative}")
        verified_weights.append(
            {
                "relative_path": relative,
                "bytes": expected_bytes,
                "sha256": actual_hash,
            }
        )

    expected_versions = lock.get("runtime_versions")
    if not isinstance(expected_versions, dict) or not expected_versions:
        raise ValueError("Asset lock has no runtime_versions")
    observed_versions: dict[str, str] = {
        "python": platform.python_version(),
    }
    module_aliases = {
        "torch": "torch",
        "torchvision": "torchvision",
        "diffusers": "diffusers",
        "transformers": "transformers",
        "huggingface_hub": "huggingface_hub",
        "omegaconf": "omegaconf",
        "numpy": "numpy",
        "Pillow": "PIL",
    }
    for key, module_name in module_aliases.items():
        observed_versions[key] = _module_version(module_name)
    if observed_versions != expected_versions:
        raise ValueError(
            f"Runtime versions differ from lock: observed={observed_versions}"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "asset_lock_sha256": lock_hash,
        "source_root": str(source_root),
        "weight_root": str(weight_root),
        "source_revision": lock["source_revision"],
        "model_revision": lock["model_revision"],
        "source_tree_sha256sum_sha256": observed_tree_hash,
        "source_file_count": file_count,
        "weight_files": verified_weights,
        "runtime_versions": observed_versions,
        "license_boundary": lock.get("license_boundary"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-lock", type=Path, required=True)
    parser.add_argument("--expected-asset-lock-sha256", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--weight-root", type=Path, required=True)
    parser.add_argument("--allowed-read-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    payload = verify_assets(
        args.asset_lock,
        expected_lock_sha256=args.expected_asset_lock_sha256,
        source_root=args.source_root,
        weight_root=args.weight_root,
        allowed_read_root=args.allowed_read_root,
    )
    output_hash = write_json_exclusive(
        args.output, payload, args.allowed_write_root
    )
    print(output_hash)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

