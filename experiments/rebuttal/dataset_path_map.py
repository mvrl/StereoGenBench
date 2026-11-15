"""Hash-bound mapping from release-manifest paths to read-only raw assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


PATH_MAP_SCHEMA_VERSION = "stereogenbench-release-to-raw-path-map-v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_path_map(
    path: Path,
    *,
    expected_sha256: str,
    expected_manifest_sha256: str,
    raw_dataset_root: Path,
) -> tuple[dict[str, object], str]:
    actual_hash = file_sha256(path)
    if actual_hash.lower() != expected_sha256.lower():
        raise ValueError(
            f"Dataset path-map SHA256 mismatch: {actual_hash} != {expected_sha256}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != PATH_MAP_SCHEMA_VERSION:
        raise ValueError("Unexpected dataset path-map schema")
    if payload.get("status") != "PASS":
        raise ValueError("Dataset path map is not PASS")
    if payload.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError("Dataset path map is bound to a different manifest")
    recorded_root = payload.get("raw_dataset_root")
    if not isinstance(recorded_root, str):
        raise ValueError("Dataset path map is missing raw_dataset_root")
    if Path(recorded_root).resolve() != raw_dataset_root.resolve():
        raise ValueError("Dataset path map is bound to a different dataset root")
    entries = payload.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Dataset path map has no entries")
    return payload, actual_hash


def resolve_mapped_path(
    raw_dataset_root: Path,
    path_map: dict[str, object],
    manifest_relpath: str,
) -> Path:
    relative = manifest_relpath.strip()
    if not relative:
        raise ValueError("Manifest dataset path is empty")
    entries = path_map.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("Dataset path map entries are malformed")
    entry = entries.get(relative)
    if not isinstance(entry, dict):
        raise KeyError(f"No dataset path-map entry for {relative!r}")
    actual_relpath = entry.get("actual_relpath")
    if not isinstance(actual_relpath, str) or not actual_relpath:
        raise ValueError(f"Malformed mapped path for {relative!r}")
    candidate = Path(actual_relpath)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Unsafe mapped path for {relative!r}")
    root = raw_dataset_root.resolve()
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Mapped path escapes raw dataset root: {relative!r}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    recorded_size = entry.get("bytes")
    if not isinstance(recorded_size, int) or resolved.stat().st_size != recorded_size:
        raise ValueError(f"Mapped asset size changed for {relative!r}")
    return resolved
