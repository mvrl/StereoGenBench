"""Small fail-closed utilities shared by the G1 execution scripts."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


CONDITIONS = (
    "correct",
    "half_b",
    "double_b",
    "shuffled_b",
    "wrong_fx",
    "product_matched",
)
CONDITION_SET = frozenset(CONDITIONS)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str, label: str) -> str:
    if len(expected) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected):
        raise ValueError(f"{label} expected SHA-256 is malformed")
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = file_sha256(path)
    if actual != expected.lower():
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected.lower()}, observed {actual}"
        )
    return actual


def resolve_under(root: Path, candidate: Path, label: str) -> Path:
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(f"{label} is outside allowed root: {resolved}") from error
    return resolved


def require_new_output(path: Path, allowed_root: Path, label: str) -> Path:
    resolved = resolve_under(allowed_root, path, label)
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite {label}: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def write_json_exclusive(path: Path, payload: object, allowed_root: Path) -> str:
    output = require_new_output(path, allowed_root, "JSON output")
    serialized = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(serialized)
    return file_sha256(output)


def write_csv_exclusive(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, object]],
    allowed_root: Path,
) -> str:
    output = require_new_output(path, allowed_root, "CSV output")
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return file_sha256(output)


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def load_unique_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not values:
        raise ValueError("Selection file contains no sample IDs")
    if len(values) != len(set(values)):
        raise ValueError("Selection file contains duplicate sample IDs")
    return values


def stable_sample_seed(base_seed: int, sample_id: str) -> int:
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise ValueError("base seed must be an integer")
    if not sample_id:
        raise ValueError("sample_id must be non-empty")
    material = f"stereogenbench-g1-init-v1\0{base_seed}\0{sample_id}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**63 - 1)


def safe_error_text(error: BaseException, limit: int = 500) -> str:
    text = " ".join(str(error).replace("\r", " ").replace("\n", " ").split())
    if not text:
        text = type(error).__name__
    return text[:limit]


def set_offline_environment() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

