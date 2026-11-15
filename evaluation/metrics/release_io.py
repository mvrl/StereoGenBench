#!/usr/bin/env python3
"""Strict-JSON and privacy-safe provenance helpers for release outputs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def to_json_safe(value: Any) -> Any:
    """Recursively convert values to a strict-JSON-safe representation."""
    if isinstance(value, np.generic):
        return to_json_safe(value.item())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    return value


def json_dumps(value: Any, **kwargs: Any) -> str:
    """Serialize with RFC-compatible non-finite handling."""
    return json.dumps(to_json_safe(value), allow_nan=False, **kwargs)


def _redacted_external_reference(path: Path, label: str) -> str:
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    return f"{label}/EXTERNAL_REDACTED_{digest}"


def safe_path_reference(path: Path, root: Path | None, label: str) -> str:
    """Return a stable relative reference without exposing an absolute path."""
    candidate = Path(path).expanduser()
    if root is None:
        return _redacted_external_reference(candidate, label)
    root_resolved = Path(root).expanduser().resolve()
    candidate_resolved = candidate.resolve()
    try:
        relative = candidate_resolved.relative_to(root_resolved)
    except ValueError:
        return _redacted_external_reference(candidate_resolved, label)
    relative_text = relative.as_posix()
    return label if relative_text == "." else f"{label}/{relative_text}"


def safe_manifest_reference(value: str, label: str = "DATASET_ROOT") -> str | None:
    """Preserve safe relative manifest values and redact absolute/external ones."""
    if not value or not value.strip():
        return None
    path = Path(value)
    if not path.is_absolute() and ".." not in path.parts:
        return f"{label}/{path.as_posix()}"
    return _redacted_external_reference(path, label)


def machine_provenance(
    include: bool,
    *,
    paths: Mapping[str, Path | str | None] | None = None,
) -> dict[str, Any]:
    """Return machine provenance only after an explicit opt-in."""
    result: dict[str, Any] = {"machine_provenance_included": bool(include)}
    if not include:
        return result
    path_values: dict[str, str] = {}
    for key, value in (paths or {}).items():
        if value is None:
            continue
        path_values[str(key)] = str(Path(value).expanduser().resolve())
    result["machine_provenance"] = {
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "absolute_paths": path_values,
    }
    return result


def redact_text(
    text: str,
    *,
    roots: Mapping[str, Path | str | None] | None = None,
) -> str:
    """Redact known roots and remaining common absolute-path shapes."""
    redacted = str(text)
    replacements: list[tuple[str, str]] = []
    for label, value in (roots or {}).items():
        if value is None:
            continue
        raw = str(Path(value).expanduser().resolve())
        replacements.extend(
            [
                (raw, label),
                (raw.replace("\\", "/"), label),
            ]
        )
    for raw, label in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        redacted = redacted.replace(raw, label)
    redacted = re.sub(
        r"(?i)(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s,'\";]+",
        "<ABSOLUTE_PATH_REDACTED>",
        redacted,
    )
    redacted = re.sub(
        r"(?<![A-Za-z0-9])/(?:Users|home|root|mnt|tmp|var/tmp)/[^\s,'\";]+",
        "<ABSOLUTE_PATH_REDACTED>",
        redacted,
    )
    return redacted
