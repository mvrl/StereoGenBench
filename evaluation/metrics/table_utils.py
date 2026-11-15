"""Shared manifest grouping and table formatting."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any


def read_manifest(path: Path, source_view: str) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as handle:
        rows = [row for row in csv.DictReader(handle) if row.get('source_view') == source_view]
    return sorted(rows, key=lambda row: row['sample_view_id'])


def group_for_row(split: str, row: dict[str, str]) -> str:
    if split == 'uniform':
        return 'seen_uniform'
    if split == 'ipd_gaussian':
        return 'seen_ipd'
    view_id = row.get('sample_view_id', '')
    sample_id = row.get('sample_id', view_id) or view_id
    for prefix, group in [('IPD_Gaussian__', 'unseen_ipd'), ('Uniform__', 'unseen_uniform')]:
        if sample_id.startswith(prefix) or view_id.startswith(prefix):
            return group
    return 'unseen_unknown'


def write_csv(path: Path, rows: list[dict[str, Any]], fields=None) -> None:
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def clean_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return '-'
    try:
        return f'{float(value):.{digits}f}'
    except (TypeError, ValueError):
        return str(value)
