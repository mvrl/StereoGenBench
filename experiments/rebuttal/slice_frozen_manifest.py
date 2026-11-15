#!/usr/bin/env python3
"""Create a hash-bound, order-preserving subset of a frozen CSV manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--selection-file", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists() or args.summary_json.exists():
        raise FileExistsError("Refusing to overwrite subset manifest artifacts")
    actual_hash = file_sha256(args.manifest)
    if actual_hash.lower() != args.expected_manifest_sha256.lower():
        raise ValueError(
            f"Parent manifest SHA256 mismatch: {actual_hash} "
            f"!= {args.expected_manifest_sha256}"
        )
    requested = list(args.sample_id)
    if args.selection_file is not None:
        requested.extend(
            line.strip()
            for line in args.selection_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if not requested:
        raise ValueError("At least one sample ID is required")
    if len(requested) != len(set(requested)):
        raise ValueError("Selection contains duplicate sample IDs")

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        if not fieldnames or "sample_id" not in fieldnames:
            raise ValueError("Manifest is missing sample_id")
        rows = list(reader)
    known = {row["sample_id"].strip() for row in rows}
    unknown = set(requested) - known
    if unknown:
        raise ValueError(f"Unknown sample IDs: {sorted(unknown)}")
    selected_set = set(requested)
    selected = [
        row for row in rows if row["sample_id"].strip() in selected_set
    ]
    if len(selected) != len(requested):
        raise AssertionError("Subset selection count mismatch")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    summary = {
        "schema_version": "stereogenbench-frozen-manifest-slice-v1",
        "parent_manifest": str(args.manifest.resolve()),
        "parent_manifest_sha256": actual_hash,
        "selection_file": (
            str(args.selection_file.resolve())
            if args.selection_file is not None
            else None
        ),
        "selection_file_sha256": (
            file_sha256(args.selection_file)
            if args.selection_file is not None
            else None
        ),
        "requested_count": len(requested),
        "output_count": len(selected),
        "ordering": "parent manifest order",
        "sample_ids": [row["sample_id"].strip() for row in selected],
        "output_manifest": str(args.output.resolve()),
        "output_manifest_sha256": file_sha256(args.output),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
