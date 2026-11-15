#!/usr/bin/env python3
"""Verify every source/checkpoint hash in a frozen model asset lock."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected: str) -> dict[str, object]:
    actual = file_sha256(path)
    return {
        "path": str(path),
        "expected_sha256": expected,
        "actual_sha256": actual,
        "bytes": path.stat().st_size,
        "status": "PASS" if actual == expected else "FAIL",
    }


def checkpoint_records(method: dict[str, object]) -> list[dict[str, object]]:
    root = Path(str(method["checkpoint_root"]))
    files = method["checkpoint_files"]
    if not isinstance(files, dict):
        raise ValueError("checkpoint_files must be an object")
    return [
        verify_file(root / relative, str(expected))
        for relative, expected in sorted(files.items())
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    lock = json.loads(args.asset_lock.read_text(encoding="utf-8"))
    gen = lock["genstereo"]
    zero = lock["zerostereo"]
    records = {
        "genstereo_wrapper": verify_file(
            Path(gen["oracle_wrapper"]["path"]),
            gen["oracle_wrapper"]["sha256"],
        ),
        "genstereo_ops": verify_file(
            Path(gen["ops"]["path"]), gen["ops"]["sha256"]
        ),
        "genstereo_checkpoints": checkpoint_records(gen),
        "zerostereo_license": verify_file(
            Path(zero["license_path"]), zero["license_sha256"]
        ),
        "zerostereo_util": verify_file(
            Path(zero["util"]["path"]), zero["util"]["sha256"]
        ),
        "zerostereo_checkpoints": checkpoint_records(zero),
    }
    flat = [
        records["genstereo_wrapper"],
        records["genstereo_ops"],
        *records["genstereo_checkpoints"],
        records["zerostereo_license"],
        records["zerostereo_util"],
        *records["zerostereo_checkpoints"],
    ]
    status = "PASS" if all(item["status"] == "PASS" for item in flat) else "FAIL"
    payload = {
        "schema_version": "stereogenbench-model-asset-verification-v1",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "asset_lock": str(args.asset_lock.resolve()),
        "asset_lock_sha256": file_sha256(args.asset_lock),
        "status": status,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if status != "PASS":
        raise RuntimeError("One or more model assets failed hash verification")
    print(file_sha256(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
