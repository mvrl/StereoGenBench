#!/usr/bin/env python3
"""Hash-lock model assets and stable method environments before submission."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != expected.lower():
        raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def require_within(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes its checkpoint root") from error
    return resolved


def git_head(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    value = result.stdout.strip().lower()
    if len(value) != 40:
        raise ValueError(f"invalid git HEAD at {path}")
    return value


def git_status(path: Path, source_root: Path) -> list[str]:
    relative = source_root.resolve().relative_to(path.resolve())
    result = subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            str(relative) if str(relative) != "." else ".",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return sorted(line for line in result.stdout.splitlines() if line)


def environment_fingerprint(python: Path) -> dict[str, object]:
    script = (
        "import json,sys;"
        "sys.path.insert(0,sys.argv[1]);"
        "from runtime_environment_contract import stable_runtime_fingerprint;"
        "print(json.dumps(stable_runtime_fingerprint(),sort_keys=True))"
    )
    result = subprocess.run(
        [str(python), "-c", script, str(Path(__file__).resolve().parent)],
        check=True,
        capture_output=True,
        text=True,
    )
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("runtime fingerprint is not an object")
    return value


def write_exclusive(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-lock", type=Path, required=True)
    parser.add_argument("--expected-asset-lock-sha256", required=True)
    parser.add_argument("--genstereo-python", type=Path, required=True)
    parser.add_argument("--zerostereo-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    asset_lock = args.asset_lock.resolve()
    asset_lock_hash = require_hash(
        asset_lock, args.expected_asset_lock_sha256, "model asset lock"
    )
    value = json.loads(asset_lock.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_version")
        != "stereogenbench-model-asset-lock-v1"
        or value.get("status") != "FROZEN"
    ):
        raise ValueError("model asset lock identity mismatch")

    file_records = []
    checkpoint_count = 0
    for method_key in ("genstereo", "zerostereo"):
        method = value.get(method_key)
        if not isinstance(method, dict):
            raise ValueError(f"missing asset-lock method: {method_key}")
        root = Path(str(method.get("checkpoint_root", ""))).resolve()
        files = method.get("checkpoint_files")
        if not isinstance(files, dict):
            raise ValueError(f"missing checkpoint ledger: {method_key}")
        expected_count = 9 if method_key == "genstereo" else 12
        if len(files) != expected_count:
            raise ValueError(f"checkpoint count mismatch: {method_key}")
        for relative, expected_hash in sorted(files.items()):
            path = require_within(root / relative, root, "checkpoint")
            actual = require_hash(path, str(expected_hash), "checkpoint")
            file_records.append(
                {
                    "method": method_key,
                    "kind": "checkpoint",
                    "path": str(path),
                    "sha256": actual,
                }
            )
            checkpoint_count += 1

    support_specs = [
        ("genstereo", "oracle_wrapper"),
        ("genstereo", "ops"),
        ("zerostereo", "util"),
    ]
    for method_key, field in support_specs:
        record = value[method_key].get(field)
        if not isinstance(record, dict):
            raise ValueError(f"missing support asset: {method_key}.{field}")
        path = Path(str(record.get("path", ""))).resolve()
        actual = require_hash(path, str(record.get("sha256", "")), field)
        file_records.append(
            {
                "method": method_key,
                "kind": field,
                "path": str(path),
                "sha256": actual,
            }
        )
    license_path = Path(str(value["zerostereo"].get("license_path", ""))).resolve()
    license_hash = require_hash(
        license_path,
        str(value["zerostereo"].get("license_sha256", "")),
        "ZeroStereo license",
    )
    file_records.append(
        {
            "method": "zerostereo",
            "kind": "license",
            "path": str(license_path),
            "sha256": license_hash,
        }
    )

    gen_repository = Path(
        str(value["genstereo"]["git_repository_root"])
    ).resolve()
    gen_source = Path(str(value["genstereo"]["source_root"])).resolve()
    zero_repository = Path(str(value["zerostereo"]["source_root"])).resolve()
    commits = {
        "GenStereo": git_head(gen_repository),
        "ZeroStereo": git_head(zero_repository),
    }
    if (
        commits["GenStereo"] != value["genstereo"]["git_commit"]
        or commits["ZeroStereo"] != value["zerostereo"]["git_commit"]
    ):
        raise ValueError("model repository commit mismatch")
    git_statuses = {
        "GenStereo": git_status(gen_repository, gen_source),
        "ZeroStereo": git_status(zero_repository, zero_repository),
    }
    expected_git_statuses = {
        "GenStereo": [
            " M GenStereo/GenStereo/extern/DAM2",
            " M GenStereo/GenStereo/video_to_right_genstereo.py",
        ],
        "ZeroStereo": [],
    }
    if git_statuses != expected_git_statuses:
        raise ValueError("model source-tree dirty-state mismatch")

    environments = {
        "GenStereo": environment_fingerprint(args.genstereo_python.resolve()),
        "ZeroStereo": environment_fingerprint(args.zerostereo_python.resolve()),
    }
    marker = {
        "schema_version": "stereogenbench-model-runtime-preflight-v1",
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "asset_lock": {
            "path": str(asset_lock),
            "sha256": asset_lock_hash,
        },
        "checkpoint_file_count": checkpoint_count,
        "verified_file_count": len(file_records),
        "verified_files": file_records,
        "git_commits": commits,
        "git_status_porcelain": git_statuses,
        "environments": environments,
        "preflight_source_sha256": sha256_file(Path(__file__).resolve()),
    }
    if checkpoint_count != 21 or len(file_records) != 25:
        raise ValueError("model asset verification accounting mismatch")
    write_exclusive(args.output.resolve(), marker)
    print(json.dumps({"status": "PASS", "verified_files": len(file_records)}))


if __name__ == "__main__":
    main()
