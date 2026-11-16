#!/usr/bin/env python3
"""Verify one GPU task's stable environment before any model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from runtime_environment_contract import stable_runtime_fingerprint


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--expected-preflight-sha256", required=True)
    parser.add_argument("--method", choices=("GenStereo", "ZeroStereo"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    preflight = args.preflight.resolve()
    if sha256_file(preflight) != args.expected_preflight_sha256.lower():
        raise ValueError("model-runtime preflight SHA-256 mismatch")
    value = json.loads(preflight.read_text(encoding="utf-8"))
    if (
        value.get("schema_version")
        != "stereogenbench-model-runtime-preflight-v1"
        or value.get("status") != "PASS"
        or value.get("checkpoint_file_count") != 21
        or value.get("verified_file_count") != 25
    ):
        raise ValueError("model-runtime preflight identity mismatch")
    expected = value.get("environments", {}).get(args.method)
    observed = stable_runtime_fingerprint()
    if not isinstance(expected, dict) or observed != expected:
        raise ValueError(f"runtime environment mismatch for {args.method}")

    import torch

    if torch.cuda.is_available() is not True:
        raise RuntimeError("CUDA is unavailable before inference")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    result = {
        "schema_version": "stereogenbench-task-runtime-check-v1",
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": args.method,
        "preflight_sha256": args.expected_preflight_sha256.lower(),
        "stable_environment": observed,
        "cuda_available": True,
    }
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, output)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    print(json.dumps({"status": "PASS", "method": args.method}))


if __name__ == "__main__":
    main()
