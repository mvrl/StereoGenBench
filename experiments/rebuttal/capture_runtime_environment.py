#!/usr/bin/env python3
"""Capture method/runtime evidence without writing outside the run directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def command_output(command: list[str]) -> dict[str, object]:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return {
        "command": command,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope-path", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    import torch

    freeze = command_output([sys.executable, "-m", "pip", "freeze", "--all"])
    freeze_text = str(freeze["stdout"])
    scope_path = (args.scope_path or args.output.parent).resolve()
    disk = shutil.disk_usage(scope_path)
    payload = {
        "schema_version": "stereogenbench-runtime-environment-v1",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": args.method,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cudnn_version": torch.backends.cudnn.version(),
        "pip_freeze": freeze,
        "pip_freeze_sha256": hashlib.sha256(freeze_text.encode()).hexdigest(),
        "nvidia_smi": command_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "quota": command_output(["quota", "-s"]),
        "scope_disk_usage": {
            "path": str(scope_path),
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
        "slurm": {
            key: value
            for key, value in sorted(os.environ.items())
            if key.startswith("SLURM_") or key == "CUDA_VISIBLE_DEVICES"
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
