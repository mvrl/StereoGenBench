#!/usr/bin/env python3
"""Stable software-environment fingerprint shared by preflight and GPU tasks."""

from __future__ import annotations

import hashlib
import subprocess
import sys


def stable_runtime_fingerprint() -> dict[str, object]:
    import torch

    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        check=False,
        capture_output=True,
        text=True,
    )
    freeze_text = freeze.stdout.strip()
    if freeze.returncode != 0 or not freeze_text:
        raise RuntimeError("pip freeze failed or returned an empty environment")
    freeze_lines = freeze_text.splitlines()
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "pip_freeze_sha256": hashlib.sha256(
            freeze_text.encode("utf-8")
        ).hexdigest(),
        "pip_freeze_line_count": len(freeze_lines),
    }
