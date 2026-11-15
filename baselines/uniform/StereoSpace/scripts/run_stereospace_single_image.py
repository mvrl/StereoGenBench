#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

WORKSPACE = Path(os.environ.get("STEREOGENBENCH_WORKSPACE", Path(__file__).resolve().parents[4]))
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

STEREOSPACE_REPO = WORKSPACE / 'third_party/stereospace'

sys.path.insert(0, str(STEREOSPACE_REPO))
import inference as stereospace_inference  # noqa: E402


def fetch_state_dict_local_first(model_path: str, weight_name: str, subfolder: str | None = None):
    """Let StereoSpace load mirrored local weights without calling Hugging Face."""
    root = Path(model_path)
    if root.exists():
        weight_path = root / weight_name if subfolder is None else root / subfolder / weight_name
        if not weight_path.exists():
            raise FileNotFoundError(f"Missing local StereoSpace weight: {weight_path}")
        return torch.load(weight_path, map_location="cpu", weights_only=True)

    from huggingface_hub import hf_hub_download

    file_path = hf_hub_download(model_path, weight_name, subfolder=subfolder)
    return torch.load(file_path, map_location="cpu", weights_only=True)


def parse_intrinsics(values: str | None) -> list[float] | None:
    if not values:
        return None
    out = [float(v) for v in values.replace(",", " ").split()]
    if len(out) != 9:
        raise ValueError(f"Expected 9 intrinsics values, got {len(out)}: {values}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StereoSpace on one image with local weights.")
    parser.add_argument("--input", required=True, help="Input image path.")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--config", required=True, help="StereoSpace yaml config.")
    parser.add_argument("--baseline", required=True, type=float)
    parser.add_argument("--src-intrinsics", default=None, help="9 row-major K values.")
    parser.add_argument("--tgt-intrinsics", default=None, help="9 row-major K values.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--run-info", required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    stereospace_inference.StereoSpace.fetch_state_dict = staticmethod(fetch_state_dict_local_first)

    config = OmegaConf.load(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    run_args = SimpleNamespace(
        input=args.input,
        output=str(output),
        config=args.config,
        baseline=args.baseline,
        src_intrinsics=parse_intrinsics(args.src_intrinsics),
        tgt_intrinsics=parse_intrinsics(args.tgt_intrinsics),
        batch_size=args.batch_size,
    )

    started = time.time()
    stereospace_inference.generate_novel_view(run_args, config)
    elapsed = time.time() - started

    generated = sorted(output.glob("*_generated_*.png"))
    source = sorted(output.glob("*_source.png"))
    sbs = sorted(output.glob("*_sbs.png"))
    anaglyph = sorted(output.glob("*_anaglyph.png"))
    if not generated:
        raise RuntimeError(f"StereoSpace completed but no generated png was found in {output}")

    info = {
        "status": "ok",
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "input": args.input,
        "output": str(output),
        "config": args.config,
        "baseline": args.baseline,
        "src_intrinsics": run_args.src_intrinsics,
        "tgt_intrinsics": run_args.tgt_intrinsics,
        "elapsed_seconds": elapsed,
        "generated": [str(p) for p in generated],
        "source": [str(p) for p in source],
        "sbs": [str(p) for p in sbs],
        "anaglyph": [str(p) for p in anaglyph],
    }
    Path(args.run_info).write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
