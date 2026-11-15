#!/usr/bin/env python3
"""Validate and freeze the G0 left-to-right geometry contract."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from g0_geometry import (
    GEOMETRY_SCHEMA_VERSION,
    LEFT_TO_RIGHT_EQUATION,
    strict_genstereo_convert_left_to_right_torch,
    strict_zerostereo_warp_image,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def _load_genstereo_ops(path: Path):
    spec = importlib.util.spec_from_file_location("_frozen_genstereo_ops", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load GenStereo ops from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_fixtures(genstereo_ops_path: Path) -> list[dict[str, object]]:
    import torch

    marker = np.array([17.0, 31.0, 47.0], dtype=np.float32)
    invalid_marker = np.array([251.0, 3.0, 199.0], dtype=np.float32)
    image = np.zeros((1, 8, 3), dtype=np.float32)
    disparity = np.zeros((1, 8), dtype=np.float32)
    image[0, 5] = marker
    disparity[0, 5] = 2.0
    image[0, 2] = invalid_marker

    warped, mask_nocc, mask_inpaint = strict_zerostereo_warp_image(
        image, disparity
    )
    if not np.allclose(warped[0, 3], marker, rtol=1e-6, atol=1e-6):
        raise AssertionError("strict ZeroStereo fixture did not move x=5 to x=3")
    if np.any(np.all(warped == invalid_marker, axis=-1)):
        raise AssertionError("invalid disparity leaked an identity correspondence")
    if not bool(mask_nocc[0, 5]):
        raise AssertionError("valid source marker was excluded")
    if not bool(mask_inpaint[0, 2]):
        raise AssertionError("invalid source location was not left for inpainting")

    embed = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
    left = torch.zeros((3, 1, 8), dtype=torch.float32)
    left[:, 0, 5] = torch.tensor(marker)
    torch_disparity = torch.zeros((1, 1, 8), dtype=torch.float32)
    torch_disparity[:, 0, 5] = 2.0
    _, invalid_target, strict_right, _ = (
        strict_genstereo_convert_left_to_right_torch(
            embed, torch_disparity, left
        )
    )
    if not torch.equal(strict_right[:, 0, 3], torch.tensor(marker)):
        raise AssertionError("strict GenStereo fixture did not move x=5 to x=3")
    if int(invalid_target[0, 3]) != 0:
        raise AssertionError("strict GenStereo target mask rejected valid marker")

    original_ops = _load_genstereo_ops(genstereo_ops_path)
    original_disparity = torch.full((1, 1, 8), 2.0, dtype=torch.float32)
    _, _, original_right, _ = original_ops.convert_left_to_right_torch(
        embed, original_disparity, left
    )
    if not torch.equal(original_right[:, 0, 3], torch.tensor(marker)):
        raise AssertionError("GenStereo source fixture did not move x=5 to x=3")

    return [
        {
            "fixture": "strict_zerostereo_positive_shift",
            "source_x": 5,
            "disparity_px": 2,
            "target_x": 3,
            "status": "PASS",
        },
        {
            "fixture": "strict_invalid_zero_is_not_identity",
            "invalid_disparity_px": 0,
            "status": "PASS",
        },
        {
            "fixture": "genstereo_source_positive_shift",
            "source_x": 5,
            "disparity_px": 2,
            "target_x": 3,
            "status": "PASS",
        },
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zerostereo-util", type=Path, required=True)
    parser.add_argument("--expected-zerostereo-util-sha256", required=True)
    parser.add_argument("--genstereo-ops", type=Path, required=True)
    parser.add_argument("--expected-genstereo-ops-sha256", required=True)
    parser.add_argument("--genstereo-wrapper", type=Path, required=True)
    parser.add_argument("--expected-genstereo-wrapper-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite geometry contract: {args.output}")

    zero_hash = require_hash(
        args.zerostereo_util, args.expected_zerostereo_util_sha256
    )
    gen_ops_hash = require_hash(
        args.genstereo_ops, args.expected_genstereo_ops_sha256
    )
    gen_wrapper_hash = require_hash(
        args.genstereo_wrapper, args.expected_genstereo_wrapper_sha256
    )
    zero_source = args.zerostereo_util.read_text(encoding="utf-8")
    gen_source = args.genstereo_ops.read_text(encoding="utf-8")
    if "pix_locations = xs - disp" not in zero_source:
        raise AssertionError("ZeroStereo source no longer states x_target=x_source-d")
    if "new_x = x - disparity_rounded" not in gen_source:
        raise AssertionError("GenStereo source no longer states x_target=x_source-d")

    fixtures = validate_fixtures(args.genstereo_ops)
    payload = {
        "schema_version": GEOMETRY_SCHEMA_VERSION,
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_contract": {
            "source_view": "left",
            "target_view": "right",
            "rectification": "horizontal",
            "left_to_right_equation": LEFT_TO_RIGHT_EQUATION,
            "disparity_sign": "positive",
            "canonical_unit": "source_pixels",
            "invalid_disparity_sentinel": 0.0,
            "invalid_policy": "depth code q=0 only; never an identity match",
            "occlusion_policy": (
                "source-depth invalidity is distinct from target disocclusion; "
                "the method wrapper derives its inpaint mask during forward warp"
            ),
            "resize_policy": (
                "canonical disparity remains native; a method wrapper scales "
                "values only by its horizontal resize ratio"
            ),
        },
        "source_evidence": {
            "zerostereo_util": {
                "path": str(args.zerostereo_util.resolve()),
                "sha256": zero_hash,
                "equation_evidence": "pix_locations = xs - disp",
                "known_issue": (
                    "upstream invalid coordinates are clipped before the write "
                    "guard; benchmark wrapper replaces warp_image in memory"
                ),
            },
            "genstereo_ops": {
                "path": str(args.genstereo_ops.resolve()),
                "sha256": gen_ops_hash,
                "equation_evidence": "new_x = x - disparity_rounded",
                "known_issue": (
                    "upstream accepts zero disparity as identity; benchmark "
                    "wrapper replaces convert_left_to_right_torch in memory"
                ),
            },
            "genstereo_wrapper": {
                "path": str(args.genstereo_wrapper.resolve()),
                "sha256": gen_wrapper_hash,
            },
        },
        "fixtures": fixtures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(file_sha256(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
