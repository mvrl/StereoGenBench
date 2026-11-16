#!/usr/bin/env python3
"""Run isolated GenStereo native/common resolution sensitivity panels."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from g0_geometry import strict_genstereo_convert_left_to_right_torch
from resolution_seed import (
    BASE_SEEDS,
    EXPERIMENT_ID,
    SEED_DERIVATION,
    derive_sample_seed,
)
from run_genstereo_g0 import (
    file_sha256,
    load_prepared_sample,
    load_selected_samples,
    require_hash,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-genstereo-resolution-run-v1"
VARIANT_INFER_SIZES = {
    "official_native": 768,
    "common_input_512": 512,
}
DOCUMENTED_V21_SIZE = 768


def git_head(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def configure_genstereo_resolution(
    model: object,
    *,
    variant: str,
) -> dict[str, object]:
    """Verify the v2.1 default and apply only the isolated 512 override."""

    if variant not in VARIANT_INFER_SIZES:
        raise ValueError(f"Unsupported GenStereo resolution variant: {variant}")
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        raise ValueError("GenStereo model has no cfg")
    before_height = getattr(cfg, "height", None)
    before_width = getattr(cfg, "width", None)
    if type(before_height) is not int or type(before_width) is not int:
        raise ValueError("GenStereo model cfg dimensions are not integers")
    if (before_height, before_width) != (
        DOCUMENTED_V21_SIZE,
        DOCUMENTED_V21_SIZE,
    ):
        raise ValueError(
            "GenStereo v2.1 default resolution mismatch: "
            f"{before_width}x{before_height}"
        )
    target = VARIANT_INFER_SIZES[variant]
    if variant == "common_input_512":
        cfg.height = target
        cfg.width = target
    after_height = getattr(cfg, "height", None)
    after_width = getattr(cfg, "width", None)
    if (after_height, after_width) != (target, target):
        raise ValueError("GenStereo model cfg resolution override failed")
    return {
        "checkpoint_documented_default_shape_hw": [
            before_height,
            before_width,
        ],
        "effective_model_cfg_shape_hw": [after_height, after_width],
        "explicit_model_cfg_override": variant == "common_input_512",
        "non_official_resolution_sensitivity": variant == "common_input_512",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--provenance-root", type=Path, required=True)
    parser.add_argument("--status-json", type=Path, required=True)
    parser.add_argument("--geometry-contract", type=Path, required=True)
    parser.add_argument("--expected-geometry-contract-sha256", required=True)
    parser.add_argument("--genstereo-root", type=Path, required=True)
    parser.add_argument("--expected-genstereo-commit", required=True)
    parser.add_argument("--expected-wrapper-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-name",
        choices=["genstereo-v2.1"],
        default="genstereo-v2.1",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANT_INFER_SIZES),
        required=True,
    )
    parser.add_argument(
        "--experiment-id",
        choices=[EXPERIMENT_ID],
        default=EXPERIMENT_ID,
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        choices=list(BASE_SEEDS),
        required=True,
    )
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--selection-file", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    runner_path = Path(__file__).resolve()
    runner_hash = require_hash(runner_path, args.expected_runner_sha256)
    infer_size = VARIANT_INFER_SIZES[args.variant]
    geometry_hash = require_hash(
        args.geometry_contract, args.expected_geometry_contract_sha256
    )
    geometry = json.loads(args.geometry_contract.read_text(encoding="utf-8"))
    if geometry.get("status") != "PASS":
        raise ValueError("Geometry contract is not PASS")
    if args.status_json.exists():
        raise FileExistsError(f"Refusing to overwrite {args.status_json}")

    selected = load_selected_samples(
        args.prepared_root, args.sample_id, args.selection_file
    )
    if not selected:
        raise ValueError("No samples selected")
    args.prediction_root.mkdir(parents=True, exist_ok=True)
    args.provenance_root.mkdir(parents=True, exist_ok=True)

    actual_commit = git_head(args.genstereo_root)
    if actual_commit != args.expected_genstereo_commit:
        raise ValueError(
            f"GenStereo commit mismatch: {actual_commit} "
            f"!= {args.expected_genstereo_commit}"
        )
    wrapper_path = args.genstereo_root / "video_to_right_genstereo.py"
    wrapper_hash = require_hash(wrapper_path, args.expected_wrapper_sha256)
    if not args.checkpoint_dir.is_dir():
        raise FileNotFoundError(args.checkpoint_dir)

    sys.path.insert(0, str(args.genstereo_root))
    genstereo_module = importlib.import_module("genstereo.GenStereo")
    genstereo_module.convert_left_to_right_torch = (
        strict_genstereo_convert_left_to_right_torch
    )
    wrapper = importlib.import_module("video_to_right_genstereo")
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("GenStereo resolution run requires a CUDA GPU")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    model_started = time.perf_counter()
    model, fusion = wrapper.load_genstereo(
        device,
        checkpoint_dir=str(args.checkpoint_dir),
        ckpt_name=args.checkpoint_name,
    )
    model_resolution = configure_genstereo_resolution(
        model,
        variant=args.variant,
    )
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - model_started

    results: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    run_started = datetime.now(timezone.utc)
    for sample_index, sample_id in enumerate(selected):
        output_path = args.prediction_root / f"{sample_id}.png"
        provenance_path = args.provenance_root / f"{sample_id}.json"
        if output_path.exists() or provenance_path.exists():
            raise FileExistsError(f"Refusing to overwrite output for {sample_id}")
        try:
            image, disparity, valid, prepared_provenance = load_prepared_sample(
                args.prepared_root, sample_id, geometry_hash
            )
            source_height, source_width = disparity.shape
            resized_disparity = wrapper.resize_disparity_frames(
                disparity[None], infer_size
            )[0]
            resized_valid = cv2.resize(
                valid.astype(np.uint8),
                (infer_size, infer_size),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            resized_disparity[~resized_valid] = 0.0
            if np.any(resized_disparity[resized_valid] <= 0):
                raise ValueError("Resized valid disparity is not positive")

            sample_seed = derive_sample_seed(
                args.experiment_id,
                args.base_seed,
                sample_id,
            )
            random.seed(sample_seed)
            np.random.seed(sample_seed)
            torch.manual_seed(sample_seed)
            torch.cuda.manual_seed_all(sample_seed)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            disparity_tensor = (
                torch.from_numpy(resized_disparity)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(dtype=torch.float32)
            )
            torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = wrapper.generate_right_frame(
                image,
                None,
                model,
                fusion,
                scale_factor=0.0,
                device=device,
                infer_size=infer_size,
                disp_override=disparity_tensor,
            )
            torch.cuda.synchronize()
            wall_seconds = time.perf_counter() - started
            if prediction.mode != "RGB":
                prediction = prediction.convert("RGB")
            if prediction.size != (infer_size, infer_size):
                raise ValueError(
                    f"Unexpected GenStereo output shape: {prediction.size}"
                )
            temporary_output = output_path.with_suffix(".png.tmp")
            prediction.save(temporary_output, format="PNG")
            os.replace(temporary_output, output_path)

            result = {
                "schema_version": SCHEMA_VERSION,
                "experiment_id": args.experiment_id,
                "method": "GenStereo",
                "variant": args.variant,
                "base_seed": args.base_seed,
                "sample_seed": sample_seed,
                "seed_derivation": SEED_DERIVATION,
                "sample_id": sample_id,
                "sample_index": sample_index,
                "status": "success",
                "geometry_contract_sha256": geometry_hash,
                "source_preparation_provenance_sha256": file_sha256(
                    args.prepared_root
                    / "samples"
                    / sample_id
                    / "provenance.json"
                ),
                "resolution_runner": {
                    "path": str(runner_path),
                    "sha256": runner_hash,
                },
                "genstereo": {
                    "repo": str(args.genstereo_root.resolve()),
                    "commit": actual_commit,
                    "third_party_wrapper": {
                        "path": str(wrapper_path.resolve()),
                        "sha256": wrapper_hash,
                    },
                    "checkpoint_dir": str(args.checkpoint_dir.resolve()),
                    "checkpoint_name": args.checkpoint_name,
                },
                "preprocessing": {
                    "source_shape_hw": [source_height, source_width],
                    "output_shape_hw": [infer_size, infer_size],
                    "rgb_resize": "PIL LANCZOS direct resize to square",
                    "disparity_resize": "OpenCV INTER_NEAREST",
                    "disparity_horizontal_scale": (
                        infer_size / float(source_width)
                    ),
                    "invalid_policy": (
                        "zero remains zero; in-memory strict warp treats zero "
                        "as invalid/inpaint rather than identity"
                    ),
                    **model_resolution,
                },
                "wall_seconds": wall_seconds,
                "peak_cuda_allocated_bytes": int(
                    torch.cuda.max_memory_allocated(device)
                ),
                "peak_cuda_reserved_bytes": int(
                    torch.cuda.max_memory_reserved(device)
                ),
                "prediction": {
                    "path": str(output_path.resolve()),
                    "sha256": file_sha256(output_path),
                    "bytes": output_path.stat().st_size,
                    "mode": prediction.mode,
                    "size_wh": list(prediction.size),
                },
                "prepared_manifest_sha256": prepared_provenance["manifest"][
                    "sha256"
                ],
            }
            write_json_exclusive(provenance_path, result)
            results.append(result)
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            break

    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": args.experiment_id,
        "method": "GenStereo",
        "variant": args.variant,
        "base_seed": args.base_seed,
        "seed_derivation": SEED_DERIVATION,
        "runner_sha256": runner_hash,
        "status": "complete" if not failures else "failed",
        "started_at_utc": run_started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_load_seconds": model_load_seconds,
        "model_resolution": model_resolution,
        "selected_count": len(selected),
        "success_count": len(results),
        "failure_count": len(failures),
        "results": results,
        "failures": failures,
    }
    write_json_exclusive(args.status_json, payload)
    if failures:
        raise RuntimeError(
            f"GenStereo failed after {len(results)} success(es): {failures[0]}"
        )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
