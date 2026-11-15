#!/usr/bin/env python3
"""Run GenStereo on hash-bound canonical G0 frame inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from g0_geometry import strict_genstereo_convert_left_to_right_torch


SCHEMA_VERSION = "stereogenbench-genstereo-g0-run-v1"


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


def load_selected_samples(
    prepared_root: Path,
    sample_ids: list[str],
    selection_file: Path | None,
) -> list[str]:
    index_path = prepared_root / "preparation_index.csv"
    with index_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ordered = [row["sample_id"].strip() for row in rows]
    if len(ordered) != len(set(ordered)):
        raise ValueError("Prepared index contains duplicate sample IDs")
    requested = list(sample_ids)
    if selection_file is not None:
        requested.extend(
            line.strip()
            for line in selection_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if not requested:
        return ordered
    if len(requested) != len(set(requested)):
        raise ValueError("Selection contains duplicate sample IDs")
    unknown = set(requested) - set(ordered)
    if unknown:
        raise ValueError(f"Unknown prepared sample IDs: {sorted(unknown)}")
    requested_set = set(requested)
    return [sample_id for sample_id in ordered if sample_id in requested_set]


def load_prepared_sample(
    prepared_root: Path,
    sample_id: str,
    expected_geometry_hash: str,
) -> tuple[Image.Image, np.ndarray, np.ndarray, dict[str, object]]:
    sample_root = prepared_root / "samples" / sample_id
    source_path = sample_root / "source.png"
    disparity_path = sample_root / "disparity_px.npy"
    valid_path = sample_root / "valid_mask.npy"
    provenance_path = sample_root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    recorded_geometry = provenance.get("geometry_contract")
    if not isinstance(recorded_geometry, dict):
        raise ValueError(f"Missing geometry provenance for {sample_id}")
    if recorded_geometry.get("sha256") != expected_geometry_hash:
        raise ValueError(f"Geometry hash mismatch in prepared sample {sample_id}")
    outputs = provenance.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError(f"Missing output hashes for {sample_id}")
    expected_hashes = {
        source_path: outputs.get("source_png_sha256"),
        disparity_path: outputs.get("disparity_npy_sha256"),
        valid_path: outputs.get("valid_mask_npy_sha256"),
    }
    for path, expected in expected_hashes.items():
        if not isinstance(expected, str):
            raise ValueError(f"Missing prepared hash for {path}")
        require_hash(path, expected)

    image = Image.open(source_path).convert("RGB")
    source = np.asarray(image)
    disparity = np.load(disparity_path, allow_pickle=False)
    valid = np.load(valid_path, allow_pickle=False)
    if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3:
        raise ValueError(f"Invalid source image for {sample_id}")
    if disparity.dtype != np.float32 or disparity.shape != source.shape[:2]:
        raise ValueError(f"Invalid disparity for {sample_id}")
    if valid.dtype != np.bool_ or valid.shape != source.shape[:2]:
        raise ValueError(f"Invalid valid mask for {sample_id}")
    if not np.all(np.isfinite(disparity)) or np.any(disparity < 0):
        raise ValueError(f"Nonfinite or negative disparity for {sample_id}")
    if np.any(disparity[~valid] != 0) or np.any(disparity[valid] <= 0):
        raise ValueError(f"Invalid sentinel contract failed for {sample_id}")
    return image, disparity, valid, provenance


def write_json_exclusive(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--provenance-root", type=Path, required=True)
    parser.add_argument("--status-json", type=Path, required=True)
    parser.add_argument("--geometry-contract", type=Path, required=True)
    parser.add_argument("--expected-geometry-contract-sha256", required=True)
    parser.add_argument("--genstereo-root", type=Path, required=True)
    parser.add_argument("--expected-wrapper-sha256", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-name", default="genstereo-v2.1")
    parser.add_argument("--infer-size", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--selection-file", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    geometry_hash = require_hash(
        args.geometry_contract, args.expected_geometry_contract_sha256
    )
    geometry = json.loads(args.geometry_contract.read_text(encoding="utf-8"))
    if geometry.get("status") != "PASS":
        raise ValueError("Geometry contract is not PASS")
    if args.infer_size <= 0:
        raise ValueError("infer-size must be positive")
    if args.status_json.exists():
        raise FileExistsError(f"Refusing to overwrite {args.status_json}")

    selected = load_selected_samples(
        args.prepared_root, args.sample_id, args.selection_file
    )
    if not selected:
        raise ValueError("No samples selected")
    args.prediction_root.mkdir(parents=True, exist_ok=True)
    args.provenance_root.mkdir(parents=True, exist_ok=True)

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
        raise RuntimeError("GenStereo G0 requires a Slurm-assigned CUDA GPU")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    model_started = time.perf_counter()
    model, fusion = wrapper.load_genstereo(
        device,
        checkpoint_dir=str(args.checkpoint_dir),
        ckpt_name=args.checkpoint_name,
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
                disparity[None], args.infer_size
            )[0]
            resized_valid = cv2.resize(
                valid.astype(np.uint8),
                (args.infer_size, args.infer_size),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            resized_disparity[~resized_valid] = 0.0
            if np.any(resized_disparity[resized_valid] <= 0):
                raise ValueError("Resized valid disparity is not positive")

            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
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
                infer_size=args.infer_size,
                disp_override=disparity_tensor,
            )
            torch.cuda.synchronize()
            wall_seconds = time.perf_counter() - started
            if prediction.mode != "RGB":
                prediction = prediction.convert("RGB")
            if prediction.size != (args.infer_size, args.infer_size):
                raise ValueError(
                    f"Unexpected GenStereo output shape: {prediction.size}"
                )
            temporary_output = output_path.with_suffix(".png.tmp")
            prediction.save(temporary_output, format="PNG")
            os.replace(temporary_output, output_path)

            result = {
                "schema_version": SCHEMA_VERSION,
                "method": "GenStereo",
                "sample_id": sample_id,
                "sample_index": sample_index,
                "status": "success",
                "seed": args.seed,
                "geometry_contract_sha256": geometry_hash,
                "source_preparation_provenance_sha256": file_sha256(
                    args.prepared_root
                    / "samples"
                    / sample_id
                    / "provenance.json"
                ),
                "third_party_wrapper": {
                    "path": str(wrapper_path.resolve()),
                    "sha256": wrapper_hash,
                },
                "checkpoint_dir": str(args.checkpoint_dir.resolve()),
                "checkpoint_name": args.checkpoint_name,
                "preprocessing": {
                    "source_shape_hw": [source_height, source_width],
                    "output_shape_hw": [args.infer_size, args.infer_size],
                    "rgb_resize": "PIL LANCZOS to square",
                    "disparity_resize": "nearest",
                    "disparity_horizontal_scale": (
                        args.infer_size / float(source_width)
                    ),
                    "invalid_policy": (
                        "zero remains zero; in-memory strict warp treats zero "
                        "as invalid/inpaint rather than identity"
                    ),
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
        "method": "GenStereo",
        "status": "complete" if not failures else "failed",
        "started_at_utc": run_started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_load_seconds": model_load_seconds,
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
