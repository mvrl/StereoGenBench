#!/usr/bin/env python3
"""Run the isolated ZeroStereo common-resolution sensitivity path."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from run_genstereo_g0 import (
    file_sha256,
    load_prepared_sample,
    load_selected_samples,
    require_hash,
    write_json_exclusive,
)
from resolution_seed import (
    BASE_SEEDS,
    EXPERIMENT_ID,
    SEED_DERIVATION,
    derive_sample_seed,
)


SCHEMA_VERSION = "stereogenbench-zerostereo-resolution-run-v1"
SEED_MAP_SCHEMA_VERSION = "stereogenbench-resolution-sample-seed-map-v1"
VARIANT_INPUT_SIZES = {
    "official_native": None,
    "common_input_512": 512,
}


def copy_exclusive(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    temporary = destination.with_name(destination.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Refusing to overwrite {temporary}")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def stage_common_square_input(
    image: Image.Image,
    disparity: np.ndarray,
    valid: np.ndarray,
    *,
    input_size: int,
    image_destination: Path,
    disparity_destination: Path,
) -> dict[str, object]:
    """Write the frozen common-input transform used by Stage B.

    RGB matches the GenStereo v2.1 wrapper (Pillow LANCZOS to a square).
    Disparity matches its geometry transform (nearest-neighbour spatial
    resize followed by horizontal-scale multiplication).  Invalid pixels
    remain the exact zero sentinel.
    """

    if input_size < 64 or input_size % 8:
        raise ValueError("common input-size must be >=64 and divisible by 8")
    source_width, source_height = image.size
    if disparity.shape != (source_height, source_width):
        raise ValueError("disparity shape does not match source image")
    if valid.shape != disparity.shape or valid.dtype != np.bool_:
        raise ValueError("valid mask does not match source disparity")
    if np.any(disparity[~valid] != 0) or np.any(disparity[valid] <= 0):
        raise ValueError("source disparity violates the zero-invalid contract")

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    resized_image = image.resize((input_size, input_size), resampling)
    resized_disparity = cv2.resize(
        disparity,
        (input_size, input_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.float32, copy=False)
    resized_disparity *= input_size / float(source_width)
    resized_valid = cv2.resize(
        valid.astype(np.uint8),
        (input_size, input_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    resized_disparity[~resized_valid] = 0.0
    if not np.all(np.isfinite(resized_disparity)):
        raise ValueError("resized disparity contains nonfinite values")
    if np.any(resized_disparity[resized_valid] <= 0):
        raise ValueError("resized valid disparity is not positive")

    image_destination.parent.mkdir(parents=True, exist_ok=True)
    disparity_destination.parent.mkdir(parents=True, exist_ok=True)
    if image_destination.exists() or disparity_destination.exists():
        raise FileExistsError("Refusing to overwrite staged common input")
    image_temporary = image_destination.with_name(
        image_destination.name + ".tmp"
    )
    disparity_temporary = disparity_destination.with_name(
        disparity_destination.name + ".tmp"
    )
    if image_temporary.exists() or disparity_temporary.exists():
        raise FileExistsError("Refusing to overwrite staged common-input temp")
    resized_image.save(image_temporary, format="PNG")
    with disparity_temporary.open("xb") as stream:
        np.save(stream, resized_disparity, allow_pickle=False)
    os.replace(image_temporary, image_destination)
    os.replace(disparity_temporary, disparity_destination)
    return {
        "variant": f"common_input_{input_size}x{input_size}",
        "source_shape_hw": [source_height, source_width],
        "staged_shape_hw": [input_size, input_size],
        "rgb_resize": "Pillow LANCZOS to square",
        "disparity_resize": "OpenCV INTER_NEAREST",
        "disparity_horizontal_scale": input_size / float(source_width),
        "invalid_policy": "nearest valid mask; invalid disparity remains zero",
        "staged_source_png_sha256": file_sha256(image_destination),
        "staged_disparity_npy_sha256": file_sha256(disparity_destination),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--io-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--provenance-root", type=Path, required=True)
    parser.add_argument("--status-json", type=Path, required=True)
    parser.add_argument("--telemetry-json", type=Path, required=True)
    parser.add_argument("--geometry-contract", type=Path, required=True)
    parser.add_argument("--expected-geometry-contract-sha256", required=True)
    parser.add_argument("--zerostereo-repo", type=Path, required=True)
    parser.add_argument("--expected-zerostereo-commit", required=True)
    parser.add_argument("--expected-util-sha256", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--hydra-run-dir", type=Path, required=True)
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANT_INPUT_SIZES),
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
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--expected-launcher-sha256", required=True)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--selection-file", type=Path)
    return parser


def git_head(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main() -> int:
    args = build_parser().parse_args()
    runner_path = Path(__file__).resolve()
    runner_hash = require_hash(runner_path, args.expected_runner_sha256)
    launch_script = runner_path.with_name("launch_zerostereo_resolution_g0.py")
    launcher_hash = require_hash(
        launch_script, args.expected_launcher_sha256
    )
    input_size = VARIANT_INPUT_SIZES[args.variant]
    geometry_hash = require_hash(
        args.geometry_contract, args.expected_geometry_contract_sha256
    )
    geometry = json.loads(args.geometry_contract.read_text(encoding="utf-8"))
    if geometry.get("status") != "PASS":
        raise ValueError("Geometry contract is not PASS")
    if args.status_json.exists() or args.telemetry_json.exists():
        raise FileExistsError("Status or telemetry output already exists")
    if args.io_root.exists() and any(args.io_root.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty IO root: {args.io_root}")
    if not args.weights.is_dir():
        raise FileNotFoundError(args.weights)
    actual_commit = git_head(args.zerostereo_repo)
    if actual_commit != args.expected_zerostereo_commit:
        raise ValueError(
            f"ZeroStereo commit mismatch: {actual_commit} "
            f"!= {args.expected_zerostereo_commit}"
        )
    util_path = args.zerostereo_repo / "util" / "util.py"
    util_hash = require_hash(util_path, args.expected_util_sha256)

    selected = load_selected_samples(
        args.prepared_root, args.sample_id, args.selection_file
    )
    if not selected:
        raise ValueError("No samples selected")
    left_root = args.io_root / "left"
    disparity_root = args.io_root / "disp"
    ignored_root = args.io_root / "ignored"
    for path in (left_root, disparity_root, ignored_root):
        path.mkdir(parents=True, exist_ok=True)

    sample_seed_map_path = args.io_root / "sample_seeds.json"
    sample_seed_map = {
        "schema_version": SEED_MAP_SCHEMA_VERSION,
        "experiment_id": args.experiment_id,
        "base_seed": args.base_seed,
        "derivation": SEED_DERIVATION,
        "entries": [
            {
                "sample_id": sample_id,
                "seed": derive_sample_seed(
                    args.experiment_id,
                    args.base_seed,
                    sample_id,
                ),
            }
            for sample_id in selected
        ],
    }
    write_json_exclusive(sample_seed_map_path, sample_seed_map)
    sample_seed_map_hash = file_sha256(sample_seed_map_path)

    prepared_provenance: dict[str, dict[str, object]] = {}
    staged_preprocessing: dict[str, dict[str, object]] = {}
    filelist_rows: list[str] = []
    for sample_id in selected:
        image, disparity, valid, provenance = load_prepared_sample(
            args.prepared_root, sample_id, geometry_hash
        )
        prepared_provenance[sample_id] = provenance
        sample_root = args.prepared_root / "samples" / sample_id
        staged_source = left_root / f"{sample_id}.png"
        staged_disparity = disparity_root / f"{sample_id}.npy"
        if input_size is None:
            copy_exclusive(sample_root / "source.png", staged_source)
            copy_exclusive(
                sample_root / "disparity_px.npy",
                staged_disparity,
            )
            staged_preprocessing[sample_id] = {
                "variant": "official_native",
                "source_shape_hw": [disparity.shape[0], disparity.shape[1]],
                "staged_shape_hw": [disparity.shape[0], disparity.shape[1]],
                "rgb_resize": "none",
                "disparity_resize": "none",
                "disparity_horizontal_scale": 1.0,
                "invalid_policy": "prepared zero-invalid disparity copied bytewise",
                "staged_source_png_sha256": file_sha256(staged_source),
                "staged_disparity_npy_sha256": file_sha256(staged_disparity),
            }
        else:
            staged_preprocessing[sample_id] = stage_common_square_input(
                image,
                disparity,
                valid,
                input_size=input_size,
                image_destination=staged_source,
                disparity_destination=staged_disparity,
            )
        filelist_rows.append(
            f"left/{sample_id}.png ignored/{sample_id}.png "
            f"disp/{sample_id}.npy"
        )
    filelist_path = args.io_root / "filelist.txt"
    with filelist_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(filelist_rows) + "\n")

    args.hydra_run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(launch_script),
        "--zerostereo-repo",
        str(args.zerostereo_repo.resolve()),
        "--expected-util-sha256",
        util_hash,
        "--telemetry-json",
        str(args.telemetry_json.resolve()),
        "--sample-seed-map",
        str(sample_seed_map_path.resolve()),
        "--expected-sample-seed-map-sha256",
        sample_seed_map_hash,
        "--",
        (
            "model.instance.pretrained_model_name_or_path="
            f"{args.weights.resolve()}"
        ),
        f"dataset.MfS35K.instance.root={args.io_root.resolve()}",
        f"dataset.MfS35K.instance.filelist={filelist_path.resolve()}",
        f"seed={args.base_seed}",
        f"num_inference_step={args.num_inference_steps}",
        "dataloader.batch_size_per_gpu=1",
        "dataloader.param.num_workers=0",
        f"hydra.run.dir={args.hydra_run_dir.resolve()}",
        "hydra.job.chdir=false",
    ]
    run_started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    failures: list[dict[str, str]] = []
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        failures.append(
            {
                "error_type": type(exc).__name__,
                "error": f"ZeroStereo launcher exited with code {exc.returncode}",
            }
        )
    batch_wall_seconds = time.perf_counter() - started

    results: list[dict[str, object]] = []
    if not failures:
        args.prediction_root.mkdir(parents=True, exist_ok=True)
        args.provenance_root.mkdir(parents=True, exist_ok=True)
        telemetry = json.loads(args.telemetry_json.read_text(encoding="utf-8"))
        for sample_id in selected:
            generated = args.io_root / "right" / f"{sample_id}.png"
            if not generated.is_file():
                failures.append(
                    {
                        "error_type": "FileNotFoundError",
                        "error": f"Missing ZeroStereo output for {sample_id}",
                    }
                )
                break
            prediction = args.prediction_root / f"{sample_id}.png"
            provenance_path = args.provenance_root / f"{sample_id}.json"
            copy_exclusive(generated, prediction)
            with Image.open(prediction) as image:
                mode = image.mode
                size_wh = list(image.size)
            if mode != "RGB":
                failures.append(
                    {
                        "error_type": "ValueError",
                        "error": f"ZeroStereo output is not RGB for {sample_id}",
                    }
                )
                break
            expected_height, expected_width = staged_preprocessing[sample_id][
                "staged_shape_hw"
            ]
            if size_wh != [expected_width, expected_height]:
                failures.append(
                    {
                        "error_type": "ValueError",
                        "error": (
                            f"Unexpected ZeroStereo output size for {sample_id}: "
                            f"{size_wh}"
                        ),
                    }
                )
                break
            result = {
                "schema_version": SCHEMA_VERSION,
                "method": "ZeroStereo",
                "sample_id": sample_id,
                "status": "success",
                "experiment_id": args.experiment_id,
                "variant": args.variant,
                "base_seed": args.base_seed,
                "sample_seed": derive_sample_seed(
                    args.experiment_id,
                    args.base_seed,
                    sample_id,
                ),
                "seed_derivation": SEED_DERIVATION,
                "sample_seed_map_sha256": sample_seed_map_hash,
                "num_inference_steps": args.num_inference_steps,
                "geometry_contract_sha256": geometry_hash,
                "prepared_manifest_sha256": prepared_provenance[sample_id][
                    "manifest"
                ]["sha256"],
                "source_preparation_provenance_sha256": file_sha256(
                    args.prepared_root
                    / "samples"
                    / sample_id
                    / "provenance.json"
                ),
                "zerostereo": {
                    "repo": str(args.zerostereo_repo.resolve()),
                    "commit": actual_commit,
                    "util_sha256": util_hash,
                    "weights": str(args.weights.resolve()),
                },
                "resolution_runner": {
                    "path": str(runner_path),
                    "sha256": runner_hash,
                    "launcher_path": str(launch_script),
                    "launcher_sha256": launcher_hash,
                },
                "preprocessing": {
                    **staged_preprocessing[sample_id],
                    "native_input_and_disparity": input_size is None,
                    "non_default_common_input_sensitivity": input_size is not None,
                    "invalid_policy": (
                        "zero remains zero; in-memory strict warp excludes it "
                        "from splatting and leaves the target for inpainting"
                    ),
                    "official_oom_scale_policy": (
                        "scale starts at floor(min(H,W)/1000); smoke must "
                        "complete without the upstream ConcatDataset retry path"
                    ),
                },
                "batch_wall_seconds": batch_wall_seconds,
                "batch_peak_cuda_allocated_bytes": telemetry[
                    "peak_cuda_allocated_bytes"
                ],
                "batch_peak_cuda_reserved_bytes": telemetry[
                    "peak_cuda_reserved_bytes"
                ],
                "prediction": {
                    "path": str(prediction.resolve()),
                    "sha256": file_sha256(prediction),
                    "bytes": prediction.stat().st_size,
                    "mode": mode,
                    "size_wh": size_wh,
                },
            }
            write_json_exclusive(provenance_path, result)
            results.append(result)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "method": "ZeroStereo",
        "experiment_id": args.experiment_id,
        "variant": args.variant,
        "base_seed": args.base_seed,
        "seed_derivation": SEED_DERIVATION,
        "sample_seed_map_sha256": sample_seed_map_hash,
        "runner_sha256": runner_hash,
        "launcher_sha256": launcher_hash,
        "status": "complete" if not failures else "failed",
        "started_at_utc": run_started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_wall_seconds": batch_wall_seconds,
        "selected_count": len(selected),
        "success_count": len(results),
        "failure_count": len(failures),
        "command": command,
        "results": results,
        "failures": failures,
    }
    write_json_exclusive(args.status_json, payload)
    if failures:
        raise RuntimeError(f"ZeroStereo G0 failed: {failures[0]}")
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
