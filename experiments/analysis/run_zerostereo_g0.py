#!/usr/bin/env python3
"""Stage, run, and collect ZeroStereo G0 frame predictions."""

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

from run_genstereo_g0 import (
    file_sha256,
    load_prepared_sample,
    load_selected_samples,
    require_hash,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-zerostereo-g0-run-v1"


def copy_exclusive(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    temporary = destination.with_name(destination.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Refusing to overwrite {temporary}")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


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
    parser.add_argument("--seed", type=int, default=42)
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

    prepared_provenance: dict[str, dict[str, object]] = {}
    filelist_rows: list[str] = []
    for sample_id in selected:
        _, _, _, provenance = load_prepared_sample(
            args.prepared_root, sample_id, geometry_hash
        )
        prepared_provenance[sample_id] = provenance
        sample_root = args.prepared_root / "samples" / sample_id
        copy_exclusive(sample_root / "source.png", left_root / f"{sample_id}.png")
        copy_exclusive(
            sample_root / "disparity_px.npy",
            disparity_root / f"{sample_id}.npy",
        )
        filelist_rows.append(
            f"left/{sample_id}.png ignored/{sample_id}.png "
            f"disp/{sample_id}.npy"
        )
    filelist_path = args.io_root / "filelist.txt"
    with filelist_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(filelist_rows) + "\n")

    launch_script = Path(__file__).resolve().with_name("launch_zerostereo_g0.py")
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
        "--",
        (
            "model.instance.pretrained_model_name_or_path="
            f"{args.weights.resolve()}"
        ),
        f"dataset.MfS35K.instance.root={args.io_root.resolve()}",
        f"dataset.MfS35K.instance.filelist={filelist_path.resolve()}",
        f"seed={args.seed}",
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
            from PIL import Image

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
            result = {
                "schema_version": SCHEMA_VERSION,
                "method": "ZeroStereo",
                "sample_id": sample_id,
                "status": "success",
                "seed": args.seed,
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
                "preprocessing": {
                    "native_input_and_disparity": True,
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
