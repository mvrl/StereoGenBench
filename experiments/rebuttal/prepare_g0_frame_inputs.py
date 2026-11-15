#!/usr/bin/env python3
"""Prepare canonical frame-40 RGB/disparity inputs for G0 methods."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import av
import numpy as np
from PIL import Image

from dataset_path_map import load_path_map, resolve_mapped_path


REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_CANDIDATE = REPO_ROOT / "release_candidate"
if str(RELEASE_CANDIDATE) not in sys.path:
    sys.path.insert(0, str(RELEASE_CANDIDATE))

from stereogenbench_io.depth import read_depth_frame  # noqa: E402


SCHEMA_VERSION = "stereogenbench-g0-frame-inputs-v1"
GEOMETRY_SCHEMA_VERSION = "stereogenbench-g0-geometry-v1"
REQUIRED_COLUMNS = {
    "manifest_version",
    "sample_id",
    "pair_id",
    "frame_index",
    "baseline_cm",
    "baseline_m",
    "fx_px",
    "source_rgb_relpath",
    "target_rgb_relpath",
    "source_depth_relpath",
    "source_camera_index",
    "target_camera_index",
    "source_view",
    "target_view",
    "width",
    "height",
}
SAMPLE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def load_geometry_contract(
    path: Path, expected_sha256: str
) -> tuple[dict[str, object], str]:
    actual_hash = _require_sha256(path, expected_sha256)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != GEOMETRY_SCHEMA_VERSION:
        raise ValueError("Unexpected geometry contract schema")
    if payload.get("status") != "PASS":
        raise ValueError("Geometry contract is not PASS")
    coordinate = payload.get("coordinate_contract")
    if not isinstance(coordinate, dict):
        raise ValueError("Missing coordinate_contract")
    expected_fields = {
        "source_view": "left",
        "target_view": "right",
        "rectification": "horizontal",
        "left_to_right_equation": "x_target = x_source - disparity_px",
        "disparity_sign": "positive",
        "canonical_unit": "source_pixels",
        "invalid_disparity_sentinel": 0.0,
    }
    for key, expected in expected_fields.items():
        if coordinate.get(key) != expected:
            raise ValueError(
                f"Geometry contract mismatch for {key}: "
                f"{coordinate.get(key)!r} != {expected!r}"
            )
    return payload, actual_hash


def load_manifest(path: Path, expected_sha256: str) -> tuple[list[dict[str, str]], str]:
    actual_hash = _require_sha256(path, expected_sha256)
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fields
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        sample_id = row["sample_id"].strip()
        if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
            raise ValueError(f"Unsafe sample_id at row {row_number}: {sample_id!r}")
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        frame_index = int(row["frame_index"])
        baseline_m = float(row["baseline_m"])
        baseline_cm = float(row["baseline_cm"])
        fx_px = float(row["fx_px"])
        width = int(row["width"])
        height = int(row["height"])
        if frame_index < 0:
            raise ValueError(f"Negative frame index for {sample_id}")
        if not math.isfinite(baseline_m) or baseline_m <= 0:
            raise ValueError(f"Invalid baseline_m for {sample_id}")
        if not math.isfinite(baseline_cm) or not math.isclose(
            baseline_cm, 100.0 * baseline_m, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(f"baseline_cm disagrees with baseline_m for {sample_id}")
        if not math.isfinite(fx_px) or fx_px <= 0:
            raise ValueError(f"Invalid fx_px for {sample_id}")
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image shape for {sample_id}")
        if int(row["source_camera_index"]) != 0:
            raise ValueError(f"G0 source camera must be 0 for {sample_id}")
        if int(row["target_camera_index"]) <= 0:
            raise ValueError(f"G0 target camera must be positive for {sample_id}")
        if row["source_view"].strip() != "left":
            raise ValueError(f"G0 source view must be left for {sample_id}")
        if row["target_view"].strip() != "right":
            raise ValueError(f"G0 target view must be right for {sample_id}")
    return rows, actual_hash


def select_rows(
    rows: list[dict[str, str]],
    sample_ids: list[str],
    selection_file: Path | None,
) -> list[tuple[int, dict[str, str]]]:
    requested = list(sample_ids)
    if selection_file is not None:
        requested.extend(
            line.strip()
            for line in selection_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if not requested:
        return list(enumerate(rows, start=2))
    if len(requested) != len(set(requested)):
        raise ValueError("Selection contains duplicate sample IDs")
    requested_set = set(requested)
    known = {row["sample_id"].strip() for row in rows}
    unknown = requested_set - known
    if unknown:
        raise ValueError(f"Unknown sample IDs: {sorted(unknown)}")
    return [
        (row_number, row)
        for row_number, row in enumerate(rows, start=2)
        if row["sample_id"].strip() in requested_set
    ]


def decode_rgb_frame(path: Path, frame_index: int) -> tuple[np.ndarray, str]:
    with av.open(str(path), mode="r") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        codec = str(stream.codec_context.name or "")
        for decoded_index, frame in enumerate(container.decode(stream)):
            if decoded_index == frame_index:
                array = frame.to_ndarray(format="rgb24")
                if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
                    raise ValueError(
                        f"Unexpected RGB decode for {path}: {array.shape} {array.dtype}"
                    )
                return array, codec
    raise IndexError(f"Frame {frame_index} unavailable in {path}")


def disparity_from_depth(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    baseline_m: float,
    fx_px: float,
) -> np.ndarray:
    depth = np.asarray(depth_m)
    valid = np.asarray(valid_mask, dtype=bool)
    if depth.shape != valid.shape:
        raise ValueError("Depth and valid mask shapes differ")
    if not math.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("baseline_m must be finite and positive")
    if not math.isfinite(fx_px) or fx_px <= 0:
        raise ValueError("fx_px must be finite and positive")
    if np.any(valid & (~np.isfinite(depth) | (depth <= 0))):
        raise ValueError("Valid depth pixels must be finite and positive")
    disparity = np.zeros(depth.shape, dtype=np.float32)
    if np.any(valid):
        values = baseline_m * fx_px / depth[valid].astype(np.float64)
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("Canonical disparity is nonfinite or non-positive")
        disparity[valid] = values.astype(np.float32)
    return disparity


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def prepare_one(
    *,
    row_number: int,
    row: dict[str, str],
    dataset_root: Path,
    samples_root: Path,
    manifest_path: Path,
    manifest_hash: str,
    geometry_path: Path,
    geometry_hash: str,
    dataset_path_map: dict[str, object],
    dataset_path_map_path: Path,
    dataset_path_map_hash: str,
    file_hash_cache: dict[Path, str],
) -> dict[str, object]:
    sample_id = row["sample_id"].strip()
    final_dir = samples_root / sample_id
    if final_dir.exists():
        raise FileExistsError(f"Refusing to overwrite sample output: {final_dir}")

    source_path = resolve_mapped_path(
        dataset_root, dataset_path_map, row["source_rgb_relpath"]
    )
    target_path = resolve_mapped_path(
        dataset_root, dataset_path_map, row["target_rgb_relpath"]
    )
    depth_path = resolve_mapped_path(
        dataset_root, dataset_path_map, row["source_depth_relpath"]
    )
    frame_index = int(row["frame_index"])
    expected_shape = (int(row["height"]), int(row["width"]))

    rgb, rgb_codec = decode_rgb_frame(source_path, frame_index)
    depth_frame = read_depth_frame(depth_path, frame_index)
    if rgb.shape[:2] != expected_shape:
        raise ValueError(
            f"RGB shape mismatch for {sample_id}: {rgb.shape[:2]} != {expected_shape}"
        )
    if depth_frame.meters.shape != expected_shape:
        raise ValueError(
            f"Depth shape mismatch for {sample_id}: "
            f"{depth_frame.meters.shape} != {expected_shape}"
        )
    disparity = disparity_from_depth(
        depth_frame.meters,
        depth_frame.valid_mask,
        float(row["baseline_m"]),
        float(row["fx_px"]),
    )
    valid = np.asarray(depth_frame.valid_mask, dtype=bool)
    if disparity.shape != expected_shape or valid.shape != expected_shape:
        raise AssertionError("Prepared tensor shape mismatch")
    if np.any(disparity[~valid] != 0) or np.any(disparity[valid] <= 0):
        raise AssertionError("Canonical invalid/positive disparity contract failed")

    samples_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{sample_id}.", dir=str(samples_root))
    )
    try:
        source_output = temporary / "source.png"
        disparity_output = temporary / "disparity_px.npy"
        valid_output = temporary / "valid_mask.npy"
        Image.fromarray(rgb, mode="RGB").save(source_output, format="PNG")
        np.save(disparity_output, disparity, allow_pickle=False)
        np.save(valid_output, valid, allow_pickle=False)

        for asset in (source_path, depth_path):
            file_hash_cache.setdefault(asset, file_sha256(asset))
        valid_depth = depth_frame.meters[valid]
        valid_disparity = disparity[valid]
        provenance = {
            "schema_version": SCHEMA_VERSION,
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
            "sample_id": sample_id,
            "manifest": {
                "path": str(manifest_path.resolve()),
                "sha256": manifest_hash,
                "row_number": row_number,
                "row": {key: row[key] for key in sorted(REQUIRED_COLUMNS)},
            },
            "geometry_contract": {
                "path": str(geometry_path.resolve()),
                "sha256": geometry_hash,
                "status": "PASS",
            },
            "dataset_path_map": {
                "path": str(dataset_path_map_path.resolve()),
                "sha256": dataset_path_map_hash,
                "manifest_relpaths": {
                    "source_rgb": row["source_rgb_relpath"].strip(),
                    "target_rgb": row["target_rgb_relpath"].strip(),
                    "source_depth": row["source_depth_relpath"].strip(),
                },
            },
            "dataset_root": str(dataset_root.resolve()),
            "inputs": {
                "source_rgb": {
                    "path": str(source_path),
                    "sha256": file_hash_cache[source_path],
                    "codec": rgb_codec,
                },
                "source_depth": {
                    "path": str(depth_path),
                    "sha256": file_hash_cache[depth_path],
                    "codec": "ffv1/gray16le",
                },
                "target_rgb": {
                    "path": str(target_path),
                    "use": "existence-only; never decoded by preparation",
                },
                "decoded_frame_ordinal_zero_based": frame_index,
            },
            "rgb": {
                "shape_hwc": list(rgb.shape),
                "dtype": str(rgb.dtype),
                "color_order": "RGB",
                "preprocessing": "none",
            },
            "depth": {
                "shape_hw": list(depth_frame.meters.shape),
                "dtype": str(depth_frame.meters.dtype),
                "invalid_q0_count": int((depth_frame.codes == 0).sum()),
                "q1_boundary_count": int(
                    depth_frame.floor_or_lower_clipped_mask.sum()
                ),
                "q65535_boundary_count": int(
                    depth_frame.ceiling_or_upper_clipped_mask.sum()
                ),
                "valid_count": int(valid.sum()),
                "valid_min_m": float(valid_depth.min()) if valid_depth.size else None,
                "valid_max_m": float(valid_depth.max()) if valid_depth.size else None,
                "q65535_policy": (
                    "valid 5000m boundary code; not automatic proof of clipping"
                ),
            },
            "disparity": {
                "formula": "baseline_m * fx_px / depth_m",
                "coordinate": "x_target = x_source - disparity_px",
                "unit": "native source pixels",
                "baseline_m": float(row["baseline_m"]),
                "fx_px": float(row["fx_px"]),
                "shape_hw": list(disparity.shape),
                "dtype": str(disparity.dtype),
                "invalid_sentinel": 0.0,
                "invalid_policy": "q=0 only; valid_mask is authoritative",
                "occlusion_policy": (
                    "not inferred here; source invalidity is not target disocclusion"
                ),
                "valid_min_px": (
                    float(valid_disparity.min()) if valid_disparity.size else None
                ),
                "valid_max_px": (
                    float(valid_disparity.max()) if valid_disparity.size else None
                ),
            },
            "outputs": {
                "source_png_sha256": file_sha256(source_output),
                "disparity_npy_sha256": file_sha256(disparity_output),
                "valid_mask_npy_sha256": file_sha256(valid_output),
            },
        }
        _write_json(temporary / "provenance.json", provenance)
        os.replace(temporary, final_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return {
        "sample_id": sample_id,
        "manifest_row_number": row_number,
        "frame_index": frame_index,
        "source_width": expected_shape[1],
        "source_height": expected_shape[0],
        "valid_depth_pixels": int(valid.sum()),
        "invalid_depth_pixels": int((~valid).sum()),
        "disparity_min_px": (
            float(disparity[valid].min()) if np.any(valid) else ""
        ),
        "disparity_max_px": (
            float(disparity[valid].max()) if np.any(valid) else ""
        ),
        "sample_relpath": f"samples/{sample_id}",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-path-map", type=Path, required=True)
    parser.add_argument("--expected-dataset-path-map-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--geometry-contract", type=Path, required=True)
    parser.add_argument("--expected-geometry-contract-sha256", required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--selection-file", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    geometry, geometry_hash = load_geometry_contract(
        args.geometry_contract, args.expected_geometry_contract_sha256
    )
    del geometry
    rows, manifest_hash = load_manifest(
        args.manifest, args.expected_manifest_sha256
    )
    dataset_path_map, dataset_path_map_hash = load_path_map(
        args.dataset_path_map,
        expected_sha256=args.expected_dataset_path_map_sha256,
        expected_manifest_sha256=manifest_hash,
        raw_dataset_root=args.dataset_root,
    )
    selected = select_rows(rows, args.sample_id, args.selection_file)
    if args.output_root.exists():
        existing = list(args.output_root.iterdir())
        if existing:
            raise FileExistsError(
                f"Refusing to use non-empty output root: {args.output_root}"
            )
    args.output_root.mkdir(parents=True, exist_ok=True)
    samples_root = args.output_root / "samples"
    index_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    file_hash_cache: dict[Path, str] = {}

    for row_number, row in selected:
        try:
            index_rows.append(
                prepare_one(
                    row_number=row_number,
                    row=row,
                    dataset_root=args.dataset_root,
                    samples_root=samples_root,
                    manifest_path=args.manifest,
                    manifest_hash=manifest_hash,
                    geometry_path=args.geometry_contract,
                    geometry_hash=geometry_hash,
                    dataset_path_map=dataset_path_map,
                    dataset_path_map_path=args.dataset_path_map,
                    dataset_path_map_hash=dataset_path_map_hash,
                    file_hash_cache=file_hash_cache,
                )
            )
        except Exception as exc:
            failures.append(
                {
                    "sample_id": row["sample_id"].strip(),
                    "manifest_row_number": row_number,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    index_path = args.output_root / "preparation_index.csv"
    fieldnames = [
        "sample_id",
        "manifest_row_number",
        "frame_index",
        "source_width",
        "source_height",
        "valid_depth_pixels",
        "invalid_depth_pixels",
        "disparity_min_px",
        "disparity_max_px",
        "sample_relpath",
    ]
    with index_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(index_rows)
    failure_path = args.output_root / "failures.csv"
    with failure_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["sample_id", "manifest_row_number", "error_type", "error"],
        )
        writer.writeheader()
        writer.writerows(failures)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if not failures else "failed",
        "manifest_sha256": manifest_hash,
        "geometry_contract_sha256": geometry_hash,
        "dataset_path_map_sha256": dataset_path_map_hash,
        "selected_count": len(selected),
        "prepared_count": len(index_rows),
        "failure_count": len(failures),
        "preparation_index_sha256": file_sha256(index_path),
        "failures_sha256": file_sha256(failure_path),
    }
    _write_json(args.output_root / "preparation.summary.json", summary)
    if failures:
        raise RuntimeError(
            f"Preparation failed for {len(failures)} of {len(selected)} samples"
        )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
