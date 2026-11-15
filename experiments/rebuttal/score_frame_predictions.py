#!/usr/bin/env python3
"""Score frame-level StereoGenBench predictions on a frozen paired manifest.

This is the explicit PNG contract for the server-side paired-baseline and
resolution experiments.  It consumes the 26-column wrapper-input manifests
created by ``prepare_paired_manifest.py``; it does not consume the separate
27-column video-evaluator manifest.

Default prediction layout:

    <prediction-root>/<sample_id>.png

The output is a tidy, per-sample CSV accepted by both analysis helpers.  The
scorer is strict by default: every manifest row must have one readable
prediction and one decodable target frame, and any failure produces a
machine-readable failure CSV plus a nonzero exit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from dataset_path_map import load_path_map, resolve_mapped_path


REPO_ROOT = Path(__file__).resolve().parents[2]
METRIC_DIR = REPO_ROOT / "release_candidate" / "evaluation" / "metrics"
if str(METRIC_DIR) not in sys.path:
    sys.path.insert(0, str(METRIC_DIR))

from metric_contracts import (  # noqa: E402
    METRIC_CONTRACT_VERSION,
    psnr_uint8,
    ssim_uint8,
)


REQUIRED_MANIFEST_COLUMNS = {
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
    "target_rgb_relpath",
}
SUPPORTED_METRICS = ("psnr", "ssim", "lpips")
SCHEMA_VERSION = "stereogenbench-frame-scorer-v1"
SCORER_VERSION = "1.1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_under_root(root: Path, value: str, field: str) -> Path:
    if not value.strip():
        raise ValueError(f"{field} is empty")
    root = root.expanduser().resolve()
    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{field} escapes its configured root: {value!r}") from exc
    return resolved


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_MANIFEST_COLUMNS - fields
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError("Manifest has no rows")
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        sample_id = row["sample_id"].strip()
        if not sample_id:
            raise ValueError(f"Empty sample_id at manifest row {row_number}")
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id in manifest: {sample_id}")
        seen.add(sample_id)
        frame_index = int(row["frame_index"])
        if frame_index < 0:
            raise ValueError(f"Negative frame_index for {sample_id}")
        for field in ("baseline_cm",):
            value = float(row[field])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite {field} for {sample_id}")
    return rows


@lru_cache(maxsize=32)
def decode_rgb_frame(video_path_text: str, frame_index: int) -> np.ndarray:
    video_path = Path(video_path_text)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream: {video_path}")
        for index, frame in enumerate(container.decode(video=0)):
            if index == frame_index:
                return frame.to_ndarray(format="rgb24")
    raise IndexError(f"Frame {frame_index} unavailable in {video_path}")


def load_prediction(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"OpenCV could not decode prediction: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        raise ValueError(f"Unsupported prediction shape {image.shape}: {path}")
    if image.dtype != np.uint8:
        raise ValueError(f"Prediction must decode to uint8, got {image.dtype}: {path}")
    return image


def resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)


class LpipsMetric:
    def __init__(self, net: str, device: str) -> None:
        import torch
        import lpips

        self.torch = torch
        self.device = torch.device(device)
        self.loss = lpips.LPIPS(net=net).to(self.device).eval()

    def __call__(self, pred: np.ndarray, target: np.ndarray) -> float:
        torch = self.torch
        pred_t = torch.from_numpy(pred.copy()).permute(2, 0, 1).unsqueeze(0).float()
        target_t = (
            torch.from_numpy(target.copy()).permute(2, 0, 1).unsqueeze(0).float()
        )
        pred_t = (pred_t / 127.5 - 1.0).to(self.device)
        target_t = (target_t / 127.5 - 1.0).to(self.device)
        with torch.inference_mode():
            value = self.loss(pred_t, target_t)
        return float(value.detach().cpu().item())


def score_images(
    pred: np.ndarray,
    target: np.ndarray,
    metrics: tuple[str, ...],
    lpips_metric: LpipsMetric | None = None,
) -> dict[str, float]:
    if pred.shape != target.shape:
        raise ValueError(f"Scoring shape mismatch: {pred.shape} != {target.shape}")
    values: dict[str, float] = {}
    if "psnr" in metrics:
        values["psnr"] = psnr_uint8(pred, target)
    if "ssim" in metrics:
        values["ssim"] = ssim_uint8(pred, target)
    if "lpips" in metrics:
        if lpips_metric is None:
            raise ValueError("LPIPS was requested without an initialized metric")
        values["lpips"] = lpips_metric(pred, target)
    return values


def atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def prediction_path_for_row(
    prediction_root: Path,
    template: str,
    row: dict[str, str],
) -> Path:
    try:
        relative = template.format(**row)
    except KeyError as exc:
        raise ValueError(f"Unknown prediction-template field: {exc.args[0]}") from exc
    return resolve_under_root(prediction_root, relative, "prediction path")


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.manifest.resolve()
    manifest_sha256 = sha256_file(manifest_path)
    dataset_root = args.dataset_root.resolve()
    prediction_root = args.prediction_root.resolve()
    metrics = tuple(dict.fromkeys(args.metrics))
    unsupported = set(metrics) - set(SUPPORTED_METRICS)
    if unsupported:
        raise ValueError(f"Unsupported metrics: {sorted(unsupported)}")
    if args.score_width < 7 or args.score_height < 7:
        raise ValueError("Scoring dimensions must be at least 7x7 for SSIM")

    rows = load_manifest(manifest_path)
    if bool(args.dataset_path_map) != bool(
        args.expected_dataset_path_map_sha256
    ):
        raise ValueError(
            "--dataset-path-map and --expected-dataset-path-map-sha256 "
            "must be supplied together"
        )
    path_map: dict[str, object] | None = None
    path_map_hash: str | None = None
    if args.dataset_path_map is not None:
        path_map, path_map_hash = load_path_map(
            args.dataset_path_map,
            expected_sha256=args.expected_dataset_path_map_sha256,
            expected_manifest_sha256=manifest_sha256,
            raw_dataset_root=dataset_root,
        )
    lpips_metric = (
        LpipsMetric(args.lpips_net, args.device) if "lpips" in metrics else None
    )

    output_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    native_prediction_shapes: set[str] = set()
    native_target_shapes: set[str] = set()

    for row in rows:
        sample_id = row["sample_id"].strip()
        stage = "resolve"
        try:
            target_path = (
                resolve_mapped_path(
                    dataset_root, path_map, row["target_rgb_relpath"]
                )
                if path_map is not None
                else resolve_under_root(
                    dataset_root,
                    row["target_rgb_relpath"],
                    "target_rgb_relpath",
                )
            )
            prediction_path = prediction_path_for_row(
                prediction_root, args.prediction_template, row
            )
            stage = "hash_prediction"
            prediction_sha256 = sha256_file(prediction_path)

            stage = "decode_target"
            frame_index = int(row["frame_index"])
            target_native = decode_rgb_frame(str(target_path), frame_index)
            stage = "decode_prediction"
            pred_native = load_prediction(prediction_path)

            native_target_shapes.add(f"{target_native.shape[1]}x{target_native.shape[0]}")
            native_prediction_shapes.add(
                f"{pred_native.shape[1]}x{pred_native.shape[0]}"
            )
            stage = "resize"
            target = resize_rgb(target_native, args.score_width, args.score_height)
            pred = resize_rgb(pred_native, args.score_width, args.score_height)

            stage = "score"
            values = score_images(pred, target, metrics, lpips_metric)
            output_rows.append(
                {
                    "method": args.method,
                    "variant": args.variant,
                    "sample_id": sample_id,
                    "pair_id": row["pair_id"].strip(),
                    "scene_label": row["scene_label"].strip(),
                    "frame_index": frame_index,
                    "baseline_cm": float(row["baseline_cm"]),
                    "baseline_bin_cm": row["baseline_bin_cm"].strip(),
                    "prediction_relpath": prediction_path.relative_to(
                        prediction_root
                    ).as_posix(),
                    "prediction_sha256": prediction_sha256,
                    "target_rgb_relpath": row["target_rgb_relpath"].strip(),
                    "prediction_native_width": pred_native.shape[1],
                    "prediction_native_height": pred_native.shape[0],
                    "target_native_width": target_native.shape[1],
                    "target_native_height": target_native.shape[0],
                    "score_width": args.score_width,
                    "score_height": args.score_height,
                    **values,
                }
            )
        except Exception as exc:  # noqa: BLE001 - failure ledger is intentional
            failures.append(
                {
                    "sample_id": sample_id,
                    "stage": stage,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    output_fields = [
        "method",
        "variant",
        "sample_id",
        "pair_id",
        "scene_label",
        "frame_index",
        "baseline_cm",
        "baseline_bin_cm",
        "prediction_relpath",
        "prediction_sha256",
        "target_rgb_relpath",
        "prediction_native_width",
        "prediction_native_height",
        "target_native_width",
        "target_native_height",
        "score_width",
        "score_height",
        *metrics,
    ]
    atomic_write_csv(args.output_csv.resolve(), output_fields, output_rows)
    failure_path = args.failure_csv.resolve()
    atomic_write_csv(
        failure_path,
        ["sample_id", "stage", "error_type", "error"],
        failures,
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "scorer": {
            "name": Path(__file__).name,
            "version": SCORER_VERSION,
            "source_sha256": sha256_file(Path(__file__).resolve()),
        },
        "status": "complete" if not failures else "partial",
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "dataset_root": str(dataset_root),
        "dataset_path_map": (
            str(args.dataset_path_map.resolve())
            if args.dataset_path_map is not None
            else None
        ),
        "dataset_path_map_sha256": path_map_hash,
        "prediction_root": str(prediction_root),
        "method": args.method,
        "variant": args.variant,
        "metrics": list(metrics),
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "score_width": args.score_width,
        "score_height": args.score_height,
        "prediction_template": args.prediction_template,
        "expected_sample_count": len(rows),
        "scored_sample_count": len(output_rows),
        "failure_count": len(failures),
        "native_prediction_shapes": sorted(native_prediction_shapes),
        "native_target_shapes": sorted(native_target_shapes),
        "output_csv": str(args.output_csv.resolve()),
        "output_csv_sha256": sha256_file(args.output_csv.resolve()),
        "failure_csv": str(failure_path),
        "failure_csv_sha256": sha256_file(failure_path),
        "lpips_net": args.lpips_net if "lpips" in metrics else None,
        "device": args.device if "lpips" in metrics else None,
    }
    summary_path = args.summary_json.resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(rows)} samples failed; see {failure_path}"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-path-map", type=Path)
    parser.add_argument("--expected-dataset-path-map-sha256")
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--prediction-template", default="{sample_id}.png")
    parser.add_argument("--method", required=True)
    parser.add_argument("--variant", default="official_native")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=SUPPORTED_METRICS,
        default=["psnr", "ssim"],
    )
    parser.add_argument("--score-width", type=int, default=832)
    parser.add_argument("--score-height", type=int, default=480)
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
