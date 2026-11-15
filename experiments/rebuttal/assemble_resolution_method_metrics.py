#!/usr/bin/env python3
"""Validate 12 seeded score cells and assemble the Stage B analysis panel."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from prepare_resolution_method_execution import (
    BASE_SEEDS,
    METHODS,
    SCORE_SIZE_WH,
    VARIANTS,
    file_sha256,
    require_hash,
)


SCHEMA_VERSION = "stereogenbench-resolution-method-metrics-v1"


def _atomic_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=fieldnames, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _load_manifest(path: Path) -> tuple[list[str], dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    order = [row["sample_id"].strip() for row in rows]
    scenes = {row["sample_id"].strip(): row["scene_label"].strip() for row in rows}
    if not order or len(order) != len(set(order)) or len(scenes) != len(order):
        raise ValueError("invalid expected manifest")
    return order, scenes


def _metric_path(root: Path, method: str, variant: str, seed: int) -> Path:
    return root / f"{method}__{variant}__base_seed_{seed}.csv"


def _failure_path(root: Path, method: str, variant: str, seed: int) -> Path:
    return root / f"{method}__{variant}__base_seed_{seed}.failures.csv"


def _load_cell(
    path: Path,
    failure_path: Path,
    *,
    method: str,
    variant: str,
    manifest_order: list[str],
    scenes: dict[str, str],
    collection_files: dict[str, Any],
    expected_native_shape_wh: tuple[int, int],
) -> dict[str, dict[str, Any]]:
    with failure_path.open("r", encoding="utf-8-sig", newline="") as stream:
        failures = list(csv.DictReader(stream))
    if failures:
        raise ValueError(f"score failures are nonempty: {failure_path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "method",
            "variant",
            "sample_id",
            "scene_label",
            "prediction_sha256",
            "prediction_native_width",
            "prediction_native_height",
            "score_width",
            "score_height",
            "psnr",
            "ssim",
        }
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"metric CSV is missing fields: {path}")
        rows = list(reader)
    if [row["sample_id"].strip() for row in rows] != manifest_order:
        raise ValueError(f"metric CSV order/coverage mismatch: {path}")
    result: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(rows, start=2):
        sample_id = row["sample_id"].strip()
        if row["method"].strip() != method or row["variant"].strip() != variant:
            raise ValueError(f"cell identity mismatch at {path}:{row_number}")
        if row["scene_label"].strip() != scenes[sample_id]:
            raise ValueError(f"scene mismatch at {path}:{row_number}")
        if (int(row["score_width"]), int(row["score_height"])) != SCORE_SIZE_WH:
            raise ValueError(f"scoring grid mismatch at {path}:{row_number}")
        observed_native_shape = (
            int(row["prediction_native_width"]),
            int(row["prediction_native_height"]),
        )
        if observed_native_shape != expected_native_shape_wh:
            raise ValueError(
                f"native prediction shape mismatch at {path}:{row_number}: "
                f"{observed_native_shape} != {expected_native_shape_wh}"
            )
        expected_hash = collection_files[sample_id]["prediction_sha256"]
        if row["prediction_sha256"].strip().lower() != expected_hash:
            raise ValueError(f"prediction hash mismatch at {path}:{row_number}")
        values = {metric: float(row[metric]) for metric in ("psnr", "ssim")}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"non-finite score at {path}:{row_number}")
        result[sample_id] = {
            **values,
            "prediction_sha256": expected_hash,
            "prediction_native_width": int(row["prediction_native_width"]),
            "prediction_native_height": int(row["prediction_native_height"]),
        }
    return result


def assemble(args: argparse.Namespace) -> dict[str, Any]:
    for path in (args.seed_output_csv, args.raw_output_csv, args.failure_ledger, args.summary_json):
        if path.exists() and not args.overwrite:
            raise FileExistsError(path)
    plan_hash = require_hash(
        args.plan, args.expected_plan_sha256, "execution plan"
    )
    collection_hash = require_hash(
        args.collection_summary,
        args.expected_collection_sha256,
        "collection summary",
    )
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    collection = json.loads(
        args.collection_summary.read_text(encoding="utf-8")
    )
    if collection.get("status") != "complete":
        raise ValueError("collection is not complete")
    if collection.get("plan_sha256") != plan_hash:
        raise ValueError("collection is not bound to execution plan")
    manifest = Path(str(plan["inputs"]["manifest"]))
    manifest_hash = require_hash(
        manifest, str(plan["inputs"]["manifest_sha256"]), "manifest"
    )
    manifest_order, scenes = _load_manifest(manifest)
    if len(manifest_order) != 833:
        raise ValueError("Stage B analysis requires all 833 rows")

    cells: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    input_ledger: dict[str, Any] = {}
    for method in METHODS:
        for variant in VARIANTS:
            for seed in BASE_SEEDS:
                cell_id = f"{method}/{variant}/base_seed_{seed}"
                collection_cell = collection["cells"].get(cell_id)
                if not isinstance(collection_cell, dict):
                    raise ValueError(f"missing collection cell: {cell_id}")
                metric_path = _metric_path(
                    args.metrics_root, method, variant, seed
                )
                failure_path = _failure_path(
                    args.metrics_root, method, variant, seed
                )
                cells[(method, variant, seed)] = _load_cell(
                    metric_path,
                    failure_path,
                    method=method,
                    variant=variant,
                    manifest_order=manifest_order,
                    scenes=scenes,
                    collection_files=collection_cell["files"],
                    expected_native_shape_wh=(
                        (768, 768)
                        if method == "GenStereo"
                        and variant == "official_native"
                        else (1280, 1280)
                        if method == "ZeroStereo"
                        and variant == "official_native"
                        else (512, 512)
                    ),
                )
                input_ledger[cell_id] = {
                    "metrics_csv": str(metric_path.resolve()),
                    "metrics_csv_sha256": file_sha256(metric_path),
                    "failure_csv": str(failure_path.resolve()),
                    "failure_csv_sha256": file_sha256(failure_path),
                    "rows": len(manifest_order),
                }

    seeded_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for sample_id in manifest_order:
        for method in METHODS:
            for variant in VARIANTS:
                psnr_values: list[float] = []
                ssim_values: list[float] = []
                native_shapes: set[tuple[int, int]] = set()
                for seed in BASE_SEEDS:
                    row = cells[(method, variant, seed)][sample_id]
                    psnr_values.append(row["psnr"])
                    ssim_values.append(row["ssim"])
                    native_shapes.add(
                        (
                            row["prediction_native_width"],
                            row["prediction_native_height"],
                        )
                    )
                    seeded_rows.append(
                        {
                            "method": method,
                            "variant": variant,
                            "base_seed": seed,
                            "sample_id": sample_id,
                            "scene_label": scenes[sample_id],
                            "psnr": format(row["psnr"], ".17g"),
                            "ssim": format(row["ssim"], ".17g"),
                            "prediction_sha256": row["prediction_sha256"],
                            "score_width": SCORE_SIZE_WH[0],
                            "score_height": SCORE_SIZE_WH[1],
                        }
                    )
                if len(native_shapes) != 1:
                    raise ValueError(
                        f"native output shape differs across seeds: "
                        f"{method}/{variant}/{sample_id}"
                    )
                raw_rows.append(
                    {
                        "method": method,
                        "variant": variant,
                        "sample_id": sample_id,
                        "scene_label": scenes[sample_id],
                        "psnr": format(fmean(psnr_values), ".17g"),
                        "ssim": format(fmean(ssim_values), ".17g"),
                        "psnr_seed_sd": format(pstdev(psnr_values), ".17g"),
                        "ssim_seed_sd": format(pstdev(ssim_values), ".17g"),
                        "seed_count": len(BASE_SEEDS),
                        "score_width": SCORE_SIZE_WH[0],
                        "score_height": SCORE_SIZE_WH[1],
                    }
                )
    _atomic_csv(
        args.seed_output_csv,
        [
            "method",
            "variant",
            "base_seed",
            "sample_id",
            "scene_label",
            "psnr",
            "ssim",
            "prediction_sha256",
            "score_width",
            "score_height",
        ],
        seeded_rows,
    )
    _atomic_csv(
        args.raw_output_csv,
        [
            "method",
            "variant",
            "sample_id",
            "scene_label",
            "psnr",
            "ssim",
            "psnr_seed_sd",
            "ssim_seed_sd",
            "seed_count",
            "score_width",
            "score_height",
        ],
        raw_rows,
    )
    _atomic_csv(
        args.failure_ledger,
        [
            "method",
            "variant",
            "base_seed",
            "sample_id",
            "stage",
            "error_type",
            "error",
        ],
        [],
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "aggregation": {
            "estimand": (
                "per-sample arithmetic mean of PSNR/SSIM over the three "
                "frozen base-seed runs"
            ),
            "base_seeds": list(BASE_SEEDS),
            "seed_count": len(BASE_SEEDS),
            "score_width": SCORE_SIZE_WH[0],
            "score_height": SCORE_SIZE_WH[1],
        },
        "accounting": {
            "manifest_rows": len(manifest_order),
            "cells": len(METHODS) * len(VARIANTS),
            "seeded_cells": len(METHODS) * len(VARIANTS) * len(BASE_SEEDS),
            "seeded_rows": len(seeded_rows),
            "raw_rows": len(raw_rows),
            "failures": 0,
        },
        "provenance": {
            "plan": str(args.plan.resolve()),
            "plan_sha256": plan_hash,
            "collection_summary": str(args.collection_summary.resolve()),
            "collection_summary_sha256": collection_hash,
            "manifest": str(manifest.resolve()),
            "manifest_sha256": manifest_hash,
            "inputs": input_ledger,
        },
        "outputs": {
            "seed_metrics_csv": str(args.seed_output_csv.resolve()),
            "seed_metrics_csv_sha256": file_sha256(args.seed_output_csv),
            "raw_metrics_csv": str(args.raw_output_csv.resolve()),
            "raw_metrics_csv_sha256": file_sha256(args.raw_output_csv),
            "failure_ledger": str(args.failure_ledger.resolve()),
            "failure_ledger_sha256": file_sha256(args.failure_ledger),
        },
    }
    _atomic_json(args.summary_json, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--collection-summary", type=Path, required=True)
    parser.add_argument("--expected-collection-sha256", required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--seed-output-csv", type=Path, required=True)
    parser.add_argument("--raw-output-csv", type=Path, required=True)
    parser.add_argument("--failure-ledger", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    print(json.dumps(assemble(build_parser().parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
