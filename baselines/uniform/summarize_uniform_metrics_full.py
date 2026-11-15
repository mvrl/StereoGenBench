#!/usr/bin/env python3
"""Summarize full StereoGenBench uniform metrics JSON outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/storage1/fs1/jacobsn/Active/user_f.qiao")
DEFAULT_OUTPUT_ROOT = ROOT / "benchmark_model_evaluation/image_models/uniform/evaluation/metrics_v2_full"


METRIC_KEYS = [
    "psnr",
    "ssim",
    "lpips",
    "e_match",
    "p_psnr",
    "sd",
    "sd_gt",
    "sd_fs",
    "disp_err_gt",
    "disp_err_fs",
    "a_gt_mean",
    "a_fs_mean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize metrics_v2_full outputs.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--min-count", type=int, default=1)
    return parser.parse_args()


def clean_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value == "inf":
        return float("inf")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def finite_stats(values: list[Any]) -> dict[str, float | int | None]:
    clean = np.array(
        [v for v in (clean_float(value) for value in values) if v is not None and math.isfinite(v)],
        dtype=np.float64,
    )
    if clean.size == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(clean.size),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=0)),
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


def discover_variants(root: Path, include_smoke: bool) -> list[tuple[str, str, Path]]:
    variants: list[tuple[str, str, Path]] = []
    for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for variant_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
            if not include_smoke and "smoke" in variant_dir.name:
                continue
            variants.append((model_dir.name, variant_dir.name, variant_dir))
    return variants


def read_records(variant_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for metrics_json in sorted(variant_dir.glob("*/metrics.json")):
        try:
            record = json.loads(metrics_json.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            records.append({"status": "read_error", "metrics_json": str(metrics_json), "error": repr(exc)})
            continue
        records.append(record)
    return records


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key == "frame_metrics":
                continue
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def summarize_variant(model: str, variant: str, variant_dir: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    ok_records = [record for record in records if record.get("status") == "ok"]
    summary: dict[str, Any] = {
        "model_name": model,
        "variant": variant,
        "num_records": len(records),
        "num_ok": len(ok_records),
        "frames_evaluated": int(sum(int(record.get("frames_evaluated") or 0) for record in ok_records)),
        "variant_dir": str(variant_dir),
    }
    for key in METRIC_KEYS:
        stats = finite_stats([record.get(key) for record in ok_records])
        summary[key] = stats["mean"]
        summary[f"{key}_std"] = stats["std"]
        summary[f"{key}_count"] = stats["count"]
    return summary


def main() -> int:
    args = parse_args()
    summaries: list[dict[str, Any]] = []
    for model, variant, variant_dir in discover_variants(args.output_root, args.include_smoke):
        records = read_records(variant_dir)
        if len(records) < args.min_count:
            continue
        write_csv(variant_dir / "metrics_all.csv", records)
        summary = summarize_variant(model, variant, variant_dir, records)
        (variant_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        summaries.append(summary)

    write_csv(args.output_root / "summary_all_variants.csv", summaries)
    (args.output_root / "summary_all_variants.json").write_text(json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {len(summaries)} summaries under {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
