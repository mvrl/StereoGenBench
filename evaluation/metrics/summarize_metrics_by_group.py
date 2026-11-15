#!/usr/bin/env python3
"""Summarize per-sample metric JSON files by StereoGenBench data group."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from metric_contracts import aggregate_psnr
from release_io import (
    json_dumps,
    machine_provenance,
    redact_text,
    safe_path_reference,
)


DEFAULT_METRICS = [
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
    "e_match_m_gt_mean",
    "e_match_m_pred_mean",
    "e_match_m_inter_mean",
    "e_match_m_union_mean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize metrics by seen/unseen and uniform/IPD group.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=["uniform", "ipd_gaussian", "unseen"], required=True)
    parser.add_argument("--source-view", default="left")
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--include-machine-provenance", action="store_true")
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
        return {"count": 0, "mean": None, "std": None, "median": None, "p95": None, "min": None, "max": None}
    return {
        "count": int(clean.size),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=0)),
        "median": float(np.median(clean)),
        "p95": float(np.percentile(clean, 95)),
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


def read_manifest(path: Path, source_view: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("source_view") == source_view]
    return sorted(rows, key=lambda row: row["sample_view_id"])


def group_for_row(split: str, row: dict[str, str]) -> str:
    if split == "uniform":
        return "seen_uniform"
    if split == "ipd_gaussian":
        return "seen_ipd"
    sample_view_id = row.get("sample_view_id", "")
    sample_id = row.get("sample_id", sample_view_id)
    key = sample_id or sample_view_id
    if key.startswith("IPD_Gaussian__") or sample_view_id.startswith("IPD_Gaussian__"):
        return "unseen_ipd"
    if key.startswith("Uniform__") or sample_view_id.startswith("Uniform__"):
        return "unseen_uniform"
    return "unseen_unknown"


def discover_variants(root: Path, include_smoke: bool) -> list[tuple[str, str, Path]]:
    variants: list[tuple[str, str, Path]] = []
    if not root.exists():
        return variants
    for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for variant_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
            if not include_smoke and "smoke" in variant_dir.name.lower():
                continue
            variants.append((model_dir.name, variant_dir.name, variant_dir))
    return variants


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def main() -> int:
    args = parse_args()
    rows = read_manifest(args.manifest, args.source_view)
    group_by_sample = {row["sample_view_id"]: group_for_row(args.split, row) for row in rows}
    active_ids_by_group: dict[str, set[str]] = {}
    for sample_view_id, group in group_by_sample.items():
        active_ids_by_group.setdefault(group, set()).add(sample_view_id)

    summaries: list[dict[str, Any]] = []
    missing_report: list[dict[str, Any]] = []
    for model, variant, variant_dir in discover_variants(args.output_root, args.include_smoke):
        for group, active_ids in sorted(active_ids_by_group.items()):
            records: list[dict[str, Any]] = []
            missing: list[str] = []
            non_ok: list[dict[str, Any]] = []
            for sample_view_id in sorted(active_ids):
                metrics_json = variant_dir / sample_view_id / "metrics.json"
                if not metrics_json.exists():
                    missing.append(sample_view_id)
                    continue
                try:
                    record = json.loads(metrics_json.read_text(encoding="utf-8"))
                except Exception as exc:  # noqa: BLE001
                    non_ok.append(
                        {
                            "sample_view_id": sample_view_id,
                            "metrics_json": safe_path_reference(
                                metrics_json, args.output_root, "OUTPUT_ROOT"
                            ),
                            "error_type": type(exc).__name__,
                            "error": redact_text(
                                str(exc),
                                roots={"OUTPUT_ROOT": args.output_root},
                            ),
                        }
                    )
                    continue
                if record.get("status") != "ok":
                    non_ok.append(
                        {
                            "sample_view_id": sample_view_id,
                            "metrics_json": safe_path_reference(
                                metrics_json, args.output_root, "OUTPUT_ROOT"
                            ),
                            "status": record.get("status"),
                        }
                    )
                records.append(record)

            ok_records = [record for record in records if record.get("status") == "ok"]
            summary: dict[str, Any] = {
                "split": args.split,
                "group": group,
                "model_name": model,
                "variant": variant,
                "active_manifest_count": len(active_ids),
                "num_records": len(records),
                "num_ok": len(ok_records),
                "num_missing_current_manifest": len(missing),
                "frames_evaluated": int(sum(int(record.get("frames_evaluated") or 0) for record in ok_records)),
                "variant_dir": safe_path_reference(
                    variant_dir, args.output_root, "OUTPUT_ROOT"
                ),
                **machine_provenance(
                    args.include_machine_provenance,
                    paths={
                        "manifest": args.manifest,
                        "variant_dir": variant_dir,
                        "output_root": args.output_root,
                    },
                ),
            }
            for key in args.metrics:
                values = [record.get(key) for record in ok_records]
                if key == "psnr":
                    values = [
                        (
                            float("inf")
                            if record.get("psnr_is_infinite") is True
                            else record.get("psnr")
                        )
                        for record in ok_records
                    ]
                    psnr = aggregate_psnr(values)
                    summary["psnr"] = psnr["psnr"]
                    summary["psnr_is_infinite"] = psnr["psnr_is_infinite"]
                    summary["psnr_infinite_sample_count"] = psnr[
                        "psnr_infinite_frame_count"
                    ]
                    summary["psnr_finite_sample_count"] = psnr[
                        "psnr_finite_frame_count"
                    ]
                    summary["psnr_count"] = psnr["psnr_valid_frame_count"]
                    stats = finite_stats(values)
                    summary["psnr_std"] = (
                        None if psnr["psnr_is_infinite"] else stats["std"]
                    )
                    summary["psnr_median"] = (
                        None if psnr["psnr_is_infinite"] else stats["median"]
                    )
                    summary["psnr_p95"] = (
                        None if psnr["psnr_is_infinite"] else stats["p95"]
                    )
                    continue
                stats = finite_stats(values)
                summary[key] = stats["mean"]
                summary[f"{key}_std"] = stats["std"]
                summary[f"{key}_median"] = stats["median"]
                summary[f"{key}_p95"] = stats["p95"]
                summary[f"{key}_count"] = stats["count"]
            summaries.append(summary)
            if missing or non_ok:
                missing_report.append(
                    {
                        "split": args.split,
                        "group": group,
                        "model_name": model,
                        "variant": variant,
                        "missing": missing,
                        "non_ok": non_ok,
                    }
                )

    write_csv(args.output_root / f"summary_by_group_{args.split}.csv", summaries)
    (args.output_root / f"summary_by_group_{args.split}.json").write_text(
        json_dumps(summaries, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (args.output_root / f"missing_by_group_{args.split}.json").write_text(
        json_dumps(missing_report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        f"# Metrics Summary by Group: {args.split}",
        "",
        f"Generated at Unix time `{time.time():.0f}`.",
        "",
        f"Manifest: `{safe_path_reference(args.manifest, args.manifest.parent, 'MANIFEST')}`",
        "Output root: `OUTPUT_ROOT`",
        "",
        "| Group | Model | Variant | N ok / active | Frames | EMatch | SD-GT | SD-GT median | DispErr-GT |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            "| {group} | {model_name} | {variant} | {num_ok}/{active_manifest_count} | {frames_evaluated} | {e_match} | {sd_gt} | {sd_gt_median} | {disp_err_gt} |".format(
                group=summary["group"],
                model_name=summary["model_name"],
                variant=summary["variant"],
                num_ok=summary["num_ok"],
                active_manifest_count=summary["active_manifest_count"],
                frames_evaluated=summary["frames_evaluated"],
                e_match=fmt(summary.get("e_match")),
                sd_gt=fmt(summary.get("sd_gt")),
                sd_gt_median=fmt(summary.get("sd_gt_median")),
                disp_err_gt=fmt(summary.get("disp_err_gt")),
            )
        )
    (args.output_root / f"summary_by_group_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(summaries)} grouped summaries under OUTPUT_ROOT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
