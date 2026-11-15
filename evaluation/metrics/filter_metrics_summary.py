#!/usr/bin/env python3
"""Filter per-sample metrics to an active manifest and write summaries."""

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--title", default="Current Metrics Summary")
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
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(clean.size),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=0)),
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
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


def discover_variants(root: Path) -> list[tuple[str, str, Path]]:
    variants: list[tuple[str, str, Path]] = []
    for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for variant_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
            if "smoke" in variant_dir.name:
                continue
            variants.append((model_dir.name, variant_dir.name, variant_dir))
    return variants


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def main() -> int:
    args = parse_args()
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    active_ids = [row["sample_view_id"] for row in manifest_rows]

    summaries: list[dict[str, Any]] = []
    missing_report: list[dict[str, Any]] = []
    for model, variant, source_variant_dir in discover_variants(args.source_root):
        records: list[dict[str, Any]] = []
        missing: list[str] = []
        non_ok: list[dict[str, Any]] = []
        for sample_view_id in active_ids:
            metrics_json = source_variant_dir / sample_view_id / "metrics.json"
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
                            metrics_json, args.source_root, "SOURCE_ROOT"
                        ),
                        "error_type": type(exc).__name__,
                        "error": redact_text(
                            str(exc),
                            roots={"SOURCE_ROOT": args.source_root},
                        ),
                    }
                )
                continue
            if record.get("status") != "ok":
                non_ok.append(
                    {
                        "sample_view_id": sample_view_id,
                        "metrics_json": safe_path_reference(
                            metrics_json, args.source_root, "SOURCE_ROOT"
                        ),
                        "status": record.get("status"),
                    }
                )
            records.append(record)

        out_variant_dir = args.output_root / model / variant
        ok_records = [record for record in records if record.get("status") == "ok"]
        write_csv(out_variant_dir / "metrics_all.csv", records)

        summary: dict[str, Any] = {
            "model_name": model,
            "variant": variant,
            "active_manifest_count": len(active_ids),
            "num_records": len(records),
            "num_ok": len(ok_records),
            "num_missing_current_manifest": len(missing),
            "frames_evaluated": int(sum(int(record.get("frames_evaluated") or 0) for record in ok_records)),
            "source_variant_dir": safe_path_reference(
                source_variant_dir, args.source_root, "SOURCE_ROOT"
            ),
            "variant_dir": safe_path_reference(
                out_variant_dir, args.output_root, "OUTPUT_ROOT"
            ),
            **machine_provenance(
                args.include_machine_provenance,
                paths={
                    "manifest": args.manifest,
                    "source_variant_dir": source_variant_dir,
                    "variant_dir": out_variant_dir,
                },
            ),
        }
        for key in METRIC_KEYS:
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
                continue
            stats = finite_stats(values)
            summary[key] = stats["mean"]
            summary[f"{key}_std"] = stats["std"]
            summary[f"{key}_count"] = stats["count"]

        out_variant_dir.mkdir(parents=True, exist_ok=True)
        (out_variant_dir / "summary.json").write_text(
            json_dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (out_variant_dir / "missing_current_manifest.json").write_text(
            json_dumps(
                {"missing": missing, "non_ok": non_ok},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        summaries.append(summary)
        if missing or non_ok:
            missing_report.append({"model_name": model, "variant": variant, "missing": missing, "non_ok": non_ok})

    write_csv(args.output_root / "summary_all_variants.csv", summaries)
    (args.output_root / "summary_all_variants.json").write_text(
        json_dumps(summaries, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (args.output_root / "missing_metrics_current_manifest.json").write_text(
        json_dumps(missing_report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        f"# {args.title}",
        "",
        f"Generated at Unix time `{time.time():.0f}`.",
        "",
        f"Manifest: `{safe_path_reference(args.manifest, args.manifest.parent, 'MANIFEST')}`",
        "Source metrics root: `SOURCE_ROOT`",
        f"Active samples: `{len(active_ids)}`",
        "",
        "| Model | Variant | N ok / active | Frames | PSNR | SSIM | LPIPS | EMatch | P-PSNR | SD(gt) | SD(fs) | DispErr(gt) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            "| {model_name} | {variant} | {num_ok}/{active_manifest_count} | {frames_evaluated} | {psnr} | {ssim} | {lpips} | {e_match} | {p_psnr} | {sd_gt} | {sd_fs} | {disp_err_gt} |".format(
                model_name=summary["model_name"],
                variant=summary["variant"],
                num_ok=summary["num_ok"],
                active_manifest_count=summary["active_manifest_count"],
                frames_evaluated=summary["frames_evaluated"],
                psnr=fmt(summary.get("psnr")),
                ssim=fmt(summary.get("ssim")),
                lpips=fmt(summary.get("lpips")),
                e_match=fmt(summary.get("e_match")),
                p_psnr=fmt(summary.get("p_psnr")),
                sd_gt=fmt(summary.get("sd_gt")),
                sd_fs=fmt(summary.get("sd_fs")),
                disp_err_gt=fmt(summary.get("disp_err_gt")),
            )
        )
    if missing_report:
        lines += ["", "## Missing Current Metrics", ""]
        for item in missing_report:
            lines.append(f"- `{item['model_name']}/{item['variant']}`: missing `{len(item['missing'])}` active samples.")
            for sample_view_id in item["missing"]:
                lines.append(f"  - `{sample_view_id}`")
    else:
        lines += ["", "No missing current-manifest metrics were found."]
    (args.output_root / "summary_all_variants.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(summaries)} summaries under OUTPUT_ROOT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
