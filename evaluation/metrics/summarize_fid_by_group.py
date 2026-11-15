#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from release_io import json_dumps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FID outputs by seen/unseen and uniform/IPD groups.")
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def load_record(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "group",
        "model_name",
        "variant",
        "fid",
        "real_frames",
        "pred_frames",
        "num_samples",
        "missing_predictions",
        "frame_stride",
        "max_frames",
        "metric_width",
        "metric_height",
        "pred_root",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def main() -> int:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for path in sorted(args.output_root.glob("*/*/*/fid_metrics.json")):
        payload = load_record(path)
        missing = payload.get("missing") or []
        missing_count = len(missing)
        for result in payload.get("results", []):
            rows.append(
                {
                    **result,
                    "missing_predictions": missing_count,
                }
            )
    rows.sort(key=lambda r: (str(r.get("group")), str(r.get("model_name")), str(r.get("variant"))))
    write_csv(args.output_root / "summary_fid_by_group.csv", rows)
    (args.output_root / "summary_fid_by_group.json").write_text(
        json_dumps(rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# FID by Group",
        "",
        "| Group | Model | Variant | FID ↓ | Real frames | Pred frames | Samples | Missing |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        fid = row.get("fid")
        fid_text = "" if fid is None else f"{float(fid):.4f}"
        lines.append(
            "| {group} | {model_name} | {variant} | {fid} | {real_frames} | {pred_frames} | {num_samples} | {missing} |".format(
                group=row.get("group", ""),
                model_name=row.get("model_name", ""),
                variant=row.get("variant", ""),
                fid=fid_text,
                real_frames=row.get("real_frames", ""),
                pred_frames=row.get("pred_frames", ""),
                num_samples=row.get("num_samples", ""),
                missing=row.get("missing_predictions", ""),
            )
        )
    (args.output_root / "summary_fid_by_group.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json_dumps({"rows": len(rows), "output_root": "OUTPUT_ROOT"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
