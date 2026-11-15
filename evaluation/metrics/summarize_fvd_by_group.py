#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from release_io import json_dumps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FVD outputs by seen/unseen and uniform/IPD groups.")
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
        "fvd",
        "i3d_real_clips",
        "i3d_pred_clips",
        "num_samples",
        "missing_predictions",
        "frame_stride",
        "max_frames",
        "i3d_clip_stride",
        "i3d_clip_len",
        "i3d_feature_dim",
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
    for path in sorted(args.output_root.glob("*/*/*/fvd_metrics.json")):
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
    write_csv(args.output_root / "summary_fvd_by_group.csv", rows)
    (args.output_root / "summary_fvd_by_group.json").write_text(
        json_dumps(rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# FVD by Group",
        "",
        "| Group | Model | Variant | FVD ↓ | Real clips | Pred clips | Samples | Missing |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        fvd = row.get("fvd")
        fvd_text = "" if fvd is None else f"{float(fvd):.4f}"
        lines.append(
            "| {group} | {model_name} | {variant} | {fvd} | {i3d_real_clips} | {i3d_pred_clips} | {num_samples} | {missing} |".format(
                group=row.get("group", ""),
                model_name=row.get("model_name", ""),
                variant=row.get("variant", ""),
                fvd=fvd_text,
                i3d_real_clips=row.get("i3d_real_clips", ""),
                i3d_pred_clips=row.get("i3d_pred_clips", ""),
                num_samples=row.get("num_samples", ""),
                missing=row.get("missing_predictions", ""),
            )
        )
    (args.output_root / "summary_fvd_by_group.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json_dumps({"rows": len(rows), "output_root": "OUTPUT_ROOT"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
