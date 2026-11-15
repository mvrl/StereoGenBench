#!/usr/bin/env python3
"""Summarize StereoGenBench metric calibration controls into CSV and LaTeX."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


CONTROL_LABELS = {
    "RenderedTarget": r"Rendered target $I_R$",
    "CopiedLeft": r"Copied left $I_L$",
    "WrongBaselineCam02": r"Wrong-baseline target",
    "RandomRight": r"Random right view",
}

BRANCH_LABELS = {
    "IPD_Gaussian": r"IPD\_Gaussian",
    "Uniform": r"Uniform",
}

METRIC_KEYS = ("psnr", "lpips", "e_match", "p_psnr", "sd_gt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="MetricCalibration")
    parser.add_argument(
        "--controls",
        nargs="+",
        default=["RenderedTarget", "CopiedLeft", "WrongBaselineCam02", "RandomRight"],
    )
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


def mean_value(values: list[Any], allow_inf: bool = False) -> float | None:
    clean = [value for value in (clean_float(v) for v in values) if value is not None]
    if not clean:
        return None
    if allow_inf and any(math.isinf(value) and value > 0 for value in clean):
        return float("inf")
    finite = np.array([value for value in clean if math.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return None
    return float(finite.mean())


def fmt(value: float | None, digits: int) -> str:
    if value is None:
        return "---"
    if math.isinf(value):
        return r"$\infty$"
    return f"{value:.{digits}f}"


def branch_for_row(row: dict[str, str]) -> str:
    sample_id = row.get("sample_id", "")
    if sample_id.startswith("IPD_Gaussian__"):
        return "IPD_Gaussian"
    if sample_id.startswith("Uniform__"):
        return "Uniform"
    return "Unknown"


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("source_view") == "left"]


def read_record(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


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
        writer.writerows(rows)


def latex_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[!h]",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{5pt}",
        r"  \caption{Metric calibration controls on the seen-map evaluation split. "
        r"All controls use the same evaluator configuration as Table~\ref{tab:main-results}; "
        r"the wrong-baseline control uses the same scene rendered from camera 02 while "
        r"the target branch is camera 01.}",
        r"  \label{tab:metric-calibration}",
        r"  \begin{tabular}{l l r r r r r}",
        r"    \toprule",
        r"    Control & Branch & PSNR$\uparrow$ & LPIPS$\downarrow$ &",
        r"    $\mathcal{E}_{\mathrm{Match}}\downarrow$ & P-PSNR$\uparrow$ & SD$\downarrow$ \\",
        r"    \midrule",
    ]
    for index, row in enumerate(rows):
        if index and row["control"] != rows[index - 1]["control"]:
            lines.append(r"    \addlinespace")
        lines.append(
            "    "
            + " & ".join(
                [
                    CONTROL_LABELS.get(row["control"], row["control"]),
                    BRANCH_LABELS.get(row["branch"], row["branch"]),
                    fmt(row["psnr"], 2),
                    fmt(row["lpips"], 4),
                    fmt(row["e_match"], 2),
                    fmt(row["p_psnr"], 2),
                    fmt(row["sd_gt"], 4),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    manifest_rows = read_manifest(args.manifest)
    rows_by_branch: dict[str, list[dict[str, str]]] = {}
    for row in manifest_rows:
        rows_by_branch.setdefault(branch_for_row(row), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for control in args.controls:
        variant_dir = args.metrics_root / args.model_name / control
        for branch in ("IPD_Gaussian", "Uniform"):
            active_rows = rows_by_branch.get(branch, [])
            if not active_rows:
                continue
            records = []
            missing = 0
            non_ok = 0
            for row in active_rows:
                record = read_record(variant_dir / row["sample_view_id"] / "metrics.json")
                if record is None:
                    missing += 1
                    continue
                if record.get("status") != "ok":
                    non_ok += 1
                    continue
                records.append(record)
            summary: dict[str, Any] = {
                "control": control,
                "branch": branch,
                "active_manifest_count": len(active_rows),
                "num_ok": len(records),
                "num_missing": missing,
                "num_non_ok": non_ok,
                "frames_evaluated": int(sum(int(record.get("frames_evaluated") or 0) for record in records)),
            }
            for key in METRIC_KEYS:
                summary[key] = mean_value(
                    [record.get(key) for record in records],
                    allow_inf=(key == "psnr" and control == "RenderedTarget"),
                )
            if control == "RenderedTarget" and summary["psnr"] is None and records:
                summary["psnr"] = float("inf")
            summary_rows.append(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary_metric_calibration_controls.csv", summary_rows)
    tex = latex_table(summary_rows)
    (args.output_dir / "metric_calibration_controls_table.tex").write_text(tex, encoding="utf-8")
    print(tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
