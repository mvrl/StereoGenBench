#!/usr/bin/env python3
"""Validate and summarize exact-evaluator G1 FID/FVD reruns."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


EXPECTED_COUNTS = {
    "uniform": {"n": 281, "frames": 22_761, "clips": 4_777},
    "ipd_gaussian": {"n": 265, "frames": 21_465, "clips": 4_505},
}

EXPECTED_EVALUATOR_HASHES = {
    "fid_script_sha256": "f50b37ac9112faf4157a79bd7c5816f99a36bc93fb2a76b59ae476caef10d86f",
    "fvd_script_sha256": "0f5ddde736ac120cb3ea7a3740b71822a04a7c9ffbe58cead9b4817fc5691410",
    "i3d_weights_sha256": "bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expect_equal(actual: Any, expected: Any, label: str, path: Path) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch in {path}: expected {expected!r}, got {actual!r}")


def load_single(
    path: Path,
    metric: str,
    *,
    protocol: str,
    kind: str,
    split: str,
    identity_limit: int | None,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != 1:
        raise ValueError(f"expected exactly one result in {path}")
    result = results[0]
    value = result.get(metric)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"invalid {metric} in {path}: {value}")
    if not isinstance(payload.get("missing"), list) or payload["missing"] != []:
        raise ValueError(f"missing must be an explicit empty list in {path}")

    variant = f"step25000_{protocol}_{kind}"
    if identity_limit is not None:
        variant += f"_limit{identity_limit}"
    expected_manifest = f"{protocol}_{split}.csv"
    expected_pred_token = (
        f"/identity_predictions/{protocol}"
        if kind == "identity"
        else "/g1_table5_seen_20260729/bench_pred"
    )
    expected_group = "seen_uniform" if split == "uniform" else "seen_ipd"

    expect_equal(result.get("model_name"), "ReCamMasterG1", "model_name", path)
    expect_equal(result.get("variant"), variant, "variant", path)
    expect_equal(result.get("split"), split, "split", path)
    expect_equal(result.get("group"), expected_group, "group", path)
    if not str(result.get("manifest", "")).endswith(f"/manifests/{expected_manifest}"):
        raise ValueError(f"unexpected manifest in {path}: {result.get('manifest')!r}")
    if expected_pred_token not in str(result.get("pred_root", "")).replace("\\", "/"):
        raise ValueError(f"unexpected pred_root in {path}: {result.get('pred_root')!r}")
    expect_equal(result.get("frame_stride"), 1, "frame_stride", path)
    expect_equal(result.get("max_frames"), None, "max_frames", path)
    if result.get("real_cache_hit") is not False:
        raise ValueError(f"real_cache_hit must be exactly false in {path}")

    if metric == "fid":
        expect_equal(result.get("metric_height"), 480, "metric_height", path)
        expect_equal(result.get("metric_width"), 832, "metric_width", path)
    else:
        expect_equal(result.get("i3d_clip_len"), 16, "i3d_clip_len", path)
        expect_equal(result.get("i3d_clip_stride"), 4, "i3d_clip_stride", path)
        expect_equal(result.get("i3d_feature_dim"), 400, "i3d_feature_dim", path)
    return result


def validate_provenance(root: Path) -> dict[str, Any]:
    path = root / "protocol_provenance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    evaluator = payload.get("evaluator")
    if not isinstance(evaluator, dict):
        raise ValueError(f"missing evaluator provenance in {path}")
    for key, expected in EXPECTED_EVALUATOR_HASHES.items():
        expect_equal(evaluator.get(key), expected, key, path)

    counts = payload.get("counts")
    for protocol in ("table5_raw", "fov_matched"):
        for split, expected in EXPECTED_COUNTS.items():
            expect_equal(
                counts.get(protocol, {}).get(split) if isinstance(counts, dict) else None,
                expected["n"],
                f"counts.{protocol}.{split}",
                path,
            )

    manifest_hashes = payload.get("manifest_sha256")
    if not isinstance(manifest_hashes, dict):
        raise ValueError(f"missing manifest hashes in {path}")
    for protocol in ("table5_raw", "fov_matched"):
        for split in EXPECTED_COUNTS:
            manifest = root / "manifests" / f"{protocol}_{split}.csv"
            expected = manifest_hashes.get(f"{protocol}/{split}")
            if not isinstance(expected, str):
                raise ValueError(f"missing manifest hash for {protocol}/{split} in {path}")
            expect_equal(sha256(manifest), expected, f"manifest hash {protocol}/{split}", manifest)
    return payload


def result_path(
    root: Path,
    kind: str,
    protocol: str,
    metric: str,
    split: str,
    limit: int | None,
) -> Path:
    variant = f"step25000_{protocol}_{kind}"
    if limit is not None:
        variant += f"_limit{limit}"
    filename = f"{metric}_metrics.json"
    return (
        root
        / "outputs"
        / kind
        / protocol
        / metric
        / split
        / "ReCamMasterG1"
        / variant
        / filename
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--identity-limit", type=int, default=8)
    parser.add_argument("--require-full", action="store_true")
    args = parser.parse_args()

    provenance = validate_provenance(args.root)
    rows: list[dict[str, Any]] = []
    identity: list[dict[str, Any]] = []
    for protocol in ("table5_raw", "fov_matched"):
        for metric in ("fid", "fvd"):
            path = result_path(args.root, "identity", protocol, metric, "uniform", args.identity_limit)
            result = load_single(
                path,
                metric,
                protocol=protocol,
                kind="identity",
                split="uniform",
                identity_limit=args.identity_limit,
            )
            value = float(result[metric])
            expect_equal(result.get("num_samples"), args.identity_limit, "identity num_samples", path)
            if metric == "fid":
                expect_equal(
                    result.get("real_frames"),
                    args.identity_limit * 81,
                    "identity real_frames",
                    path,
                )
                expect_equal(
                    result.get("pred_frames"),
                    args.identity_limit * 81,
                    "identity pred_frames",
                    path,
                )
            else:
                expect_equal(
                    result.get("i3d_real_clips"),
                    args.identity_limit * 17,
                    "identity real clips",
                    path,
                )
                expect_equal(
                    result.get("i3d_pred_clips"),
                    args.identity_limit * 17,
                    "identity pred clips",
                    path,
                )
            identity.append(
                {
                    "protocol": protocol,
                    "metric": metric.upper(),
                    "value": value,
                    "pass": abs(value) <= 1e-5,
                    "real_cache_hit": result["real_cache_hit"],
                    "path": str(path),
                }
            )

    if not all(row["pass"] for row in identity):
        raise RuntimeError(f"identity validation failed: {identity}")

    if args.require_full:
        for protocol in ("table5_raw", "fov_matched"):
            for split in ("uniform", "ipd_gaussian"):
                fid_path = result_path(args.root, "full", protocol, "fid", split, None)
                fvd_path = result_path(args.root, "full", protocol, "fvd", split, None)
                fid = load_single(
                    fid_path,
                    "fid",
                    protocol=protocol,
                    kind="full",
                    split=split,
                    identity_limit=None,
                )
                fvd = load_single(
                    fvd_path,
                    "fvd",
                    protocol=protocol,
                    kind="full",
                    split=split,
                    identity_limit=None,
                )
                expected = EXPECTED_COUNTS[split]
                expect_equal(fid.get("num_samples"), expected["n"], "FID num_samples", fid_path)
                expect_equal(fvd.get("num_samples"), expected["n"], "FVD num_samples", fvd_path)
                expect_equal(fid.get("real_frames"), expected["frames"], "FID real_frames", fid_path)
                expect_equal(fid.get("pred_frames"), expected["frames"], "FID pred_frames", fid_path)
                expect_equal(fvd.get("i3d_real_clips"), expected["clips"], "FVD real clips", fvd_path)
                expect_equal(fvd.get("i3d_pred_clips"), expected["clips"], "FVD pred clips", fvd_path)
                reportable = protocol == "fov_matched"
                rows.append(
                    {
                        "protocol": protocol,
                        "split": split,
                        "n": int(fid["num_samples"]),
                        "frames": int(fid["real_frames"]),
                        "clips": int(fvd["i3d_real_clips"]),
                        "fid": float(fid["fid"]),
                        "fvd": float(fvd["fvd"]),
                        "reportable_current_panel": reportable,
                        "diagnostic_only": not reportable,
                        "submitted_table5_exact_reproduction": False,
                        "fid_real_cache_hit": fid["real_cache_hit"],
                        "fvd_real_cache_hit": fvd["real_cache_hit"],
                        "fid_path": str(fid_path),
                        "fvd_path": str(fvd_path),
                    }
                )

    summary = {
        "scope": {
            "panel": "current 546-video seen-map panel (Uniform 281; IPD Gaussian 265)",
            "metric_implementation": "frozen paper Table-5 FID/FVD implementation",
            "fov_matched": "reportable current-panel result",
            "table5_raw": "reference-mismatch diagnostic only; do not publish as the G1 result",
            "submitted_table5_exact_reproduction": False,
        },
        "provenance": {
            "validated": True,
            "evaluator": provenance["evaluator"],
            "manifest_sha256": provenance["manifest_sha256"],
        },
        "identity": identity,
        "full": rows,
    }
    (args.root / "validated_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# ReCamMaster G1 exact-evaluator FID/FVD rerun",
        "",
        "## Identity validation",
        "",
        "| Protocol | Metric | Value | Pass |",
        "|---|---:|---:|---:|",
    ]
    for row in identity:
        lines.append(
            f"| {row['protocol']} | {row['metric']} | {row['value']:.8f} | {'yes' if row['pass'] else 'no'} |"
        )
    if rows:
        reportable_rows = [row for row in rows if row["reportable_current_panel"]]
        diagnostic_rows = [row for row in rows if row["diagnostic_only"]]
        lines += [
            "",
            "## Reportable current-panel result: FOV-matched references",
            "",
            "Uses the frozen paper Table-5 metric implementation on the current 546-video panel.",
            "This is not an exact reproduction of the submitted 554-video Table-5 panel.",
            "",
            "| Target protocol | Branch | n | Frames | I3D clips | FID ↓ | FVD ↓ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in reportable_rows:
            lines.append(
                f"| {row['protocol']} | {row['split']} | {row['n']} | {row['frames']} | "
                f"{row['clips']} | {row['fid']:.4f} | {row['fvd']:.4f} |"
            )
        lines += [
            "",
            "## Diagnostic only: mismatched raw references",
            "",
            "**Do not publish these values as the G1 result.** They quantify the effect of pairing",
            "the 832x480 ReCamMaster prediction with the original full-FOV raw target.",
            "",
            "| Target protocol | Branch | n | Frames | I3D clips | FID ↓ | FVD ↓ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in diagnostic_rows:
            lines.append(
                f"| {row['protocol']} | {row['split']} | {row['n']} | {row['frames']} | "
                f"{row['clips']} | {row['fid']:.4f} | {row['fvd']:.4f} |"
            )
    (args.root / "validated_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
