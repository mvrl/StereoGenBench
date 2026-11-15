#!/usr/bin/env python3
"""Prepare auditable ReCamMaster G1 FID/FVD rerun manifests.

Two target protocols are materialized without changing existing predictions:

* ``table5_raw`` uses the original StereoGenBench right-view video, matching the
  target lineage used by the released Table-5 evaluator.
* ``fov_matched`` uses the 832x480 target panel paired with the ReCamMaster
  prediction, matching the field of view used for the pointwise G1 metrics.

The script also creates identity-prediction trees whose generated videos are
symlinks to the exact target videos.  Existing nonmatching paths are never
overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


SPLITS = {
    "uniform": "Uniform",
    "ipd_gaussian": "IPD_Gaussian",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"manifest has no header: {path}")
        return list(reader.fieldnames), list(reader)


def write_rows(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ensure_identity_link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != target.resolve():
            raise RuntimeError(f"refusing to replace nonmatching identity path: {link}")
        return
    os.symlink(target, link)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--raw-right-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fid-script", type=Path, required=True)
    parser.add_argument("--fvd-script", type=Path, required=True)
    parser.add_argument("--i3d-weights", type=Path, required=True)
    args = parser.parse_args()

    fields, source_rows = read_rows(args.source_manifest)
    required = {"sample_view_id", "sample_id", "source_view", "target_view", "target_rgb", "frames"}
    missing_fields = sorted(required.difference(fields))
    if missing_fields:
        raise ValueError(f"source manifest is missing fields: {missing_fields}")

    protocol_rows: dict[str, dict[str, list[dict[str, str]]]] = {
        protocol: {split: [] for split in SPLITS}
        for protocol in ("table5_raw", "fov_matched")
    }
    validation_errors: list[str] = []

    for row in sorted(source_rows, key=lambda item: item["sample_view_id"]):
        split = next((name for name, token in SPLITS.items() if token in row["sample_id"]), None)
        if split is None:
            validation_errors.append(f"unclassified sample: {row['sample_id']}")
            continue

        pred = args.pred_root / row["sample_view_id"] / f"generated_{row['target_view']}.mp4"
        fov_target = Path(row["target_rgb"])
        raw_target = args.raw_right_root / f"{row['sample_id']}.mp4"
        for label, path in (("prediction", pred), ("fov_target", fov_target), ("raw_target", raw_target)):
            if not path.is_file():
                validation_errors.append(f"missing {label}: {path}")

        fov_row = dict(row)
        raw_row = dict(row)
        fov_row["target_rgb"] = str(fov_target.resolve())
        raw_row["target_rgb"] = str(raw_target.resolve())
        protocol_rows["fov_matched"][split].append(fov_row)
        protocol_rows["table5_raw"][split].append(raw_row)

    if validation_errors:
        preview = "\n".join(validation_errors[:20])
        raise RuntimeError(f"{len(validation_errors)} validation errors\n{preview}")

    counts: dict[str, dict[str, int]] = {}
    manifest_hashes: dict[str, str] = {}
    examples: dict[str, dict[str, dict[str, str]]] = {}
    for protocol, by_split in protocol_rows.items():
        counts[protocol] = {}
        examples[protocol] = {}
        for split, rows in by_split.items():
            if not rows:
                raise RuntimeError(f"no rows for {protocol}/{split}")
            manifest = args.output_root / "manifests" / f"{protocol}_{split}.csv"
            write_rows(manifest, fields, rows)
            counts[protocol][split] = len(rows)
            manifest_hashes[f"{protocol}/{split}"] = sha256(manifest)
            first = rows[0]
            examples[protocol][split] = {
                "sample_view_id": first["sample_view_id"],
                "target_rgb": first["target_rgb"],
                "prediction": str(
                    (args.pred_root / first["sample_view_id"] / f"generated_{first['target_view']}.mp4").resolve()
                ),
            }
            identity = (
                args.output_root
                / "identity_predictions"
                / protocol
                / first["sample_view_id"]
                / f"generated_{first['target_view']}.mp4"
            )
            # Materialize all links, not only the example.
            for identity_row in rows:
                identity_target = Path(identity_row["target_rgb"])
                identity_link = (
                    args.output_root
                    / "identity_predictions"
                    / protocol
                    / identity_row["sample_view_id"]
                    / f"generated_{identity_row['target_view']}.mp4"
                )
                ensure_identity_link(identity_link, identity_target)
            examples[protocol][split]["identity_prediction"] = str(identity.resolve())

    provenance = {
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": sha256(args.source_manifest),
        "prediction_root": str(args.pred_root.resolve()),
        "raw_right_root": str(args.raw_right_root.resolve()),
        "counts": counts,
        "manifest_sha256": manifest_hashes,
        "evaluator": {
            "fid_script": str(args.fid_script.resolve()),
            "fid_script_sha256": sha256(args.fid_script),
            "fvd_script": str(args.fvd_script.resolve()),
            "fvd_script_sha256": sha256(args.fvd_script),
            "i3d_weights": str(args.i3d_weights.resolve()),
            "i3d_weights_sha256": sha256(args.i3d_weights),
        },
        "protocols": {
            "table5_raw": "Original StereoGenBench right-view videos; exact Table-5 target lineage.",
            "fov_matched": "832x480 target panels paired with ReCamMaster predictions.",
        },
        "examples": examples,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "protocol_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(provenance, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
