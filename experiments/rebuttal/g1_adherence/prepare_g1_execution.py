#!/usr/bin/env python3
"""Materialize the hash-bound four-shard execution selected by the smoke gate."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from g1_utils import (
    CONDITIONS,
    file_sha256,
    load_json_object,
    require_sha256,
    resolve_under,
    write_json_exclusive,
)
from run_stereospace_adherence import load_condition_plan


SCHEMA_VERSION = "stereogenbench-g1-execution-spec-v1"
DECISION_SCHEMA_VERSION = "stereogenbench-g1-resource-decision-v1"


def _manifest_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "sample_id" not in (reader.fieldnames or []):
            raise ValueError("Execution manifest has no sample_id column")
        rows = list(reader)
    ids = [row["sample_id"].strip() for row in rows]
    if not ids or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Execution manifest has empty or duplicate sample IDs")
    return ids


def prepare_execution(
    *,
    decision_path: Path,
    expected_decision_sha256: str,
    full_manifest: Path,
    expected_full_manifest_sha256: str,
    full_plan: Path,
    expected_full_plan_sha256: str,
    fallback_manifest: Path,
    expected_fallback_manifest_sha256: str,
    fallback_plan: Path,
    expected_fallback_plan_sha256: str,
    output_root: Path,
    allowed_write_root: Path,
    shards: int = 4,
) -> dict[str, object]:
    decision_hash = require_sha256(
        decision_path, expected_decision_sha256, "resource decision"
    )
    decision = load_json_object(decision_path, "resource decision")
    if (
        decision.get("schema_version") != DECISION_SCHEMA_VERSION
        or decision.get("status") != "PASS"
        or decision.get("choice") not in {"full", "fallback"}
        or decision.get("shards") != shards
        or decision.get("concurrent_gpus") != 2
    ):
        raise ValueError("Resource decision is not an executable PASS")
    if decision["choice"] == "full":
        source_manifest = full_manifest
        expected_manifest_hash = expected_full_manifest_sha256
        source_plan = full_plan
        expected_plan_hash = expected_full_plan_sha256
        expected_rows = 833
    else:
        source_manifest = fallback_manifest
        expected_manifest_hash = expected_fallback_manifest_sha256
        source_plan = fallback_plan
        expected_plan_hash = expected_fallback_plan_sha256
        expected_rows = 176
    if decision.get("selected_rows") != expected_rows:
        raise ValueError("Resource decision selected-row count changed")
    manifest_hash = require_sha256(
        source_manifest, expected_manifest_hash, "selected source manifest"
    )
    plan, plan_hash = load_condition_plan(source_plan, expected_plan_hash)
    ids = _manifest_ids(source_manifest)
    if len(ids) != expected_rows or set(ids) != set(plan):
        raise ValueError("Selected manifest and condition plan disagree")

    output_root = resolve_under(
        allowed_write_root, output_root, "execution-spec root"
    )
    if output_root.exists():
        raise FileExistsError(f"Refusing to reuse execution root: {output_root}")
    output_root.mkdir(parents=True)
    manifest_output = output_root / "selected_manifest.csv"
    plan_output = output_root / "condition_plan.csv"
    shutil.copyfile(source_manifest, manifest_output)
    shutil.copyfile(source_plan, plan_output)
    if file_sha256(manifest_output) != manifest_hash:
        raise ValueError("Selected manifest copy changed bytes")
    if file_sha256(plan_output) != plan_hash:
        raise ValueError("Condition-plan copy changed bytes")

    shard_entries: list[dict[str, object]] = []
    assigned: list[str] = []
    for shard_id in range(shards):
        shard_ids = ids[shard_id::shards]
        if not shard_ids:
            raise ValueError("Execution produced an empty shard")
        selection = output_root / f"selection_{shard_id}.txt"
        selection.write_text(
            "".join(f"{sample_id}\n" for sample_id in shard_ids),
            encoding="utf-8",
            newline="\n",
        )
        selection_hash = file_sha256(selection)
        assigned.extend(shard_ids)
        shard_entries.append(
            {
                "shard_id": shard_id,
                "sample_count": len(shard_ids),
                "condition_sample_count": len(shard_ids) * len(CONDITIONS),
                "selection_path": str(selection.resolve()),
                "selection_sha256": selection_hash,
            }
        )
    if len(assigned) != len(ids) or set(assigned) != set(ids):
        raise ValueError("Four-shard assignment is not an exact partition")

    spec: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "choice": decision["choice"],
        "resource_decision_sha256": decision_hash,
        "manifest_path": str(manifest_output.resolve()),
        "manifest_sha256": manifest_hash,
        "condition_plan_path": str(plan_output.resolve()),
        "condition_plan_sha256": plan_hash,
        "sample_count": len(ids),
        "condition_count": len(CONDITIONS),
        "condition_sample_count": len(ids) * len(CONDITIONS),
        "shard_count": shards,
        "concurrent_gpu_cap": 2,
        "shards": shard_entries,
        "analysis_contract": {
            "full_choice_primary": (
                "pre-output 409-row transform-valid benchmark-envelope subset"
            ),
            "full_choice_sensitivity": "all 833 generated rows",
            "fallback_activation": (
                "permitted only because the measured 833 projection exceeded "
                "the frozen 28-hour G1 inference budget"
            ),
        },
    }
    spec_hash = write_json_exclusive(
        output_root / "execution_spec.json", spec, allowed_write_root
    )
    spec["execution_spec_sha256"] = spec_hash
    return spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--expected-decision-sha256", required=True)
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--expected-full-manifest-sha256", required=True)
    parser.add_argument("--full-plan", type=Path, required=True)
    parser.add_argument("--expected-full-plan-sha256", required=True)
    parser.add_argument("--fallback-manifest", type=Path, required=True)
    parser.add_argument("--expected-fallback-manifest-sha256", required=True)
    parser.add_argument("--fallback-plan", type=Path, required=True)
    parser.add_argument("--expected-fallback-plan-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=4)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = prepare_execution(
        decision_path=args.decision,
        expected_decision_sha256=args.expected_decision_sha256,
        full_manifest=args.full_manifest,
        expected_full_manifest_sha256=args.expected_full_manifest_sha256,
        full_plan=args.full_plan,
        expected_full_plan_sha256=args.expected_full_plan_sha256,
        fallback_manifest=args.fallback_manifest,
        expected_fallback_manifest_sha256=args.expected_fallback_manifest_sha256,
        fallback_plan=args.fallback_plan,
        expected_fallback_plan_sha256=args.expected_fallback_plan_sha256,
        output_root=args.output_root,
        allowed_write_root=args.allowed_write_root,
        shards=args.shards,
    )
    print(result["execution_spec_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
