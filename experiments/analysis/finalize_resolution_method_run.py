#!/usr/bin/env python3
"""Write the final technical-PASS and scientific-claim marker for Stage B."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from prepare_resolution_method_execution import file_sha256, require_hash


SCHEMA_VERSION = "stereogenbench-resolution-method-run-completion-v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--assembly-summary", type=Path, required=True)
    parser.add_argument("--expected-assembly-sha256", required=True)
    parser.add_argument("--ranking-decision", type=Path, required=True)
    parser.add_argument("--expected-ranking-decision-sha256", required=True)
    parser.add_argument("--joint-decision", type=Path, required=True)
    parser.add_argument("--expected-joint-decision-sha256", required=True)
    parser.add_argument("--seeded-decision", type=Path, required=True)
    parser.add_argument("--expected-seeded-decision-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    plan_sha = require_hash(
        args.plan, args.expected_plan_sha256, "execution plan"
    )
    assembly_sha = require_hash(
        args.assembly_summary,
        args.expected_assembly_sha256,
        "assembly summary",
    )
    ranking_sha = require_hash(
        args.ranking_decision,
        args.expected_ranking_decision_sha256,
        "ranking decision",
    )
    joint_sha = require_hash(
        args.joint_decision,
        args.expected_joint_decision_sha256,
        "joint decision",
    )
    seeded_sha = require_hash(
        args.seeded_decision,
        args.expected_seeded_decision_sha256,
        "seeded decision",
    )
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    assembly = json.loads(args.assembly_summary.read_text(encoding="utf-8"))
    ranking = json.loads(args.ranking_decision.read_text(encoding="utf-8"))
    joint = json.loads(args.joint_decision.read_text(encoding="utf-8"))
    seeded = json.loads(args.seeded_decision.read_text(encoding="utf-8"))
    if plan.get("status") != "READY":
        raise ValueError("execution plan is not READY")
    if assembly.get("status") != "complete":
        raise ValueError("metric assembly is not complete")
    accounting = assembly.get("accounting", {})
    expected_accounting = {
        "manifest_rows": 833,
        "cells": 4,
        "seeded_cells": 12,
        "seeded_rows": 9996,
        "raw_rows": 3332,
        "failures": 0,
    }
    if any(accounting.get(key) != value for key, value in expected_accounting.items()):
        raise ValueError("metric assembly accounting is incomplete")
    if ranking.get("status") != "validated":
        raise ValueError("ranking decision is not validated")
    if joint.get("status") != "validated":
        raise ValueError("joint decision is not validated")
    if joint.get("inputs", {}).get("general_resolution_decision_sha256") != ranking_sha:
        raise ValueError("joint decision is not bound to ranking decision")
    if (
        seeded.get("schema_version")
        != "stereogenbench-seeded-resolution-equivalence-v1"
        or seeded.get("status") != "validated"
    ):
        raise ValueError("seeded decision is not validated")
    completeness = seeded.get("completeness", {})
    if (
        completeness.get("success_count") != 9996
        or completeness.get("failure_count") != 0
        or completeness.get("expected_count") != 9996
        or completeness.get("coverage_pass") is not True
        or completeness.get("failure_ledger_complete") is not True
    ):
        raise ValueError("seeded decision completeness gate failed")
    claim = seeded.get("claim")
    flags = seeded.get("decision_flags")
    if not isinstance(claim, dict) or not isinstance(flags, dict):
        raise ValueError("joint decision claim fields are missing")
    marker = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "technical_completion": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "accounting": expected_accounting,
        "scientific_claim": {
            "status": claim.get("status"),
            "method_score_equivalence_supported": claim.get(
                "method_score_equivalence_supported",
                flags.get("method_score_equivalence_supported"),
            ),
            "ranking_stability_supported": claim.get(
                "ranking_stability_supported",
                flags.get("cross_method_ranking_stability_supported"),
            ),
            "joint_supported": claim.get("joint_supported"),
            "boundary": claim.get("boundary"),
        },
        "inputs": {
            "plan": str(args.plan.resolve()),
            "plan_sha256": plan_sha,
            "assembly_summary": str(args.assembly_summary.resolve()),
            "assembly_summary_sha256": assembly_sha,
            "ranking_decision": str(args.ranking_decision.resolve()),
            "ranking_decision_sha256": ranking_sha,
            "joint_decision": str(args.joint_decision.resolve()),
            "joint_decision_sha256": joint_sha,
            "seeded_decision": str(args.seeded_decision.resolve()),
            "seeded_decision_sha256": seeded_sha,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps(marker, sort_keys=True))


if __name__ == "__main__":
    main()
