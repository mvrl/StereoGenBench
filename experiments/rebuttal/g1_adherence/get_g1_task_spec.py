#!/usr/bin/env python3
"""Print the hash-bound selection for one G1 array task."""

from __future__ import annotations

import argparse
from pathlib import Path

from g1_utils import load_json_object, require_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-spec", type=Path, required=True)
    parser.add_argument("--expected-execution-spec-sha256", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    spec_hash = require_sha256(
        args.execution_spec,
        args.expected_execution_spec_sha256,
        "execution spec",
    )
    spec = load_json_object(args.execution_spec, "execution spec")
    if (
        spec.get("schema_version") != "stereogenbench-g1-execution-spec-v1"
        or spec.get("status") != "PASS"
        or spec.get("shard_count") != 4
    ):
        raise ValueError("Execution spec is not PASS")
    if args.task_id < 0 or args.task_id >= 4:
        raise ValueError("G1 task ID must be in [0,3]")
    shards = spec.get("shards")
    if not isinstance(shards, list) or len(shards) != 4:
        raise ValueError("Execution spec has malformed shards")
    shard = shards[args.task_id]
    if not isinstance(shard, dict) or shard.get("shard_id") != args.task_id:
        raise ValueError("Execution spec shard identity mismatch")
    values = (
        spec_hash,
        spec["choice"],
        spec["manifest_path"],
        spec["manifest_sha256"],
        spec["condition_plan_path"],
        spec["condition_plan_sha256"],
        shard["selection_path"],
        shard["selection_sha256"],
        str(shard["sample_count"]),
    )
    for value in values:
        print(value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

