#!/usr/bin/env python3
"""Write one bounded, no-overwrite terminal record for an incomplete tranche."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from all11_common import (
    ContractError,
    environment_snapshot,
    load_config,
    sha256_file,
    write_json_exclusive,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--failed-stage", choices=("merge", "finalize"), required=True
    )
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.exit_code == 0:
        raise ContractError("failure record requires a nonzero exit code")
    config = load_config(args.config, args.expected_config_sha256)
    allowed = Path(config["server"]["allowed_run_root"]).resolve()
    run_root = args.run_root.resolve()
    output = args.output.resolve()
    if (
        run_root == allowed
        or allowed not in run_root.parents
        or run_root not in output.parents
    ):
        raise ContractError("failure record path is outside the frozen run root")
    tasks_root = run_root / "10_scores" / "tasks"
    task_directories = (
        sorted(path for path in tasks_root.glob("task_*") if path.is_dir())
        if tasks_root.is_dir()
        else []
    )
    task_completions = [
        path / "TASK_COMPLETION.json"
        for path in task_directories
        if (path / "TASK_COMPLETION.json").is_file()
    ]
    payload = {
        "schema_version": "stereogenbench-resolution-all11-incomplete-v1",
        "status": "incomplete",
        "experiment_id": config["experiment_id"],
        "config_sha256": args.expected_config_sha256,
        "failed_stage": args.failed_stage,
        "exit_code": args.exit_code,
        "observed_task_directories": len(task_directories),
        "observed_task_completions": len(task_completions),
        "inventory_completion_present": (
            run_root / "00_prepare" / "INVENTORY_COMPLETION.json"
        ).is_file(),
        "merge_completion_present": (
            run_root / "20_merged" / "MERGE_COMPLETION.json"
        ).is_file(),
        "submission_journal_sha256": (
            sha256_file(run_root / "submission.tsv")
            if (run_root / "submission.tsv").is_file()
            else None
        ),
        "recorded_unix": time.time(),
        "environment": environment_snapshot(),
        "next_action": "preserve this run; repair in a new RUN_ROOT",
    }
    write_json_exclusive(args.output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
