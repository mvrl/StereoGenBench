#!/usr/bin/env python3
"""Execute one scorer-array element in a fresh task-owned directory."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from all11_common import (
    ContractError,
    assert_new_directory,
    load_config,
    metric_validity_for_tier,
    require_sha256,
    validate_inventory_completion,
    write_json_exclusive,
)
from finalize_all11_task import validate_and_finalize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    parser.add_argument("--scores-dir", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    started = time.time()
    config = load_config(args.config, args.expected_config_sha256)
    evaluator = Path(config["server"]["evaluator"]["path"])
    require_sha256(
        evaluator,
        str(config["server"]["evaluator"]["sha256"]),
        "frozen evaluator",
    )
    _, tasks = validate_inventory_completion(
        config, args.expected_config_sha256, args.prepare_dir
    )
    if not 0 <= args.task_id < len(tasks):
        raise ContractError(f"task_id is out of range: {args.task_id}")
    task = tasks[args.task_id]
    task_dir = args.scores_dir / "tasks" / f"task_{args.task_id:06d}"
    assert_new_directory(
        task_dir, Path(config["server"]["allowed_run_root"])
    )
    task_dir.mkdir(parents=True, exist_ok=False)

    command = [
        str(config["server"]["python"]),
        str(evaluator),
        "--manifest",
        task["selected_manifest"],
        "--pred-root",
        task["prediction_root"],
        "--model-name",
        task["method"],
        "--variant",
        task["variant"],
        "--metric-validity",
        metric_validity_for_tier(task["tier"]),
        "--output-root",
        str((task_dir / "evaluator").resolve()),
        "--status-jsonl",
        str((task_dir / "status.jsonl").resolve()),
        "--source-view",
        "left",
        "--num-shards",
        task["num_shards"],
        "--shard-index",
        task["shard_index"],
        "--height",
        task["height"],
        "--width",
        task["width"],
        "--frame-stride",
        "1",
        "--border",
        "3",
        "--metrics",
        "psnr",
        "ssim",
        "--device",
        "cpu",
        "--fail-fast",
    ]
    command_record = {
        "schema_version": "stereogenbench-resolution-all11-command-v1",
        "task_id": args.task_id,
        "config_sha256": args.expected_config_sha256,
        "evaluator_sha256": config["server"]["evaluator"]["sha256"],
        "argv": command,
        "cwd": str(task_dir.resolve()),
        "started_unix": started,
    }
    write_json_exclusive(task_dir / "COMMAND.json", command_record)

    environment = os.environ.copy()
    cpu_threads = environment.get("SLURM_CPUS_PER_TASK", "4")
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[variable] = cpu_threads
    log_path = task_dir / "evaluator.log"
    with log_path.open("x", encoding="utf-8", newline="\n") as log_handle:
        completed = subprocess.run(
            command,
            cwd=task_dir,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    if completed.returncode != 0:
        raise ContractError(
            f"evaluator failed for task {args.task_id} with exit code "
            f"{completed.returncode}; see {log_path}"
        )
    return validate_and_finalize(
        config,
        args.expected_config_sha256,
        args.prepare_dir,
        task_dir,
        args.task_id,
        started,
    )


def main() -> int:
    args = parse_args()
    print(json.dumps(run(args), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
