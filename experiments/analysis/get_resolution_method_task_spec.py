#!/usr/bin/env python3
"""Validate and print one EXP-RES-METHOD-01 array task specification."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from prepare_resolution_method_execution import (
    EXPERIMENT_ID,
    SCHEMA_VERSION,
    derive_sample_seed,
    file_sha256,
    require_hash,
    require_within,
)


def _selection_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not values or len(values) != len(set(values)):
        raise ValueError("selection is empty or duplicated")
    return values


def load_task(
    *,
    plan_path: Path,
    expected_plan_sha256: str,
    phase: str,
    task_id: int,
    run_root: Path,
    allowed_write_root: Path,
) -> dict[str, object]:
    allowed = allowed_write_root.resolve()
    run = require_within(run_root, allowed, "run root")
    plan_path = require_within(plan_path, run, "execution plan")
    plan_hash = require_hash(plan_path, expected_plan_sha256, "execution plan")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("execution-plan schema mismatch")
    if plan.get("status") != "READY":
        raise ValueError("execution plan is not READY")
    if plan.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("execution plan experiment mismatch")
    phases = plan.get("phases")
    if phase not in {"smoke", "full"} or not isinstance(phases, dict):
        raise ValueError("invalid phase")
    phase_payload = phases.get(phase)
    if not isinstance(phase_payload, dict):
        raise ValueError("phase is missing")
    tasks = phase_payload.get("tasks")
    if not isinstance(tasks, list) or task_id < 0 or task_id >= len(tasks):
        raise KeyError(f"unexpected {phase} task ID: {task_id}")
    task = tasks[task_id]
    if not isinstance(task, dict) or int(task.get("task_id", -1)) != task_id:
        raise ValueError("task ledger is malformed")
    selection = require_within(
        Path(str(task["selection_file"])), run, "selection"
    )
    seed_map = require_within(Path(str(task["seed_map"])), run, "seed map")
    selection_hash = require_hash(
        selection, str(task["selection_sha256"]), "selection"
    )
    seed_map_hash = require_hash(
        seed_map, str(task["seed_map_sha256"]), "seed map"
    )
    selected = _selection_ids(selection)
    if len(selected) != int(task["sample_count"]):
        raise ValueError("selection count mismatch")
    with seed_map.open("r", encoding="utf-8-sig", newline="") as stream:
        seed_rows = list(csv.DictReader(stream))
    if [row.get("sample_id", "").strip() for row in seed_rows] != selected:
        raise ValueError("seed-map sample order mismatch")
    base_seed = int(task["base_seed"])
    expected_seeds = [
        derive_sample_seed(EXPERIMENT_ID, base_seed, sample_id)
        for sample_id in selected
    ]
    observed_seeds = [int(row["seed"]) for row in seed_rows]
    if observed_seeds != expected_seeds:
        raise ValueError("seed map violates the frozen SHA-256 derivation")
    inputs = plan.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("plan inputs are missing")
    prepared_root = require_within(
        Path(str(inputs["prepared_root"])), allowed, "prepared root"
    )
    scoring_manifest = require_within(
        Path(str(phase_payload["scoring_manifest"])),
        allowed,
        "scoring manifest",
    )
    scoring_manifest_hash = require_hash(
        scoring_manifest,
        str(phase_payload["scoring_manifest_sha256"]),
        "scoring manifest",
    )
    dataset_path_map = require_within(
        Path(str(inputs["dataset_path_map"])), allowed, "dataset path map"
    )
    dataset_path_map_hash = require_hash(
        dataset_path_map,
        str(inputs["dataset_path_map_sha256"]),
        "dataset path map",
    )
    geometry = require_within(
        Path(str(inputs["geometry_contract"])), allowed, "geometry contract"
    )
    require_hash(
        geometry,
        str(inputs["geometry_contract_sha256"]),
        "geometry contract",
    )
    runners = inputs.get("runners")
    if not isinstance(runners, dict):
        raise ValueError("runner ledger is missing")
    gen_runner = require_within(
        Path(str(runners["GenStereo"]["path"])), allowed, "GenStereo runner"
    )
    zero_runner = require_within(
        Path(str(runners["ZeroStereo"]["path"])), allowed, "ZeroStereo runner"
    )
    zero_launcher = require_within(
        Path(str(runners["ZeroStereo"]["launcher_path"])),
        allowed,
        "ZeroStereo launcher",
    )
    gen_runner_hash = require_hash(
        gen_runner, str(runners["GenStereo"]["sha256"]), "GenStereo runner"
    )
    zero_runner_hash = require_hash(
        zero_runner, str(runners["ZeroStereo"]["sha256"]), "ZeroStereo runner"
    )
    zero_launcher_hash = require_hash(
        zero_launcher,
        str(runners["ZeroStereo"]["launcher_sha256"]),
        "ZeroStereo launcher",
    )
    return {
        **task,
        "phase": phase,
        "selection_file": str(selection),
        "selection_sha256": selection_hash,
        "seed_map": str(seed_map),
        "seed_map_sha256": seed_map_hash,
        "prepared_root": str(prepared_root),
        "scoring_manifest": str(scoring_manifest),
        "scoring_manifest_sha256": scoring_manifest_hash,
        "dataset_path_map": str(dataset_path_map),
        "dataset_path_map_sha256": dataset_path_map_hash,
        "geometry_contract": str(geometry),
        "geometry_contract_sha256": str(
            inputs["geometry_contract_sha256"]
        ),
        "plan_sha256": plan_hash,
        "genstereo_runner": str(gen_runner),
        "genstereo_runner_sha256": gen_runner_hash,
        "zerostereo_runner": str(zero_runner),
        "zerostereo_runner_sha256": zero_runner_hash,
        "zerostereo_launcher": str(zero_launcher),
        "zerostereo_launcher_sha256": zero_launcher_hash,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    task = load_task(
        plan_path=args.plan,
        expected_plan_sha256=args.expected_plan_sha256,
        phase=args.phase,
        task_id=args.task_id,
        run_root=args.run_root,
        allowed_write_root=args.allowed_write_root,
    )
    for key in (
        "method",
        "variant",
        "base_seed",
        "shard_index",
        "sample_count",
        "selection_file",
        "selection_sha256",
        "seed_map",
        "seed_map_sha256",
        "prepared_root",
        "scoring_manifest",
        "scoring_manifest_sha256",
        "dataset_path_map",
        "dataset_path_map_sha256",
        "geometry_contract",
        "geometry_contract_sha256",
        "plan_sha256",
        "genstereo_runner",
        "genstereo_runner_sha256",
        "zerostereo_runner",
        "zerostereo_runner_sha256",
        "zerostereo_launcher",
        "zerostereo_launcher_sha256",
    ):
        value = str(task[key])
        if "\n" in value or "\r" in value:
            raise ValueError("task specification contains an unsafe newline")
        print(value)


if __name__ == "__main__":
    main()
