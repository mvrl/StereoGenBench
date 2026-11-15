#!/usr/bin/env python3
"""Create an accounting-complete marker for one immutable G1 task attempt."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from g1_utils import (
    CONDITIONS,
    CONDITION_SET,
    file_sha256,
    load_json_object,
    load_unique_ids,
    require_sha256,
    resolve_under,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-g1-task-complete-v1"
RUN_SCHEMA_VERSION = "stereogenbench-stereospace-g1-run-v1"
FAILURE_FIELDS = {"condition", "sample_id", "stage", "error_type", "error"}


def _relative_pair(path: Path, root: Path, suffix: str) -> tuple[str, str]:
    relative = path.relative_to(root)
    if len(relative.parts) != 2 or relative.suffix != suffix:
        raise ValueError(f"Unexpected attempt artifact path: {relative}")
    condition = relative.parts[0]
    sample_id = relative.stem
    if condition not in CONDITION_SET or not sample_id:
        raise ValueError(f"Unexpected attempt artifact identity: {relative}")
    return condition, sample_id


def inspect_attempt(
    *,
    attempt_root: Path,
    selection_file: Path,
    run_status_path: Path,
    expected_run_status_sha256: str,
    require_zero_failures: bool,
) -> dict[str, object]:
    selected = load_unique_ids(selection_file)
    expected_pairs = {
        (condition, sample_id)
        for sample_id in selected
        for condition in CONDITIONS
    }
    selection_hash = file_sha256(selection_file)
    status_hash = require_sha256(
        run_status_path, expected_run_status_sha256, "run status"
    )
    status = load_json_object(run_status_path, "run status")
    if status.get("schema_version") != RUN_SCHEMA_VERSION:
        raise ValueError("Unexpected G1 run-status schema")
    if status.get("status") != "ACCOUNTED":
        raise ValueError("G1 run status is not ACCOUNTED")
    if status.get("selection_sha256") != selection_hash:
        raise ValueError("Run status is bound to a different selection")
    if status.get("expected_condition_sample_count") != len(expected_pairs):
        raise ValueError("Run status expected count changed")

    failure_path = attempt_root / "failures.csv"
    expected_failure_hash = status.get("failure_csv_sha256")
    if not isinstance(expected_failure_hash, str):
        raise ValueError("Run status is missing failure-ledger hash")
    failure_hash = require_sha256(
        failure_path, expected_failure_hash, "attempt failure ledger"
    )
    with failure_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = FAILURE_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Failure ledger is missing columns: {sorted(missing)}")
        failure_rows = list(reader)
    failure_pairs: set[tuple[str, str]] = set()
    for row in failure_rows:
        pair = (row["condition"].strip(), row["sample_id"].strip())
        if (
            pair not in expected_pairs
            or pair in failure_pairs
            or not row["stage"].strip()
            or not row["error_type"].strip()
            or not row["error"].strip()
        ):
            raise ValueError(f"Malformed or duplicate failure row: {pair}")
        failure_pairs.add(pair)
    if require_zero_failures and failure_pairs:
        raise ValueError("Smoke task has one or more condition failures")

    prediction_root = attempt_root / "predictions"
    provenance_root = attempt_root / "provenance"
    prediction_paths = sorted(prediction_root.rglob("*.png"))
    provenance_paths = sorted(provenance_root.rglob("*.json"))
    predictions = {
        _relative_pair(path, prediction_root, ".png"): path
        for path in prediction_paths
    }
    provenances = {
        _relative_pair(path, provenance_root, ".json"): path
        for path in provenance_paths
    }
    if len(predictions) != len(prediction_paths) or len(provenances) != len(
        provenance_paths
    ):
        raise ValueError("Duplicate condition/sample artifacts")
    if set(predictions) != set(provenances):
        raise ValueError("Prediction/provenance key sets differ")
    success_pairs = set(predictions)
    if success_pairs & failure_pairs:
        raise ValueError("A condition/sample appears as both success and failure")
    if success_pairs | failure_pairs != expected_pairs:
        raise ValueError("Attempt does not exactly account for the selection")

    inventory_lines: list[str] = []
    initial_states: dict[str, set[tuple[object, object, object]]] = {}
    for condition, sample_id in sorted(success_pairs):
        prediction = predictions[(condition, sample_id)]
        provenance = provenances[(condition, sample_id)]
        prediction_hash = file_sha256(prediction)
        provenance_hash = file_sha256(provenance)
        value = load_json_object(provenance, "condition provenance")
        if (
            value.get("schema_version") != RUN_SCHEMA_VERSION
            or value.get("condition") != condition
            or value.get("sample_id") != sample_id
            or value.get("prediction_sha256") != prediction_hash
            or value.get("condition_plan_sha256")
            != status.get("condition_plan_sha256")
            or value.get("perturbation_config_sha256")
            != status.get("perturbation_config_sha256")
            or value.get("selection_sha256") != selection_hash
            or value.get("asset_lock_sha256") != status.get("asset_lock_sha256")
            or value.get("asset_verification_sha256")
            != status.get("asset_verification_sha256")
        ):
            raise ValueError(
                f"Condition provenance contract failed: {condition}/{sample_id}"
            )
        initial_state = (
            value.get("sample_seed"),
            value.get("init_latents_sha256"),
            value.get("init_noise_sha256"),
        )
        if (
            isinstance(initial_state[0], bool)
            or not isinstance(initial_state[0], int)
            or any(
                not isinstance(item, str) or len(item) != 64
                for item in initial_state[1:]
            )
        ):
            raise ValueError(
                f"Initial-state provenance is malformed: {condition}/{sample_id}"
            )
        initial_states.setdefault(sample_id, set()).add(initial_state)
        inventory_lines.append(
            f"S\t{condition}\t{sample_id}\t{prediction_hash}\t{provenance_hash}\n"
        )
    for condition, sample_id in sorted(failure_pairs):
        inventory_lines.append(f"F\t{condition}\t{sample_id}\n")
    inventory_hash = hashlib.sha256(
        "".join(inventory_lines).encode("utf-8")
    ).hexdigest()
    if len(success_pairs) != status.get("successful_condition_sample_count"):
        raise ValueError("Run-status success count disagrees with artifacts")
    if len(failure_pairs) != status.get("failed_condition_sample_count"):
        raise ValueError("Run-status failure count disagrees with ledger")
    for sample_id, values in initial_states.items():
        if len(values) != 1:
            raise ValueError(
                f"Successful conditions did not share one initial state: {sample_id}"
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "accounting_complete": True,
        "require_zero_failures": require_zero_failures,
        "attempt_root": str(attempt_root.resolve()),
        "selection_sha256": selection_hash,
        "run_status_sha256": status_hash,
        "failure_csv_sha256": failure_hash,
        "inventory_sha256": inventory_hash,
        "condition_plan_sha256": status["condition_plan_sha256"],
        "perturbation_config_sha256": status["perturbation_config_sha256"],
        "preparation_summary_sha256": status["preparation_summary_sha256"],
        "asset_lock_sha256": status["asset_lock_sha256"],
        "asset_verification_sha256": status["asset_verification_sha256"],
        "sample_count": len(selected),
        "expected_condition_sample_count": len(expected_pairs),
        "successful_condition_sample_count": len(success_pairs),
        "failed_condition_sample_count": len(failure_pairs),
        "smoke_repeat_check_requested": status.get(
            "smoke_repeat_check_requested"
        ),
        "smoke_repeat_pass": status.get("smoke_repeat_pass"),
        "mean_prediction_seconds": status.get("mean_prediction_seconds"),
        "max_prediction_seconds": status.get("max_prediction_seconds"),
        "model_load_seconds": status.get("model_load_seconds"),
        "peak_cuda_bytes": status.get("peak_cuda_bytes"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-root", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--run-status", type=Path, required=True)
    parser.add_argument("--expected-run-status-sha256", required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-zero-failures", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    attempt_root = resolve_under(
        args.allowed_write_root, args.attempt_root, "attempt root"
    )
    marker = inspect_attempt(
        attempt_root=attempt_root,
        selection_file=args.selection_file,
        run_status_path=args.run_status,
        expected_run_status_sha256=args.expected_run_status_sha256,
        require_zero_failures=args.require_zero_failures,
    )
    marker_hash = write_json_exclusive(
        args.output, marker, args.allowed_write_root
    )
    print(marker_hash)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
