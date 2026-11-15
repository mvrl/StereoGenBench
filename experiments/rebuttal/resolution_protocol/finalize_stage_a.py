#!/usr/bin/env python3
"""Create an exclusive completion record for the scorer-grid Stage A run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


METHODS = ("GenStereo", "ZeroStereo")
GRIDS = {
    "scorer_416x240": (416, 240),
    "scorer_624x360": (624, 360),
    "scorer_832x480": (832, 480),
}
RAW_FIELDS = {
    "method",
    "variant",
    "sample_id",
    "pair_id",
    "scene_label",
    "frame_index",
    "baseline_cm",
    "baseline_bin_cm",
    "prediction_root",
    "prediction_relpath",
    "prediction_sha256",
    "prediction_native_width",
    "prediction_native_height",
    "target_rgb_relpath",
    "target_rgb_sha256",
    "target_native_width",
    "target_native_height",
    "score_width",
    "score_height",
    "psnr",
    "ssim",
}
FAILURE_FIELDS = {
    "method",
    "variant",
    "sample_id",
    "stage",
    "error_type",
    "error",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path, label: str) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def load_manifest_ids(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "sample_id" not in set(reader.fieldnames or []):
            raise ValueError("manifest is missing sample_id")
        sample_ids = []
        for row in reader:
            sample_id = row["sample_id"].strip()
            if not sample_id:
                raise ValueError("manifest contains an empty sample_id")
            sample_ids.append(sample_id)
    if len(sample_ids) != 833 or len(set(sample_ids)) != 833:
        raise ValueError("manifest must contain exactly 833 unique sample IDs")
    return set(sample_ids)


def validate_raw_csv(path: Path, sample_ids: set[str]) -> int:
    expected_keys = {
        (method, variant, sample_id)
        for method in METHODS
        for variant in GRIDS
        for sample_id in sample_ids
    }
    observed: set[tuple[str, str, str]] = set()
    prediction_binding: dict[tuple[str, str], tuple[str, str, str]] = {}
    target_binding: dict[str, tuple[str, str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != RAW_FIELDS:
            raise ValueError("Stage A raw CSV schema mismatch")
        for row_number, row in enumerate(reader, start=2):
            key = (
                row["method"].strip(),
                row["variant"].strip(),
                row["sample_id"].strip(),
            )
            if key not in expected_keys or key in observed:
                raise ValueError(
                    f"unexpected or duplicate Stage A key at row {row_number}"
                )
            observed.add(key)
            width, height = GRIDS[key[1]]
            if (
                int(row["score_width"]) != width
                or int(row["score_height"]) != height
            ):
                raise ValueError(f"score-grid mismatch at row {row_number}")
            for metric in ("psnr", "ssim"):
                if not math.isfinite(float(row[metric])):
                    raise ValueError(f"non-finite {metric} at row {row_number}")
            prediction_value = (
                row["prediction_sha256"].strip(),
                row["prediction_relpath"].strip(),
                f"{row['prediction_native_width']}x"
                f"{row['prediction_native_height']}",
            )
            prediction_key = (key[0], key[2])
            if (
                prediction_key in prediction_binding
                and prediction_binding[prediction_key] != prediction_value
            ):
                raise ValueError("prediction provenance changes across grids")
            prediction_binding[prediction_key] = prediction_value
            target_value = (
                row["target_rgb_sha256"].strip(),
                row["target_rgb_relpath"].strip(),
                f"{row['target_native_width']}x{row['target_native_height']}",
            )
            if key[2] in target_binding and target_binding[key[2]] != target_value:
                raise ValueError("target provenance changes across grids")
            target_binding[key[2]] = target_value
    if observed != expected_keys:
        raise ValueError("Stage A raw CSV is not the exact Cartesian panel")
    return len(observed)


def validate_empty_failure_csv(path: Path) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != FAILURE_FIELDS:
            raise ValueError("failure-ledger schema mismatch")
        if any(True for _ in reader):
            raise ValueError("failure ledger is not empty")


def write_exclusive(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-csv", type=Path, required=True)
    parser.add_argument("--failure-csv", type=Path, required=True)
    parser.add_argument("--scorer-summary", type=Path, required=True)
    parser.add_argument("--resolution-decision", type=Path, required=True)
    parser.add_argument("--resolution-config", type=Path, required=True)
    parser.add_argument("--pair-decision", type=Path, action="append", required=True)
    parser.add_argument("--pair-config", type=Path, action="append", required=True)
    parser.add_argument("--execution-contract", type=Path, required=True)
    parser.add_argument("--expected-execution-contract-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    required = [
        args.raw_csv,
        args.manifest,
        args.failure_csv,
        args.scorer_summary,
        args.resolution_decision,
        args.resolution_config,
        args.execution_contract,
        *args.pair_decision,
        *args.pair_config,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    contract_hash = sha256_file(args.execution_contract)
    if contract_hash != args.expected_execution_contract_sha256.lower():
        raise ValueError("execution-contract SHA-256 mismatch")
    scorer = load_object(args.scorer_summary, "scorer summary")
    decision = load_object(args.resolution_decision, "resolution decision")
    pair_values = [
        load_object(path, f"pair decision {index}")
        for index, path in enumerate(args.pair_decision)
    ]
    manifest_hash = sha256_file(args.manifest)
    sample_ids = load_manifest_ids(args.manifest)
    raw_count = validate_raw_csv(args.raw_csv, sample_ids)
    validate_empty_failure_csv(args.failure_csv)
    failure_count = 0
    raw_hash = sha256_file(args.raw_csv)
    failure_hash = sha256_file(args.failure_csv)
    expected_cells = {
        (method, variant) for method in METHODS for variant in GRIDS
    }
    cells = scorer.get("cell_accounting")
    observed_cells = set()
    if not isinstance(cells, list) or len(cells) != len(expected_cells):
        raise ValueError("scorer summary cell accounting is incomplete")
    for cell in cells:
        if not isinstance(cell, dict):
            raise ValueError("scorer cell is not an object")
        key = (cell.get("method"), cell.get("variant"))
        if key not in expected_cells or key in observed_cells:
            raise ValueError("unexpected or duplicate scorer-summary cell")
        observed_cells.add(key)
        if (
            cell.get("expected") != 833
            or cell.get("success") != 833
            or cell.get("failure") != 0
            or cell.get("accounting_complete") is not True
        ):
            raise ValueError("incomplete scorer-summary cell")
    expected_grid_records = {
        (variant, width, height)
        for variant, (width, height) in GRIDS.items()
    }
    actual_grid_records = {
        (item.get("variant"), item.get("width"), item.get("height"))
        for item in scorer.get("grids", [])
        if isinstance(item, dict)
    }
    if (
        scorer.get("schema_version") != "stereogenbench-scorer-grid-raw-v1"
        or scorer.get("status") != "complete"
        or scorer.get("controlled_axis") != "scoring_grid"
        or scorer.get("manifest_sha256") != manifest_hash
        or set(scorer.get("methods", [])) != set(METHODS)
        or set(scorer.get("metrics", [])) != {"psnr", "ssim"}
        or actual_grid_records != expected_grid_records
        or scorer.get("expected_sample_count") != 833
        or scorer.get("expected_row_count") != len(expected_cells) * 833
        or scorer.get("successful_row_count") != raw_count
        or scorer.get("failure_count") != 0
        or scorer.get("output_csv_sha256") != raw_hash
        or scorer.get("failure_csv_sha256") != failure_hash
        or observed_cells != expected_cells
    ):
        raise ValueError("scorer summary identity/accounting mismatch")
    if len(pair_values) != 6:
        raise ValueError("expected six grid-by-metric Pair decisions")
    if (
        decision.get("schema_version")
        != "stereogenbench-resolution-decision-v2"
        or decision.get("status") != "validated"
    ):
        raise ValueError("resolution decision is not validated")
    resolution_config_hash = sha256_file(args.resolution_config)
    resolution_inputs = decision.get("inputs", {})
    resolution_configuration = decision.get("configuration", {})
    resolution_denominator = decision.get("denominator_and_completeness", {})
    resolution_flags = decision.get("decision_flags", {})
    resolution_failure = resolution_inputs.get("failure_ledger", {})
    if (
        not isinstance(resolution_inputs, dict)
        or not isinstance(resolution_configuration, dict)
        or not isinstance(resolution_denominator, dict)
        or not isinstance(resolution_flags, dict)
        or not isinstance(resolution_failure, dict)
        or resolution_inputs.get("raw_metric_csv_sha256") != raw_hash
        or resolution_inputs.get("expected_manifest_sha256") != manifest_hash
        or resolution_inputs.get("config_json_sha256")
        != resolution_config_hash
        or resolution_failure.get("sha256") != failure_hash
        or resolution_configuration.get("experiment_id")
        != "EXP-RES-SCORER-01"
        or resolution_configuration.get("study_scope")
        != "evaluator_grid_only"
        or set(resolution_configuration.get("ranking_methods", []))
        != set(METHODS)
        or set(resolution_configuration.get("metrics", []))
        != {"psnr", "ssim"}
        or set(resolution_configuration.get("variants", {})) != set(GRIDS)
        or resolution_denominator.get("failure_ledger_record_count") != 0
        or resolution_denominator.get("failure_ledger_pass") is not True
        or resolution_denominator.get("completeness_pass") is not True
        or resolution_flags.get("evaluator_grid_only") is not True
        or resolution_flags.get("method_input_resolution_tested") is not False
        or resolution_flags.get("completeness_pass") is not True
    ):
        raise ValueError("resolution decision provenance/completeness mismatch")
    config_by_metric = {}
    expected_pair_config_fields = {
        "schema_version",
        "decision_rule_version",
        "metric",
        "higher_is_better",
        "method_a",
        "method_b",
        "bin_a",
        "bin_b",
        "minimum_coverage",
        "minimum_endpoint_scene_coverage",
        "minimum_slope_scene_coverage",
        "minimum_common_scenes",
        "slope_alternative",
        "bootstrap_iterations",
        "seed",
        "confidence_level",
        "allow_incomplete",
        "require_failure_ledgers",
        "require_identical_missing_sets",
        "require_no_extra_sample_ids",
        "direct_slope_bootstrap_seed_offset",
    }
    for path in args.pair_config:
        value = load_object(path, f"pair config {path.name}")
        metric = str(value.get("metric", ""))
        if metric in config_by_metric or metric not in {"psnr", "ssim"}:
            raise ValueError("pair configs must contain exact PSNR/SSIM identities")
        if (
            value.get("schema_version")
            != "stereogenbench-pair-decision-config-v1"
            or set(value) != expected_pair_config_fields
            or value.get("decision_rule_version") != "EXP-PAIR-01-v1"
            or value.get("metric") != metric
            or value.get("method_a") != "GenStereo"
            or value.get("method_b") != "ZeroStereo"
            or value.get("higher_is_better") is not True
            or value.get("allow_incomplete") is not False
            or value.get("require_failure_ledgers") is not True
            or value.get("require_identical_missing_sets") is not True
            or value.get("require_no_extra_sample_ids") is not True
            or value.get("minimum_coverage") != 1.0
            or value.get("minimum_endpoint_scene_coverage") != 1.0
            or value.get("minimum_slope_scene_coverage") != 1.0
            or value.get("minimum_common_scenes") != 281
            or value.get("bootstrap_iterations") != 5000
            or value.get("seed") != 20260728
            or value.get("confidence_level") != 0.95
            or value.get("slope_alternative") != "two-sided"
            or value.get("bin_a") != "[1,10)"
            or value.get("bin_b") != "[100,150]"
            or value.get("direct_slope_bootstrap_seed_offset") != 20000
        ):
            raise ValueError("pair config identity mismatch")
        config_by_metric[metric] = (path, sha256_file(path))
    if set(config_by_metric) != {"psnr", "ssim"}:
        raise ValueError("expected one PSNR and one SSIM pair config")

    expected_decisions = {
        f"{grid}.{metric}.json": (grid, metric)
        for grid in (
            "scorer_416x240",
            "scorer_624x360",
            "scorer_832x480",
        )
        for metric in ("psnr", "ssim")
    }
    observed_decisions = {}
    for path, value in zip(args.pair_decision, pair_values, strict=True):
        if path.name not in expected_decisions or path.name in observed_decisions:
            raise ValueError(f"unexpected or duplicate pair decision: {path.name}")
        grid, metric = expected_decisions[path.name]
        configuration = value.get("configuration", {})
        denominator = value.get("denominator_and_completeness", {})
        scene_coverage = value.get("scene_evidence_coverage", {})
        config_input = value.get("inputs", {}).get("decision_config", {})
        endpoint_coverage = (
            scene_coverage.get("endpoint", {})
            if isinstance(scene_coverage, dict)
            else {}
        )
        slope_coverage = (
            scene_coverage.get("slope", {})
            if isinstance(scene_coverage, dict)
            else {}
        )
        if (
            value.get("schema_version") != "stereogenbench-pair-decision-v2"
            or value.get("status") != "validated"
            or configuration.get("metric") != metric
            or configuration.get("method_a") != "GenStereo"
            or configuration.get("method_b") != "ZeroStereo"
            or configuration.get("frozen_decision_config_hash_verified")
            is not True
            or denominator.get("n_expected") != 833
            or denominator.get("n_common") != 833
            or denominator.get("n_success")
            != {"GenStereo": 833, "ZeroStereo": 833}
            or denominator.get("n_failure")
            != {"GenStereo": 0, "ZeroStereo": 0}
            or denominator.get("coverage_pass")
            != {"GenStereo": True, "ZeroStereo": True}
            or denominator.get("missing_sets_identical") is not True
            or denominator.get("no_extra_sample_ids") is not True
            or denominator.get("failure_ledger_pass") is not True
            or denominator.get("completeness_pass") is not True
            or endpoint_coverage.get("coverage_pass") is not True
            or endpoint_coverage.get("coverage") != 1.0
            or endpoint_coverage.get("n_actual")
            != endpoint_coverage.get("n_expected")
            or slope_coverage.get("coverage_pass") is not True
            or slope_coverage.get("coverage") != 1.0
            or slope_coverage.get("n_actual")
            != slope_coverage.get("n_expected")
            or config_input.get("sha256") != config_by_metric[metric][1]
            or config_input.get("frozen_sha256_verified") is not True
        ):
            raise ValueError(f"invalid pair decision: {grid}/{metric}")
        metric_csv = Path(
            str(value.get("inputs", {}).get("metric_csv", ""))
        ).resolve()
        analyzer_json = Path(
            str(value.get("inputs", {}).get("analyzer_json", ""))
        ).resolve()
        expected_manifest = Path(
            str(value.get("inputs", {}).get("expected_manifest", ""))
        ).resolve()
        ledgers = value.get("inputs", {}).get("failure_ledgers", {})
        if (
            not metric_csv.is_file()
            or metric_csv.name != "paired_metrics.csv"
            or metric_csv.parent.name != grid
            or value.get("inputs", {}).get("metric_csv_sha256")
            != sha256_file(metric_csv)
            or not analyzer_json.is_file()
            or value.get("inputs", {}).get("analyzer_json_sha256")
            != sha256_file(analyzer_json)
            or expected_manifest != args.manifest.resolve()
            or value.get("inputs", {}).get("expected_manifest_sha256")
            != manifest_hash
            or not isinstance(ledgers, dict)
            or set(ledgers) != set(METHODS)
        ):
            raise ValueError(f"pair decision grid binding mismatch: {path.name}")
        for method in METHODS:
            ledger = ledgers[method]
            ledger_path = Path(str(ledger.get("path", ""))).resolve()
            if (
                not ledger_path.is_file()
                or ledger.get("count") != 0
                or ledger.get("sha256") != sha256_file(ledger_path)
            ):
                raise ValueError(
                    f"pair failure-ledger mismatch: {grid}/{metric}/{method}"
                )
        observed_decisions[path.name] = value
    if set(observed_decisions) != set(expected_decisions):
        raise ValueError("pair decision set is incomplete")

    artifact_paths = [
        args.raw_csv,
        args.manifest,
        args.failure_csv,
        args.scorer_summary,
        args.resolution_decision,
        args.resolution_config,
        *args.pair_decision,
        *args.pair_config,
    ]
    completion = {
        "schema_version": "stereogenbench-resolution-scorer-completion-v1",
        "status": "COMPLETE",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-RES-SCORER-01",
        "scientific_scope": (
            "fixed-prediction scorer-grid sensitivity; does not test method "
            "input resolution"
        ),
        "raw_rows": raw_count,
        "failure_rows": failure_count,
        "methods": ["GenStereo", "ZeroStereo"],
        "variants": [
            "scorer_416x240",
            "scorer_624x360",
            "scorer_832x480",
        ],
        "metrics": ["psnr", "ssim"],
        "resolution_decision_status": decision.get("status"),
        "pair_decision_statuses": [value.get("status") for value in pair_values],
        "execution_contract": {
            "path": str(args.execution_contract.resolve()),
            "sha256": contract_hash,
        },
        "artifacts": [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
            }
            for path in artifact_paths
        ],
    }
    write_exclusive(args.output, completion)
    print(json.dumps(completion, sort_keys=True))


if __name__ == "__main__":
    main()
