#!/usr/bin/env python3
"""Run primary/sensitivity validators and write the final G1 completion marker."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from validate_g1_adherence import validate_g1_adherence

from g1_utils import (
    CONDITIONS,
    file_sha256,
    load_json_object,
    require_sha256,
    resolve_under,
    write_csv_exclusive,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-g1-final-completion-v1"
METRIC_FIELDS = [
    "condition",
    "sample_id",
    "scene_label",
    "psnr",
    "ssim",
    "prediction_sha256",
    "target_sha256",
]
FAILURE_FIELDS = ["condition", "sample_id", "stage", "error_type", "error"]


def _manifest_ids(path: Path) -> tuple[list[str], set[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "sample_id" not in (reader.fieldnames or []):
            raise ValueError("Analysis manifest has no sample_id")
        rows = list(reader)
    ids = [row["sample_id"].strip() for row in rows]
    if not ids or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Analysis manifest has empty or duplicate IDs")
    return ids, set(ids)


def _read_rows(path: Path, fields: list[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        return [{field: row[field] for field in fields} for row in reader]


def _filter_panel(
    *,
    panel_ids: set[str],
    metric_rows: list[dict[str, str]],
    failure_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    metrics = [row for row in metric_rows if row["sample_id"] in panel_ids]
    failures = [row for row in failure_rows if row["sample_id"] in panel_ids]
    expected_pairs = {
        (condition, sample_id)
        for sample_id in panel_ids
        for condition in CONDITIONS
    }
    observed_metrics = {
        (row["condition"], row["sample_id"]) for row in metrics
    }
    observed_failures = {
        (row["condition"], row["sample_id"]) for row in failures
    }
    if (
        len(observed_metrics) != len(metrics)
        or len(observed_failures) != len(failures)
        or observed_metrics & observed_failures
        or observed_metrics | observed_failures != expected_pairs
    ):
        raise ValueError("Filtered panel is not exactly accounted")
    metrics.sort(key=lambda row: (row["condition"], row["sample_id"]))
    failures.sort(key=lambda row: (row["condition"], row["sample_id"]))
    return metrics, failures


def _validator_status_complete(value: dict[str, object]) -> bool:
    main = value.get("main_adherence_status")
    product = value.get("product_equivalence_status")
    specificity = value.get("bfx_specificity_status")
    return (
        main in {"VERIFIED_POSITIVE", "VALID_NEGATIVE"}
        and product in {"VERIFIED_POSITIVE", "VALID_NEGATIVE"}
        and specificity in {"VERIFIED_POSITIVE", "VALID_NEGATIVE"}
    )


def finalize(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    spec_hash = require_sha256(
        args.execution_spec,
        args.expected_execution_spec_sha256,
        "execution spec",
    )
    spec = load_json_object(args.execution_spec, "execution spec")
    if (
        spec.get("schema_version") != "stereogenbench-g1-execution-spec-v1"
        or spec.get("status") != "PASS"
        or spec.get("choice") not in {"full", "fallback"}
    ):
        raise ValueError("Execution spec is not a selected PASS")

    score_hash = require_sha256(
        args.score_summary,
        args.expected_score_summary_sha256,
        "score summary",
    )
    score = load_json_object(args.score_summary, "score summary")
    if (
        score.get("schema_version") != "stereogenbench-g1-score-v1"
        or score.get("status") != "PASS"
    ):
        raise ValueError("G1 score summary is not PASS")
    metric_input = args.score_root / "g1_metrics.csv"
    failure_input = args.score_root / "g1_failures.csv"
    metric_hash = require_sha256(
        metric_input, str(score.get("metric_csv_sha256")), "G1 metric CSV"
    )
    failure_hash = require_sha256(
        failure_input, str(score.get("failure_csv_sha256")), "G1 failure CSV"
    )
    config_hash = require_sha256(
        args.perturbation_config,
        args.expected_perturbation_config_sha256,
        "perturbation config",
    )

    if spec["choice"] == "full":
        primary_manifest = args.full_primary_manifest
        expected_primary_hash = args.expected_full_primary_manifest_sha256
        sensitivity_manifest = args.full_sensitivity_manifest
        expected_sensitivity_hash = args.expected_full_sensitivity_manifest_sha256
        primary_label = (
            "predeclared 409-row transform-valid benchmark-envelope panel "
            "(not an official StereoSpace training range)"
        )
        sensitivity_label = "all 833 generated rows"
    else:
        primary_manifest = args.fallback_primary_manifest
        expected_primary_hash = args.expected_fallback_primary_manifest_sha256
        sensitivity_manifest = args.fallback_sensitivity_manifest
        expected_sensitivity_hash = (
            args.expected_fallback_sensitivity_manifest_sha256
        )
        primary_label = (
            "predeclared fallback benchmark-envelope intersection "
            "(not an official StereoSpace training range)"
        )
        sensitivity_label = "frozen 176-row fallback sensitivity"

    primary_hash = require_sha256(
        primary_manifest, expected_primary_hash, "primary analysis manifest"
    )
    sensitivity_hash = require_sha256(
        sensitivity_manifest,
        expected_sensitivity_hash,
        "sensitivity analysis manifest",
    )
    _, primary_ids = _manifest_ids(primary_manifest)
    _, sensitivity_ids = _manifest_ids(sensitivity_manifest)
    if not primary_ids < sensitivity_ids:
        raise ValueError("Primary panel must be a strict sensitivity-panel subset")
    if len(sensitivity_ids) != spec.get("sample_count"):
        raise ValueError("Sensitivity panel does not equal executed scope")

    metric_rows = _read_rows(metric_input, METRIC_FIELDS)
    failure_rows = _read_rows(failure_input, FAILURE_FIELDS)
    primary_metrics, primary_failures = _filter_panel(
        panel_ids=primary_ids,
        metric_rows=metric_rows,
        failure_rows=failure_rows,
    )
    sensitivity_metrics, sensitivity_failures = _filter_panel(
        panel_ids=sensitivity_ids,
        metric_rows=metric_rows,
        failure_rows=failure_rows,
    )

    output_root = resolve_under(
        args.allowed_write_root, args.output_root, "finalizer output root"
    )
    if output_root.exists():
        raise FileExistsError(f"Refusing to reuse finalizer root: {output_root}")
    output_root.mkdir(parents=True)
    primary_metric_path = output_root / "primary_metrics.csv"
    primary_failure_path = output_root / "primary_failures.csv"
    sensitivity_metric_path = output_root / "sensitivity_metrics.csv"
    sensitivity_failure_path = output_root / "sensitivity_failures.csv"
    primary_metric_hash = write_csv_exclusive(
        primary_metric_path,
        METRIC_FIELDS,
        primary_metrics,
        args.allowed_write_root,
    )
    primary_failure_hash = write_csv_exclusive(
        primary_failure_path,
        FAILURE_FIELDS,
        primary_failures,
        args.allowed_write_root,
    )
    sensitivity_metric_hash = write_csv_exclusive(
        sensitivity_metric_path,
        METRIC_FIELDS,
        sensitivity_metrics,
        args.allowed_write_root,
    )
    sensitivity_failure_hash = write_csv_exclusive(
        sensitivity_failure_path,
        FAILURE_FIELDS,
        sensitivity_failures,
        args.allowed_write_root,
    )

    validator_common = {
        "metric": "psnr",
        "higher_is_better": True,
        "direction_agreement_threshold": 0.8,
        "multiplicity": "bonferroni",
        "equivalence_margin": 0.2,
        "minimum_coverage": 0.95,
        "minimum_common_scenes": 2,
        "family_alpha": 0.05,
        "bootstrap_iterations": args.bootstrap_iterations,
        "seed": 20260725,
        "expected_perturbation_config_sha256": config_hash,
    }
    primary_result = validate_g1_adherence(
        primary_manifest,
        primary_metric_path,
        args.perturbation_config,
        failure_csv_path=primary_failure_path,
        expected_manifest_sha256=primary_hash,
        expected_input_sha256=primary_metric_hash,
        expected_failure_sha256=primary_failure_hash,
        **validator_common,
    )
    sensitivity_result = validate_g1_adherence(
        sensitivity_manifest,
        sensitivity_metric_path,
        args.perturbation_config,
        failure_csv_path=sensitivity_failure_path,
        expected_manifest_sha256=sensitivity_hash,
        expected_input_sha256=sensitivity_metric_hash,
        expected_failure_sha256=sensitivity_failure_hash,
        **validator_common,
    )
    primary_result_hash = write_json_exclusive(
        output_root / "primary_validator.json",
        primary_result,
        args.allowed_write_root,
    )
    sensitivity_result_hash = write_json_exclusive(
        output_root / "sensitivity_validator.json",
        sensitivity_result,
        args.allowed_write_root,
    )
    structurally_complete = _validator_status_complete(
        primary_result
    ) and _validator_status_complete(sensitivity_result)
    completion: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if structurally_complete else "PARTIAL",
        "execution_choice": spec["choice"],
        "execution_spec_sha256": spec_hash,
        "score_summary_sha256": score_hash,
        "source_metric_csv_sha256": metric_hash,
        "source_failure_csv_sha256": failure_hash,
        "perturbation_config_sha256": config_hash,
        "implementation_thresholds": {
            "direction_agreement_threshold": 0.8,
            "product_matched_psnr_equivalence_margin_db": 0.2,
            "frozen_before_outputs": True,
            "author_approved": False,
            "claimability_until_author_acceptance": "diagnostic_only",
        },
        "endpoint_contract": {
            "confirmatory": "PSNR only",
            "descriptive": ["SSIM"],
            "multiple_confirmatory_metrics": False,
        },
        "primary": {
            "label": primary_label,
            "manifest_sha256": primary_hash,
            "sample_count": len(primary_ids),
            "validator_sha256": primary_result_hash,
            "main_adherence_status": primary_result["main_adherence_status"],
            "product_equivalence_status": primary_result[
                "product_equivalence_status"
            ],
            "bfx_specificity_status": primary_result["bfx_specificity_status"],
        },
        "sensitivity": {
            "label": sensitivity_label,
            "manifest_sha256": sensitivity_hash,
            "sample_count": len(sensitivity_ids),
            "validator_sha256": sensitivity_result_hash,
            "main_adherence_status": sensitivity_result[
                "main_adherence_status"
            ],
            "product_equivalence_status": sensitivity_result[
                "product_equivalence_status"
            ],
            "bfx_specificity_status": sensitivity_result[
                "bfx_specificity_status"
            ],
        },
        "claim_boundary": {
            "scope": "method-specific current-server StereoSpace case study",
            "submitted_lineage_reproduction": False,
            "g1_tier_generality": False,
            "product_matched_interpretation": (
                "secondary B-times-fx disparity-product diagnostic only; "
                "not a full Pluecker-camera invariant and not required for "
                "the main camera-metadata sensitivity/quality gate"
            ),
            "benchmark_envelope_interpretation": (
                "operational predeclared panel, not a claim about the "
                "official StereoSpace training distribution"
            ),
            "current_claimability": (
                "diagnostic until the author explicitly accepts the "
                "implementation-frozen thresholds; completion does not "
                "represent that approval"
            ),
            "main_effect_interpretation": (
                "camera-metadata sensitivity/quality on the tested panel; "
                "no broader geometric claim"
            ),
        },
    }
    completion_hash = write_json_exclusive(
        output_root / "FINAL_COMPLETION.json",
        completion,
        args.allowed_write_root,
    )
    completion["completion_sha256"] = completion_hash
    return completion, 0 if structurally_complete else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-spec", type=Path, required=True)
    parser.add_argument("--expected-execution-spec-sha256", required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--score-summary", type=Path, required=True)
    parser.add_argument("--expected-score-summary-sha256", required=True)
    parser.add_argument("--perturbation-config", type=Path, required=True)
    parser.add_argument("--expected-perturbation-config-sha256", required=True)
    parser.add_argument("--full-primary-manifest", type=Path, required=True)
    parser.add_argument("--expected-full-primary-manifest-sha256", required=True)
    parser.add_argument("--full-sensitivity-manifest", type=Path, required=True)
    parser.add_argument(
        "--expected-full-sensitivity-manifest-sha256", required=True
    )
    parser.add_argument("--fallback-primary-manifest", type=Path, required=True)
    parser.add_argument(
        "--expected-fallback-primary-manifest-sha256", required=True
    )
    parser.add_argument(
        "--fallback-sensitivity-manifest", type=Path, required=True
    )
    parser.add_argument(
        "--expected-fallback-sensitivity-manifest-sha256", required=True
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    return parser


def main() -> int:
    completion, exit_code = finalize(build_parser().parse_args())
    print(completion["completion_sha256"])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
