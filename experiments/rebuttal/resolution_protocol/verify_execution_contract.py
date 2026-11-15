#!/usr/bin/env python3
"""Fail-closed verifier for the frozen resolution execution contract."""

from __future__ import annotations

import argparse
import os
import hashlib
import json
from pathlib import Path


CONTROL = Path(os.environ.get("STEREOGENBENCH_REBUTTAL_SNAPSHOT", "runs/rebuttal_snapshot"))

TEMPLATE_ROLES = {
    "RESOLUTION_PROTOCOL_PREREGISTRATION.md": "scientific_preregistration",
    "resolution_scorer_grid_plan.frozen.json": "scorer_grid_plan",
    "pair_decision_config.psnr.json": "pair_decision_config",
    "pair_decision_config.ssim.json": "pair_decision_config",
    "finalize_stage_a.py": "stage_finalizer",
    "finalize_policy_matrix.py": "stage_finalizer",
    "prepare_full_native512_rebind.py": "new_run_rebind",
    "runtime_environment_contract.py": "runtime_contract",
    "prepare_model_runtime_preflight.py": "model_runtime_preflight_builder",
    "verify_task_runtime_environment.py": "runtime_verifier",
    "stage_b_runtime_precheck.sh": "runtime_verifier",
    "verify_execution_contract.py": "execution_contract_verifier",
    "stage_a_scorer_grid_cpu.sbatch": "slurm_stage",
    "stage_a_policy_matrix_cpu.sbatch": "slurm_stage",
    "stage_b_smoke_gpu.sbatch": "slurm_stage",
    "stage_b_full_gpu.sbatch": "slurm_stage",
    "stage_b_postprocess_cpu.sbatch": "slurm_stage",
    "stage_b_smoke_guard_cpu.sbatch": "failure_safe_gate",
    "stage_final_gate_cpu.sbatch": "failure_safe_gate",
    "submit_all.sh": "submission_orchestrator",
}

ANALYSIS_ROLES = {
    "score_resolution_scorer_grid.py": "new_scorer",
    "prepare_scorer_grid_pair_inputs.py": "new_projection",
    "score_resolution_policy_matrix.py": "new_scorer",
    "analyze_resolution_policy_matrix.py": "new_analyzer",
    "analysis_core.py": "runtime_dependency",
    "dataset_path_map.py": "runtime_dependency",
    "score_frame_predictions.py": "runtime_dependency",
    "prepare_resolution_projection.py": "runtime_dependency",
    "analyze_resolution_ranking.py": "runtime_dependency",
    "validate_resolution_decision.py": "runtime_dependency",
    "analyze_paired_baseline.py": "runtime_dependency",
    "validate_pair_decision.py": "runtime_dependency",
    "prepare_resolution_method_execution.py": "runtime_dependency",
    "g0_geometry.py": "runtime_dependency",
    "resolution_seed.py": "runtime_dependency",
    "run_genstereo_g0.py": "runtime_dependency",
    "get_resolution_method_task_spec.py": "runtime_dependency",
    "capture_runtime_environment.py": "runtime_dependency",
    "run_genstereo_resolution_g0.py": "model_runner",
    "run_zerostereo_resolution_g0.py": "model_runner",
    "launch_zerostereo_resolution_g0.py": "model_runner",
    "build_dataset_path_map.py": "runtime_dependency",
    "mark_resolution_method_task_complete.py": "runtime_dependency",
    "collect_resolution_method_predictions.py": "runtime_dependency",
    "assemble_resolution_method_metrics.py": "runtime_dependency",
    "validate_method_score_equivalence.py": "runtime_dependency",
    "validate_seeded_resolution_equivalence.py": "runtime_dependency",
    "finalize_resolution_method_run.py": "runtime_dependency",
}

FIXED_ROLES = {
    (
        "server_run_templates/ACT_ASSET_20260726/model_asset_lock.json"
    ): "model_asset_lock",
    "results/server_ready/paired_baseline_all_frame40_manifest.csv": (
        "frozen_manifest"
    ),
    (
        "responses/closed_loop/experiments/contracts/EXP-RES-METHOD-01/"
        "resolution_method_plan.frozen.json"
    ): "fresh_inference_scientific_contract",
    (
        "responses/closed_loop/experiments/pending_runs/ACT-ASSET-01/"
        "20260726_041724_ET/01_asset_lock/dataset_path_map.json"
    ): "dataset_path_map",
    (
        "responses/closed_loop/experiments/pending_runs/ACT-ASSET-01/"
        "20260726_041724_ET/04_preflight/geometry/g0_geometry_contract.json"
    ): "geometry_contract",
    (
        "responses/closed_loop/experiments/pending_runs/ACT-ASSET-01/"
        "20260726_041724_ET/05_predictions/canonical/"
        "collection_summary.json"
    ): "frozen_prediction_collection",
    (
        "responses/closed_loop/experiments/pending_runs/EXP-RES-METHOD-01/"
        "20260727_033207_ET/01_execution/execution_plan.json"
    ): "source_execution_plan",
    (
        "responses/closed_loop/experiments/pending_runs/EXP-RES-METHOD-01/"
        "20260727_033207_ET/00_contract/"
        "resolution_method_gpu_task.recovery01.sh"
    ): "source_gpu_task",
    (
        "responses/closed_loop/experiments/pending_runs/EXP-RES-METHOD-01/"
        "20260727_033207_ET/00_contract/"
        "resolution_method_recovery01.frozen.json"
    ): "source_recovery_addendum",
    (
        "responses/closed_loop/experiments/pending_runs/EXP-RES-METHOD-01/"
        "20260727_033207_ET/00_contract/postprocess_cpu.recovery01.sbatch"
    ): "source_postprocessor",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--expected-contract-sha256", required=True)
    parser.add_argument("--expected-run-root", type=Path, required=True)
    args = parser.parse_args()

    contract = args.contract.resolve()
    actual_contract_hash = sha256_file(contract)
    if actual_contract_hash != args.expected_contract_sha256.lower():
        raise ValueError("execution-contract SHA-256 mismatch")
    value = json.loads(contract.read_text(encoding="utf-8"))
    if (
        value.get("schema_version")
        != "stereogenbench-resolution-protocol-execution-v1"
        or value.get("status") != "FROZEN_BEFORE_SUBMISSION"
        or value.get("experiment_id") != "EXP-RES-PROTOCOL-01"
        or int(value.get("max_gpu_concurrency", -1)) != 4
    ):
        raise ValueError("execution-contract identity mismatch")
    if Path(str(value.get("run_root", ""))).resolve() != (
        args.expected_run_root.resolve()
    ):
        raise ValueError("execution-contract run-root mismatch")
    gpu = value.get("gpu_chain")
    if (
        not isinstance(gpu, dict)
        or gpu.get("partition") != "general-gpu"
        or int(gpu.get("gpus_per_task", -1)) != 1
        or int(gpu.get("array_concurrency", -1)) != 2
        or int(gpu.get("total_experiment_gpu_cap", -1)) != 4
        or bool(gpu.get("automatic_requeue", True))
    ):
        raise ValueError("GPU chain violates the frozen four-card contract")

    records = value.get("files")
    if not isinstance(records, list) or not records:
        raise ValueError("execution contract has no file ledger")
    template_root = contract.parent
    analysis_root = CONTROL / "analysis" / "server_rebuttal"
    expected_roles: dict[Path, str] = {
        (template_root / name).resolve(): role
        for name, role in TEMPLATE_ROLES.items()
    }
    expected_roles.update(
        {
            (analysis_root / name).resolve(): role
            for name, role in ANALYSIS_ROLES.items()
        }
    )
    expected_roles.update(
        {
            (CONTROL / relative).resolve(): role
            for relative, role in FIXED_ROLES.items()
        }
    )
    expected_roles[
        (args.expected_run_root / "01_execution" / "execution_plan.json").resolve()
    ] = "rebound_execution_plan"
    expected_roles[
        (
            args.expected_run_root
            / "01_execution"
            / "model_runtime_preflight.json"
        ).resolve()
    ] = "model_runtime_preflight"
    if len(records) != len(expected_roles):
        raise ValueError(
            "execution-contract file count mismatch: "
            f"{len(records)} != {len(expected_roles)}"
        )
    seen: set[Path] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"files[{index}] is not an object")
        path = Path(str(record.get("path", ""))).resolve()
        expected = str(record.get("sha256", "")).lower()
        if path in seen:
            raise ValueError(f"duplicate contracted file: {path}")
        if path not in expected_roles:
            raise ValueError(f"unexpected contracted file: {path}")
        if record.get("role") != expected_roles[path]:
            raise ValueError(f"contracted file role mismatch: {path}")
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError(f"invalid SHA-256 for contracted file: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"contracted file SHA-256 mismatch: {path}")
        seen.add(path)
    missing = set(expected_roles) - seen
    if missing:
        raise ValueError(f"missing contracted files: {sorted(map(str, missing))}")
    asset_lock_path = (
        CONTROL
        / "server_run_templates"
        / "ACT_ASSET_20260726"
        / "model_asset_lock.json"
    ).resolve()
    preflight_path = (
        args.expected_run_root
        / "01_execution"
        / "model_runtime_preflight.json"
    ).resolve()
    asset_lock_hash = sha256_file(asset_lock_path)
    asset_lock = json.loads(asset_lock_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if (
        preflight.get("schema_version")
        != "stereogenbench-model-runtime-preflight-v1"
        or preflight.get("status") != "PASS"
        or preflight.get("checkpoint_file_count") != 21
        or preflight.get("verified_file_count") != 25
        or preflight.get("asset_lock", {}).get("path")
        != str(asset_lock_path)
        or preflight.get("asset_lock", {}).get("sha256") != asset_lock_hash
        or set(preflight.get("environments", {}))
        != {"GenStereo", "ZeroStereo"}
        or preflight.get("preflight_source_sha256")
        != sha256_file(
            template_root / "prepare_model_runtime_preflight.py"
        )
    ):
        raise ValueError("model-runtime preflight identity mismatch")
    verified_files = preflight.get("verified_files")
    if not isinstance(verified_files, list) or len(verified_files) != 25:
        raise ValueError("model-runtime verified-file ledger mismatch")
    verified_keys = set()
    for record in verified_files:
        if not isinstance(record, dict) or set(record) != {
            "method",
            "kind",
            "path",
            "sha256",
        }:
            raise ValueError("malformed model-runtime verified-file record")
        path = Path(str(record["path"])).resolve()
        key = (record["method"], record["kind"], path)
        expected = str(record["sha256"])
        if (
            key in verified_keys
            or record["method"] not in {"genstereo", "zerostereo"}
            or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
            or not path.is_file()
            or path.is_symlink()
        ):
            raise ValueError("model-runtime verified-file mismatch")
        verified_keys.add(key)
    if (
        len(verified_keys) != 25
        or sum(record["kind"] == "checkpoint" for record in verified_files)
        != 21
        or preflight.get("git_commits")
        != {
            "GenStereo": asset_lock["genstereo"]["git_commit"],
            "ZeroStereo": asset_lock["zerostereo"]["git_commit"],
        }
        or preflight.get("git_status_porcelain")
        != {
            "GenStereo": [
                " M GenStereo/GenStereo/extern/DAM2",
                " M GenStereo/GenStereo/video_to_right_genstereo.py",
            ],
            "ZeroStereo": [],
        }
    ):
        raise ValueError("model-runtime source/checkpoint accounting mismatch")
    environment_fields = {
        "python_executable",
        "python_version",
        "torch_version",
        "torch_cuda_version",
        "cudnn_version",
        "pip_freeze_sha256",
        "pip_freeze_line_count",
    }
    for method, environment in preflight["environments"].items():
        if (
            not isinstance(environment, dict)
            or set(environment) != environment_fields
            or not isinstance(environment.get("pip_freeze_line_count"), int)
            or environment["pip_freeze_line_count"] < 1
        ):
            raise ValueError(
                f"model-runtime environment fingerprint mismatch: {method}"
            )
    print(
        json.dumps(
            {
                "status": "PASS",
                "contract_sha256": actual_contract_hash,
                "verified_files": len(seen),
                "array_concurrency": 2,
                "max_gpu_concurrency": 4,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
