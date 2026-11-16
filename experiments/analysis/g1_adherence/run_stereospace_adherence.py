#!/usr/bin/env python3
"""Run hash-bound StereoSpace inference for the six frozen G1 conditions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from g1_utils import (
    CONDITIONS,
    CONDITION_SET,
    file_sha256,
    load_json_object,
    load_unique_ids,
    require_sha256,
    resolve_under,
    safe_error_text,
    set_offline_environment,
    stable_sample_seed,
    write_csv_exclusive,
    write_json_exclusive,
)


SCHEMA_VERSION = "stereogenbench-stereospace-g1-run-v1"
PLAN_SCHEMA_VERSION = "stereogenbench-g1-condition-plan-v1"
ASSET_MARKER_SCHEMA = "stereogenbench-g1-stereospace-asset-verification-v1"
CONFIG_SCHEMA = "stereogenbench-g1-perturbation-config-v2"
FAILURE_FIELDS = ["condition", "sample_id", "stage", "error_type", "error"]
PLAN_REQUIRED_COLUMNS = {
    "sample_id",
    "scene_label",
    "condition",
    "source_baseline_m",
    "target_baseline_m",
    "source_fx_px",
    "target_fx_px",
    "source_fy_px",
    "target_fy_px",
    "source_cx_px",
    "target_cx_px",
    "source_cy_px",
    "target_cy_px",
    "width",
    "height",
    "frame_index",
}


def _finite_float(row: dict[str, str], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric plan field {field}") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite plan field {field}")
    return value


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-10)


def validate_perturbation_config(path: Path, expected_sha256: str) -> str:
    config_hash = require_sha256(path, expected_sha256, "perturbation config")
    config = load_json_object(path, "perturbation config")
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("Unexpected perturbation config schema")
    if config.get("conditions") != list(CONDITIONS):
        raise ValueError("Perturbation conditions or order changed")
    if config.get("main_controls") != [
        "half_b",
        "double_b",
        "shuffled_b",
        "wrong_fx",
    ]:
        raise ValueError("Main G1 controls changed")
    if config.get("product_condition") != "product_matched":
        raise ValueError("Product-matched condition changed")
    if config.get("direction_agreement_threshold") != 0.8:
        raise ValueError("Implementation-frozen direction threshold must be 0.8")
    if config.get("equivalence_margin") != 0.2:
        raise ValueError("Implementation-frozen PSNR equivalence margin must be 0.2")
    if config.get("metric") != "psnr" or config.get("higher_is_better") is not True:
        raise ValueError("G1 primary metric contract changed")
    freeze_label = config.get("freeze_label")
    if freeze_label not in (None, "implementation-frozen-not-author-approved"):
        raise ValueError("Unsupported perturbation freeze label")
    return config_hash


def load_condition_plan(
    path: Path,
    expected_sha256: str,
) -> tuple[dict[str, dict[str, dict[str, object]]], str]:
    plan_hash = require_sha256(path, expected_sha256, "condition plan")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = PLAN_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Condition plan is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Condition plan is empty")

    plan: dict[str, dict[str, dict[str, object]]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        sample_id = row["sample_id"].strip()
        scene_label = row["scene_label"].strip()
        condition = row["condition"].strip()
        if not sample_id or not scene_label or condition not in CONDITION_SET:
            raise ValueError(f"Malformed condition plan row {row_number}")
        pair = (sample_id, condition)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate condition plan pair: {pair}")
        seen_pairs.add(pair)
        numeric: dict[str, object] = {
            field: _finite_float(row, field)
            for field in (
                "source_baseline_m",
                "target_baseline_m",
                "source_fx_px",
                "target_fx_px",
                "source_fy_px",
                "target_fy_px",
                "source_cx_px",
                "target_cx_px",
                "source_cy_px",
                "target_cy_px",
            )
        }
        try:
            numeric["width"] = int(row["width"])
            numeric["height"] = int(row["height"])
            numeric["frame_index"] = int(row["frame_index"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid integer plan field at row {row_number}") from error
        if (
            numeric["width"] <= 0
            or numeric["height"] <= 0
            or numeric["frame_index"] < 0
            or numeric["source_baseline_m"] <= 0
            or numeric["target_baseline_m"] <= 0
            or numeric["source_fx_px"] <= 0
            or numeric["target_fx_px"] <= 0
            or numeric["source_fy_px"] <= 0
            or numeric["target_fy_px"] <= 0
        ):
            raise ValueError(f"Non-positive plan geometry at row {row_number}")
        numeric["scene_label"] = scene_label
        plan.setdefault(sample_id, {})[condition] = numeric

    for sample_id, conditions in plan.items():
        if tuple(conditions) != CONDITIONS:
            raise ValueError(
                f"Sample {sample_id} condition order must exactly equal {CONDITIONS}"
            )
        correct = conditions["correct"]
        source_b = float(correct["source_baseline_m"])
        source_fx = float(correct["source_fx_px"])
        invariants = (
            "source_baseline_m",
            "source_fx_px",
            "source_fy_px",
            "source_cx_px",
            "source_cy_px",
            "width",
            "height",
            "frame_index",
            "scene_label",
        )
        for condition in CONDITIONS:
            current = conditions[condition]
            if any(current[field] != correct[field] for field in invariants):
                raise ValueError(f"Source/sample geometry changed in {sample_id}/{condition}")
            for field in ("target_fy_px", "target_cx_px", "target_cy_px"):
                if current[field] != correct[field]:
                    raise ValueError(
                        f"Only target fx may change in {sample_id}/{condition}"
                    )
        expected = {
            "correct": (source_b, source_fx),
            "half_b": (0.5 * source_b, source_fx),
            "double_b": (2.0 * source_b, source_fx),
            "wrong_fx": (source_b, 0.5 * source_fx),
            "product_matched": (2.0 * source_b, 0.5 * source_fx),
        }
        for condition, (baseline, fx) in expected.items():
            current = conditions[condition]
            if not _close(float(current["target_baseline_m"]), baseline) or not _close(
                float(current["target_fx_px"]), fx
            ):
                raise ValueError(f"Perturbation mismatch in {sample_id}/{condition}")
        shuffled = conditions["shuffled_b"]
        if not _close(float(shuffled["target_fx_px"]), source_fx):
            raise ValueError(f"shuffled_b changed target fx for {sample_id}")
        if _close(float(shuffled["target_baseline_m"]), source_b):
            raise ValueError(f"shuffled_b is not a numeric derangement for {sample_id}")

    source_multiset = Counter(
        round(float(conditions["correct"]["source_baseline_m"]), 12)
        for conditions in plan.values()
    )
    shuffled_multiset = Counter(
        round(float(conditions["shuffled_b"]["target_baseline_m"]), 12)
        for conditions in plan.values()
    )
    if source_multiset != shuffled_multiset:
        raise ValueError("shuffled_b does not preserve the baseline multiset")
    return plan, plan_hash


def transform_intrinsics(
    values: dict[str, object],
    *,
    prefix: str,
    crop_size: int,
) -> np.ndarray:
    width = int(values["width"])
    height = int(values["height"])
    scale = crop_size / min(width, height)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    left = (resized_width - crop_size) // 2
    top = (resized_height - crop_size) // 2
    fx = float(values[f"{prefix}_fx_px"]) * scale
    fy = float(values[f"{prefix}_fy_px"]) * scale
    cx = float(values[f"{prefix}_cx_px"]) * scale - left
    cy = float(values[f"{prefix}_cy_px"]) * scale - top
    return np.asarray(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def tensor_content_sha256(tensor: Any) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(",".join(str(value) for value in array.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def resolve_local_weight(
    locked_root: Path,
    model_path: str,
    weight_name: str,
    subfolder: str | None = None,
) -> Path:
    observed_root = Path(model_path).resolve()
    if observed_root != locked_root.resolve():
        raise ValueError("StereoSpace attempted to load from an unlocked model root")
    candidate = observed_root
    if subfolder is not None:
        relative_subfolder = Path(subfolder)
        if relative_subfolder.is_absolute() or ".." in relative_subfolder.parts:
            raise ValueError("Unsafe StereoSpace weight subfolder")
        candidate = candidate / relative_subfolder
    relative_weight = Path(weight_name)
    if relative_weight.is_absolute() or ".." in relative_weight.parts:
        raise ValueError("Unsafe StereoSpace weight name")
    resolved = (candidate / relative_weight).resolve()
    try:
        resolved.relative_to(observed_root)
    except ValueError as error:
        raise ValueError("StereoSpace weight escapes the locked root") from error
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _load_prepared_index(
    prepared_root: Path,
    summary_path: Path,
    expected_summary_sha256: str,
) -> tuple[dict[str, dict[str, str]], str]:
    summary_hash = require_sha256(
        summary_path, expected_summary_sha256, "preparation summary"
    )
    summary = load_json_object(summary_path, "preparation summary")
    if summary.get("status") != "PASS":
        raise ValueError("RGB preparation is not PASS")
    index_path = prepared_root / "preparation_index.csv"
    expected_index_hash = summary.get("preparation_index_sha256")
    if not isinstance(expected_index_hash, str):
        raise ValueError("Preparation summary is missing index hash")
    require_sha256(index_path, expected_index_hash, "preparation index")
    with index_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = row.get("sample_id", "").strip()
        if not sample_id or sample_id in by_id:
            raise ValueError("Prepared index has empty or duplicate sample IDs")
        by_id[sample_id] = row
    if len(by_id) != summary.get("prepared_count"):
        raise ValueError("Prepared index count disagrees with summary")
    return by_id, summary_hash


def _load_asset_marker(
    path: Path,
    expected_sha256: str,
    source_root: Path,
    weight_root: Path,
    expected_lock_sha256: str,
) -> tuple[dict[str, Any], str]:
    marker_hash = require_sha256(path, expected_sha256, "asset verification")
    marker = load_json_object(path, "asset verification")
    if marker.get("schema_version") != ASSET_MARKER_SCHEMA or marker.get("status") != "PASS":
        raise ValueError("StereoSpace asset verification is not PASS")
    if marker.get("asset_lock_sha256") != expected_lock_sha256.lower():
        raise ValueError("Asset verification binds a different asset lock")
    if Path(str(marker.get("source_root"))).resolve() != source_root.resolve():
        raise ValueError("Asset verification binds a different source root")
    if Path(str(marker.get("weight_root"))).resolve() != weight_root.resolve():
        raise ValueError("Asset verification binds a different weight root")
    return marker, marker_hash


def _load_source_image(
    prepared_root: Path,
    prepared_row: dict[str, str],
    crop_size: int,
) -> np.ndarray:
    relative = Path(prepared_row["source_png_relpath"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe prepared source path")
    path = resolve_under(prepared_root, prepared_root / relative, "prepared source")
    require_sha256(path, prepared_row["source_png_sha256"], "prepared source")
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB")).copy()
    if array.shape != (crop_size, crop_size, 3) or array.dtype != np.uint8:
        raise ValueError("Prepared source is not the frozen RGB shape")
    return array


def _save_prediction_and_provenance(
    *,
    prediction_path: Path,
    provenance_path: Path,
    prediction: Any,
    provenance: dict[str, object],
    torchvision_functional: Any,
) -> tuple[str, str]:
    if prediction_path.exists() or provenance_path.exists():
        raise FileExistsError("Refusing to overwrite condition/sample output")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_temp = prediction_path.with_suffix(".png.partial")
    provenance_temp = provenance_path.with_suffix(".json.partial")
    for temporary in (prediction_temp, provenance_temp):
        if temporary.exists():
            raise FileExistsError(temporary)
    created: list[Path] = []
    try:
        output = prediction.detach().float().cpu().clamp(0.0, 1.0)
        torchvision_functional.to_pil_image(output).save(
            prediction_temp, format="PNG"
        )
        prediction_hash = file_sha256(prediction_temp)
        provenance["prediction_sha256"] = prediction_hash
        provenance_temp.write_text(
            json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        provenance_hash = file_sha256(provenance_temp)
        prediction_temp.rename(prediction_path)
        created.append(prediction_path)
        provenance_temp.rename(provenance_path)
        created.append(provenance_path)
        return prediction_hash, provenance_hash
    except BaseException:
        for path in (prediction_temp, provenance_temp, *created):
            if path.exists():
                path.unlink()
        raise


def run(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    set_offline_environment()
    config_hash = validate_perturbation_config(
        args.perturbation_config,
        args.expected_perturbation_config_sha256,
    )
    plan, plan_hash = load_condition_plan(
        args.condition_plan, args.expected_condition_plan_sha256
    )
    selected = load_unique_ids(args.selection_file)
    if set(selected) - set(plan):
        raise ValueError("Selection contains sample IDs absent from condition plan")
    selection_hash = file_sha256(args.selection_file)
    prepared_root = args.prepared_root.resolve()
    prepared_index, preparation_summary_hash = _load_prepared_index(
        prepared_root,
        args.preparation_summary,
        args.expected_preparation_summary_sha256,
    )
    if set(selected) - set(prepared_index):
        raise ValueError("Selection contains unprepared sample IDs")

    source_root = args.stereospace_root.resolve()
    weight_root = args.weight_root.resolve()
    asset_lock_hash = require_sha256(
        args.asset_lock, args.expected_asset_lock_sha256, "asset lock"
    )
    _, asset_verification_hash = _load_asset_marker(
        args.asset_verification,
        args.expected_asset_verification_sha256,
        source_root,
        weight_root,
        asset_lock_hash,
    )
    attempt_root = resolve_under(
        args.allowed_write_root, args.attempt_root, "attempt root"
    )
    if attempt_root.exists():
        raise FileExistsError(f"Refusing to reuse attempt root: {attempt_root}")
    prediction_root = attempt_root / "predictions"
    provenance_root = attempt_root / "provenance"
    status_root = attempt_root / "status"
    prediction_root.mkdir(parents=True)
    provenance_root.mkdir(parents=True)
    status_root.mkdir(parents=True)

    if not (source_root / "src" / "StereoSpace.py").is_file():
        raise FileNotFoundError("StereoSpace source root is incomplete")
    sys.path.insert(0, str(source_root))
    torch = importlib.import_module("torch")
    torchvision_functional = importlib.import_module(
        "torchvision.transforms.functional"
    )
    omega_module = importlib.import_module("omegaconf")
    stereo_module = importlib.import_module("src.StereoSpace")
    upstream_class = stereo_module.StereoSpace
    if not torch.cuda.is_available():
        raise RuntimeError("StereoSpace G1 execution requires a Slurm-assigned CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Frozen StereoSpace bf16 configuration requires bf16 CUDA")

    locked_weight_root = weight_root

    class LocalOnlyStereoSpace(upstream_class):
        @staticmethod
        def fetch_state_dict(
            pretrained_model_name_or_path_or_dict: str,
            weight_name: str,
            subfolder: str | None = None,
        ) -> Any:
            local_path = resolve_local_weight(
                locked_weight_root,
                pretrained_model_name_or_path_or_dict,
                weight_name,
                subfolder,
            )
            return torch.load(local_path, weights_only=True, map_location="cpu")

    config_path = source_root / "configs" / "stereospace.yaml"
    config = omega_module.OmegaConf.load(config_path)
    if int(config.data.train_width) != args.crop_size or int(
        config.data.train_height
    ) != args.crop_size:
        raise ValueError("Frozen StereoSpace model resolution changed")
    if config.weight_dtype != "bf16" or int(config.num_inference_steps) != 50:
        raise ValueError("Frozen StereoSpace inference configuration changed")
    config.data.pretrained_model_path = str(weight_root.parent)
    config.data.checkpoint_name = weight_root.name

    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Slurm exposes each allocated GPU as logical device 0.  PyTorch's
    # set_device API requires that logical index to be explicit.
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model_started = time.perf_counter()
    model = LocalOnlyStereoSpace(config, str(device))
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - model_started

    successes: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    prediction_seconds: list[float] = []
    smoke_reference: Any | None = None
    run_started = time.perf_counter()
    for sample_id in selected:
        sample_plan = plan[sample_id]
        sample_seed = stable_sample_seed(args.seed, sample_id)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(sample_seed)
        latent_shape = (
            1,
            4,
            args.crop_size // int(model.vae_scale_factor),
            args.crop_size // int(model.vae_scale_factor),
        )
        init_latents = torch.randn(
            latent_shape, generator=generator, dtype=torch.float32
        )
        init_noise = torch.randn(
            latent_shape, generator=generator, dtype=torch.float32
        )
        init_latents_hash = tensor_content_sha256(init_latents)
        init_noise_hash = tensor_content_sha256(init_noise)
        source_array = _load_source_image(
            prepared_root, prepared_index[sample_id], args.crop_size
        )
        source_tensor = (
            torch.from_numpy(source_array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=torch.float32)
            / 127.5
            - 1.0
        )
        for condition in CONDITIONS:
            stage = "prepare_condition"
            try:
                geometry = sample_plan[condition]
                source_k_np = transform_intrinsics(
                    geometry, prefix="source", crop_size=args.crop_size
                )
                target_k_np = transform_intrinsics(
                    geometry, prefix="target", crop_size=args.crop_size
                )
                source_k = torch.from_numpy(source_k_np).unsqueeze(0)
                target_k = torch.from_numpy(target_k_np).unsqueeze(0)
                baseline = torch.tensor(
                    [[float(geometry["target_baseline_m"])]],
                    dtype=torch.float32,
                )
                stage = "inference"
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.no_grad(), torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16
                ):
                    synthesized = model.perform_nvs(
                        source_tensor,
                        baseline,
                        intrinsics=source_k,
                        intrinsics_tgt=target_k,
                        init_noise=init_noise.clone(),
                        init_latents=init_latents.clone(),
                    )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                prediction = synthesized[0]
                if prediction.shape != (3, args.crop_size, args.crop_size):
                    raise ValueError("StereoSpace returned an unexpected output shape")
                if not bool(torch.isfinite(prediction).all().item()):
                    raise ValueError("StereoSpace prediction contains non-finite values")
                stage = "write_output"
                prediction_path = (
                    prediction_root / condition / f"{sample_id}.png"
                )
                provenance_path = (
                    provenance_root / condition / f"{sample_id}.json"
                )
                provenance: dict[str, object] = {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": sample_id,
                    "scene_label": geometry["scene_label"],
                    "condition": condition,
                    "sample_seed": sample_seed,
                    "init_latents_sha256": init_latents_hash,
                    "init_noise_sha256": init_noise_hash,
                    "shared_initial_state_contract": (
                        "same CPU float32 init_latents and init_noise reused "
                        "for all six conditions of this sample"
                    ),
                    "condition_plan_sha256": plan_hash,
                    "perturbation_config_sha256": config_hash,
                    "selection_sha256": selection_hash,
                    "preparation_summary_sha256": preparation_summary_hash,
                    "asset_lock_sha256": asset_lock_hash,
                    "asset_verification_sha256": asset_verification_hash,
                    "baseline_m": float(geometry["target_baseline_m"]),
                    "source_k_768": source_k_np.tolist(),
                    "target_k_768": target_k_np.tolist(),
                    "inference_seconds": elapsed,
                    "num_inference_steps": 50,
                    "weight_dtype": "bf16",
                    "output_range_contract": "[0,1], clamped only during PNG encoding",
                }
                prediction_hash, provenance_hash = (
                    _save_prediction_and_provenance(
                        prediction_path=prediction_path,
                        provenance_path=provenance_path,
                        prediction=prediction,
                        provenance=provenance,
                        torchvision_functional=torchvision_functional,
                    )
                )
                successes.append(
                    {
                        "condition": condition,
                        "sample_id": sample_id,
                        "prediction_sha256": prediction_hash,
                        "provenance_sha256": provenance_hash,
                        "seconds": elapsed,
                    }
                )
                prediction_seconds.append(elapsed)
                if (
                    args.smoke_repeat_check
                    and len(selected) == 1
                    and condition == "correct"
                ):
                    smoke_reference = prediction.detach().cpu().clone()
            except Exception as error:
                failures.append(
                    {
                        "condition": condition,
                        "sample_id": sample_id,
                        "stage": stage,
                        "error_type": type(error).__name__,
                        "error": safe_error_text(error),
                    }
                )
                torch.cuda.empty_cache()
            if (
                tensor_content_sha256(init_latents) != init_latents_hash
                or tensor_content_sha256(init_noise) != init_noise_hash
            ):
                raise RuntimeError(
                    f"Frozen initial tensors mutated during {sample_id}/{condition}"
                )

    smoke_repeat_pass: bool | None = None
    smoke_repeat_max_abs: float | None = None
    if args.smoke_repeat_check:
        if len(selected) != 1 or smoke_reference is None:
            smoke_repeat_pass = False
        else:
            sample_id = selected[0]
            geometry = plan[sample_id]["correct"]
            sample_seed = stable_sample_seed(args.seed, sample_id)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(sample_seed)
            latent_shape = (
                1,
                4,
                args.crop_size // int(model.vae_scale_factor),
                args.crop_size // int(model.vae_scale_factor),
            )
            init_latents = torch.randn(
                latent_shape, generator=generator, dtype=torch.float32
            )
            init_noise = torch.randn(
                latent_shape, generator=generator, dtype=torch.float32
            )
            source_array = _load_source_image(
                prepared_root, prepared_index[sample_id], args.crop_size
            )
            source_tensor = (
                torch.from_numpy(source_array)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(dtype=torch.float32)
                / 127.5
                - 1.0
            )
            source_k = torch.from_numpy(
                transform_intrinsics(
                    geometry, prefix="source", crop_size=args.crop_size
                )
            ).unsqueeze(0)
            target_k = torch.from_numpy(
                transform_intrinsics(
                    geometry, prefix="target", crop_size=args.crop_size
                )
            ).unsqueeze(0)
            baseline = torch.tensor(
                [[float(geometry["target_baseline_m"])]], dtype=torch.float32
            )
            with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                repeated = model.perform_nvs(
                    source_tensor,
                    baseline,
                    intrinsics=source_k,
                    intrinsics_tgt=target_k,
                    init_noise=init_noise.clone(),
                    init_latents=init_latents.clone(),
                )[0]
            torch.cuda.synchronize()
            difference = (
                repeated.detach().float().cpu() - smoke_reference.float()
            ).abs()
            smoke_repeat_max_abs = float(difference.max().item())
            smoke_repeat_pass = smoke_repeat_max_abs == 0.0

    total_seconds = time.perf_counter() - run_started
    failure_hash = write_csv_exclusive(
        attempt_root / "failures.csv",
        FAILURE_FIELDS,
        failures,
        args.allowed_write_root,
    )
    expected_pairs = len(selected) * len(CONDITIONS)
    accounted_pairs = len(successes) + len(failures)
    counts = {
        condition: {
            "success": sum(item["condition"] == condition for item in successes),
            "failure": sum(item["condition"] == condition for item in failures),
        }
        for condition in CONDITIONS
    }
    status: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": (
            "ACCOUNTED"
            if accounted_pairs == expected_pairs
            and (smoke_repeat_pass is not False)
            else "FAILED"
        ),
        "condition_plan_sha256": plan_hash,
        "perturbation_config_sha256": config_hash,
        "selection_sha256": selection_hash,
        "preparation_summary_sha256": preparation_summary_hash,
        "asset_lock_sha256": asset_lock_hash,
        "asset_verification_sha256": asset_verification_hash,
        "sample_count": len(selected),
        "expected_condition_sample_count": expected_pairs,
        "successful_condition_sample_count": len(successes),
        "failed_condition_sample_count": len(failures),
        "accounted_condition_sample_count": accounted_pairs,
        "condition_counts": counts,
        "failure_csv_sha256": failure_hash,
        "model_load_seconds": model_load_seconds,
        "total_inference_loop_seconds": total_seconds,
        "mean_prediction_seconds": (
            sum(prediction_seconds) / len(prediction_seconds)
            if prediction_seconds
            else None
        ),
        "max_prediction_seconds": max(prediction_seconds, default=None),
        "smoke_repeat_seconds_included_in_projection_timing": False,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)),
        "smoke_repeat_check_requested": bool(args.smoke_repeat_check),
        "smoke_repeat_pass": smoke_repeat_pass,
        "smoke_repeat_max_abs": smoke_repeat_max_abs,
        "determinism": {
            "sample_seed_derivation": (
                "SHA256('stereogenbench-g1-init-v1' + base_seed + sample_id)"
            ),
            "initial_tensor_hashes_recorded_per_condition": True,
            "torch_deterministic_algorithms": True,
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "allow_tf32": False,
        },
        "claim_boundary": {
            "scope": "method-specific current-server StereoSpace case study",
            "submitted_lineage": False,
            "g1_generality": False,
        },
    }
    status_hash = write_json_exclusive(
        status_root / "run_status.json", status, args.allowed_write_root
    )
    status["run_status_sha256"] = status_hash
    exit_code = 0 if status["status"] == "ACCOUNTED" else 3
    return status, exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition-plan", type=Path, required=True)
    parser.add_argument("--expected-condition-plan-sha256", required=True)
    parser.add_argument("--perturbation-config", type=Path, required=True)
    parser.add_argument("--expected-perturbation-config-sha256", required=True)
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--preparation-summary", type=Path, required=True)
    parser.add_argument("--expected-preparation-summary-sha256", required=True)
    parser.add_argument("--stereospace-root", type=Path, required=True)
    parser.add_argument("--weight-root", type=Path, required=True)
    parser.add_argument("--asset-lock", type=Path, required=True)
    parser.add_argument("--expected-asset-lock-sha256", required=True)
    parser.add_argument("--asset-verification", type=Path, required=True)
    parser.add_argument("--expected-asset-verification-sha256", required=True)
    parser.add_argument("--attempt-root", type=Path, required=True)
    parser.add_argument("--allowed-write-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--crop-size", type=int, default=768)
    parser.add_argument("--smoke-repeat-check", action="store_true")
    return parser


def main() -> int:
    status, exit_code = run(build_parser().parse_args())
    print(status["run_status_sha256"])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
