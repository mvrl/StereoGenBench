#!/usr/bin/env python3
"""Launch ZeroStereo with strict geometry and sample-ID-derived RNG seeds."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from g0_geometry import strict_zerostereo_warp_image
from resolution_seed import (
    BASE_SEEDS,
    EXPERIMENT_ID,
    derive_sample_seed,
)


SCHEMA_VERSION = "stereogenbench-zerostereo-resolution-launch-v1"
SEED_MAP_SCHEMA_VERSION = "stereogenbench-resolution-sample-seed-map-v1"


def enable_hydra_script_config_resolution() -> str | None:
    previous = os.environ.get("HYDRA_MAIN_MODULE")
    os.environ["HYDRA_MAIN_MODULE"] = "__main__"
    return previous


def restore_hydra_main_module(previous: str | None) -> None:
    if previous is None:
        os.environ.pop("HYDRA_MAIN_MODULE", None)
    else:
        os.environ["HYDRA_MAIN_MODULE"] = previous


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_arguments() -> tuple[argparse.Namespace, list[str]]:
    raw = sys.argv[1:]
    if "--" not in raw:
        raise ValueError("Hydra overrides must follow a literal -- separator")
    separator = raw.index("--")
    parser = argparse.ArgumentParser()
    parser.add_argument("--zerostereo-repo", type=Path, required=True)
    parser.add_argument("--expected-util-sha256", required=True)
    parser.add_argument("--telemetry-json", type=Path, required=True)
    parser.add_argument("--sample-seed-map", type=Path, required=True)
    parser.add_argument("--expected-sample-seed-map-sha256", required=True)
    args = parser.parse_args(raw[:separator])
    hydra_args = raw[separator + 1 :]
    if not hydra_args:
        raise ValueError("No Hydra overrides supplied")
    return args, hydra_args


def write_json_exclusive(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def load_seed_map(path: Path, expected_sha256: str) -> tuple[dict[str, int], str]:
    actual_hash = file_sha256(path)
    if actual_hash.lower() != expected_sha256.lower():
        raise ValueError("Sample-seed-map SHA-256 mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Sample seed map must be a JSON object")
    if payload.get("schema_version") != SEED_MAP_SCHEMA_VERSION:
        raise ValueError("Unsupported sample seed map schema")
    if payload.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("Sample seed map experiment_id mismatch")
    base_seed = payload.get("base_seed")
    if type(base_seed) is not int or base_seed not in BASE_SEEDS:
        raise ValueError("Sample seed map base_seed mismatch")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Sample seed map entries must be a nonempty list")
    seeds: dict[str, int] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"sample_id", "seed"}:
            raise ValueError(f"Malformed sample seed entry at index {index}")
        sample_id = entry["sample_id"]
        seed = entry["seed"]
        if not isinstance(sample_id, str) or type(seed) is not int:
            raise ValueError(f"Malformed sample seed types at index {index}")
        if sample_id in seeds:
            raise ValueError("Duplicate sample ID in sample seed map")
        expected_seed = derive_sample_seed(EXPERIMENT_ID, base_seed, sample_id)
        if seed != expected_seed:
            raise ValueError(f"Derived seed mismatch for {sample_id}")
        seeds[sample_id] = seed
    return seeds, actual_hash


def main() -> int:
    args, hydra_args = split_arguments()
    repo = args.zerostereo_repo.resolve()
    util_path = repo / "util" / "util.py"
    actual_util_hash = file_sha256(util_path)
    if actual_util_hash.lower() != args.expected_util_sha256.lower():
        raise ValueError(
            f"ZeroStereo util hash mismatch: {actual_util_hash} "
            f"!= {args.expected_util_sha256}"
        )
    if args.telemetry_json.exists():
        raise FileExistsError(f"Refusing to overwrite {args.telemetry_json}")
    sample_seeds, sample_seed_map_hash = load_seed_map(
        args.sample_seed_map.resolve(),
        args.expected_sample_seed_map_sha256,
    )

    sys.path.insert(0, str(repo))
    util_module = importlib.import_module("util.util")
    util_module.warp_image = strict_zerostereo_warp_image
    generate = importlib.import_module("generate_stereo")
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("ZeroStereo G0 requires a Slurm-assigned CUDA GPU")

    active_sample_id: str | None = None
    successful_sample_ids: set[str] = set()
    inference_calls: list[dict[str, object]] = []
    original_convert_filepath = generate.convert_filepath
    original_inference = generate.inference

    def tracked_convert_filepath(*convert_args, **convert_kwargs):
        nonlocal active_sample_id
        result = original_convert_filepath(*convert_args, **convert_kwargs)
        target = convert_args[1] if len(convert_args) > 1 else convert_kwargs.get(
            "replace_dir"
        )
        source = convert_args[0] if convert_args else convert_kwargs.get(
            "filepath"
        )
        if target == "right":
            sample_id = Path(str(source)).stem
            if sample_id not in sample_seeds:
                raise ValueError(
                    f"Unexpected ZeroStereo sample identity: {sample_id}"
                )
            if sample_id in successful_sample_ids:
                raise ValueError(f"Repeated ZeroStereo sample: {sample_id}")
            active_sample_id = sample_id
        return result

    def seeded_timed_inference(*inference_args, **inference_kwargs):
        sample_id = active_sample_id
        if sample_id is None:
            raise RuntimeError("Could not bind ZeroStereo inference to sample ID")
        sample_seed = sample_seeds[sample_id]
        call_index = len(inference_calls)
        attempt = 1 + sum(
            call["sample_id"] == sample_id for call in inference_calls
        )
        generate.set_seed(sample_seed, device_specific=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        call_started = time.perf_counter()
        call_status = "success"
        call_error: dict[str, str] | None = None
        try:
            result = original_inference(*inference_args, **inference_kwargs)
            successful_sample_ids.add(sample_id)
            return result
        except Exception as exc:
            call_status = "failed"
            call_error = {
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            raise
        finally:
            torch.cuda.synchronize()
            inference_calls.append(
                {
                    "call_index": call_index,
                    "sample_id": sample_id,
                    "sample_seed": sample_seed,
                    "attempt": attempt,
                    "status": call_status,
                    "wall_seconds": time.perf_counter() - call_started,
                    "peak_cuda_allocated_bytes": int(
                        torch.cuda.max_memory_allocated()
                    ),
                    "peak_cuda_reserved_bytes": int(
                        torch.cuda.max_memory_reserved()
                    ),
                    "error": call_error,
                }
            )

    generate.convert_filepath = tracked_convert_filepath
    generate.inference = seeded_timed_inference
    original_argv = sys.argv
    original_cwd = Path.cwd()
    original_hydra_main_module = enable_hydra_script_config_resolution()
    sys.argv = [str(repo / "generate_stereo.py"), *hydra_args]
    os.chdir(repo)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    status = "complete"
    error: dict[str, str] | None = None
    try:
        generate.main()
        torch.cuda.synchronize()
        if successful_sample_ids != set(sample_seeds):
            missing = sorted(set(sample_seeds) - successful_sample_ids)
            extra = sorted(successful_sample_ids - set(sample_seeds))
            raise RuntimeError(
                f"ZeroStereo seeded panel mismatch: missing={missing}, extra={extra}"
            )
    except Exception as exc:
        status = "failed"
        error = {"error_type": type(exc).__name__, "error": str(exc)}
        raise
    finally:
        wall_seconds = time.perf_counter() - started
        payload = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": wall_seconds,
            "zerostereo_repo": str(repo),
            "zerostereo_util_sha256": actual_util_hash,
            "strict_geometry_helper_sha256": file_sha256(
                Path(__file__).resolve().with_name("g0_geometry.py")
            ),
            "sample_seed_map_sha256": sample_seed_map_hash,
            "expected_sample_count": len(sample_seeds),
            "successful_sample_count": len(successful_sample_ids),
            "hydra_overrides": hydra_args,
            "peak_cuda_allocated_bytes": max(
                (
                    int(call["peak_cuda_allocated_bytes"])
                    for call in inference_calls
                ),
                default=int(torch.cuda.max_memory_allocated()),
            ),
            "peak_cuda_reserved_bytes": max(
                (
                    int(call["peak_cuda_reserved_bytes"])
                    for call in inference_calls
                ),
                default=int(torch.cuda.max_memory_reserved()),
            ),
            "inference_calls": inference_calls,
            "error": error,
        }
        write_json_exclusive(args.telemetry_json, payload)
        sys.argv = original_argv
        os.chdir(original_cwd)
        restore_hydra_main_module(original_hydra_main_module)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
