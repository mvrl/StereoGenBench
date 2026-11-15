#!/usr/bin/env python3
"""Launch the frozen ZeroStereo entrypoint with the strict G0 warp in memory."""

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


SCHEMA_VERSION = "stereogenbench-zerostereo-launch-v1"


def enable_hydra_script_config_resolution() -> str | None:
    """Make an imported @hydra.main entrypoint resolve paths like a script."""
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

    sys.path.insert(0, str(repo))
    util_module = importlib.import_module("util.util")
    util_module.warp_image = strict_zerostereo_warp_image
    generate = importlib.import_module("generate_stereo")
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("ZeroStereo G0 requires a Slurm-assigned CUDA GPU")

    inference_calls: list[dict[str, object]] = []
    original_inference = generate.inference

    def timed_inference(*inference_args, **inference_kwargs):
        call_index = len(inference_calls)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        call_started = time.perf_counter()
        call_status = "success"
        call_error: dict[str, str] | None = None
        try:
            return original_inference(*inference_args, **inference_kwargs)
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

    generate.inference = timed_inference
    original_argv = sys.argv
    original_cwd = Path.cwd()
    original_hydra_main_module = enable_hydra_script_config_resolution()
    sys.argv = [str(repo / "generate_stereo.py"), *hydra_args]
    os.chdir(repo)
    # ZeroStereo's @hydra.main(config_path="config") entrypoint was authored
    # to run as a script.  This launcher imports it as a module so that the
    # strict G0 warp can be installed in memory.  Tell Hydra to retain the
    # original script semantics; otherwise it resolves "config" as pkg://config
    # and rejects the repository's ordinary config directory.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    status = "complete"
    error: dict[str, str] | None = None
    try:
        generate.main()
        torch.cuda.synchronize()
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
            "warmup_wall_seconds": next(
                (
                    call["wall_seconds"]
                    for call in inference_calls
                    if call["status"] == "success"
                ),
                None,
            ),
            "steady_state_wall_seconds": [
                call["wall_seconds"]
                for call in inference_calls
                if call["status"] == "success"
            ][1:],
            "error": error,
        }
        write_json_exclusive(args.telemetry_json, payload)
        sys.argv = original_argv
        os.chdir(original_cwd)
        restore_hydra_main_module(original_hydra_main_module)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
