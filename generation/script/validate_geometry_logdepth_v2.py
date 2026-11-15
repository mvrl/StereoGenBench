"""Audit a fixed StereoGenBench geometry sample with the release log-depth codec.

This is a versioned replacement path for ``validate_geometry_snapshot.py``.
The older script interpreted each uint16 code as a linear depth unit.  This
entry point instead calls ``stereogenbench_io.depth.decode_depth_codes`` for
every selected depth frame.  The legacy module is reused only for metadata,
pose, projection, and image-warp calculations.

The default sample file exactly preserves the 50 scene paths, frame indices,
and pair choices recorded in the 2026-05-06 audit.  The report is therefore a
rerun of that bounded sample, not a claim about every scene or every frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


RELEASE_ROOT = Path(__file__).resolve().parents[1]
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from stereogenbench_io.depth import (  # noqa: E402
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    UINT16_MAX,
    decode_depth_codes,
)

import validate_geometry_snapshot as legacy  # noqa: E402


SCRIPT_VERSION = "2.0.0"
DEFAULT_SAMPLE_FILE = (
    Path(__file__).resolve().parent
    / "geometry_audit_samples"
    / "geometry_validation_sample_20260506.json"
)


@dataclass(frozen=True)
class DepthBatch:
    """Selected log-depth frames decoded by the canonical public decoder."""

    codes: np.ndarray
    meters: np.ndarray
    valid_mask: np.ndarray
    saturated_mask: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit StereoGenBench intrinsics, poses, and a bounded cross-view "
            "geometry sample using the canonical logarithmic depth decoder."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset root containing train/ and eval/.",
    )
    parser.add_argument(
        "--scene-list-json",
        type=Path,
        default=DEFAULT_SAMPLE_FILE,
        help="JSON sample contract with scene_paths and frame_indices.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("geometry_audit_results"),
        help="Output directory. It is created if needed.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=None,
        help="Optional override of frame indices stored in the sample contract.",
    )
    parser.add_argument(
        "--audit-size",
        type=int,
        default=None,
        help="Optional square audit resolution override.",
    )
    parser.add_argument(
        "--max-convention-scenes",
        type=int,
        default=12,
        help="Maximum leading sample scenes used to compare depth conventions.",
    )
    parser.add_argument(
        "--smoke-test-scenes",
        type=int,
        default=0,
        help="Use only the first N paths from the fixed sample (0 uses all).",
    )
    parser.add_argument(
        "--saturated-policy",
        choices=("exclude", "include"),
        default="exclude",
        help=(
            "Whether q=65535 pixels participate in geometric residuals. They "
            "always remain counted as canonically valid and separately saturated."
        ),
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_sample_contract(path: Path) -> Dict[str, object]:
    sample_path = path.resolve()
    if not sample_path.is_file():
        raise FileNotFoundError(f"Sample contract does not exist: {sample_path}")
    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    scene_paths = payload.get("scene_paths")
    frame_indices = payload.get("frame_indices")
    if not isinstance(scene_paths, list) or not scene_paths:
        raise ValueError("Sample contract must contain a non-empty scene_paths list.")
    if len(scene_paths) != len(set(str(value) for value in scene_paths)):
        raise ValueError("Sample contract contains duplicate scene paths.")
    if not isinstance(frame_indices, list) or not frame_indices:
        raise ValueError("Sample contract must contain a non-empty frame_indices list.")
    if any(int(value) < 0 for value in frame_indices):
        raise ValueError("Frame indices must be non-negative.")
    payload["_contract_path"] = str(sample_path)
    payload["_contract_sha256"] = sha256_file(sample_path)
    return payload


def records_from_relative_paths(
    dataset_root: Path,
    relative_paths: Sequence[str],
) -> list[legacy.SceneRecord]:
    root = dataset_root.resolve()
    records: list[legacy.SceneRecord] = []
    required_scene_files = ("_scene_complete.json", "baseline.json", "trajectory.json")
    for raw_relative in relative_paths:
        pure = PurePosixPath(str(raw_relative))
        if pure.is_absolute() or ".." in pure.parts or len(pure.parts) < 4:
            raise ValueError(f"Unsafe or malformed relative scene path: {raw_relative!r}")
        relative = Path(*pure.parts)
        scene_dir = (root / relative).resolve()
        if not scene_dir.is_relative_to(root):
            raise ValueError(f"Scene escapes the dataset root: {raw_relative!r}")
        missing = [
            name for name in required_scene_files if not (scene_dir / name).is_file()
        ]
        for camera_index in range(6):
            for suffix in ("rgb.mp4", "depth.mkv"):
                name = f"cam_{camera_index:02d}_{suffix}"
                if not (scene_dir / name).is_file():
                    missing.append(name)
        if missing:
            raise FileNotFoundError(
                f"Incomplete fixed-sample scene {raw_relative}: missing {missing}"
            )
        records.append(
            legacy.SceneRecord(
                scene_dir=scene_dir,
                relative_path=pure.as_posix(),
                split=pure.parts[0],
                family=pure.parts[1],
                map_name=pure.parts[2],
            )
        )
    return records


def _select_filter(frame_indices: Sequence[int]) -> str:
    if not frame_indices:
        raise ValueError("At least one frame index is required.")
    return "select='" + "+".join(
        f"eq(n\\,{int(frame_index)})" for frame_index in frame_indices
    ) + "'"


def decode_depth_code_array(
    codes: np.ndarray,
    *,
    saturated_policy: str,
) -> DepthBatch:
    """Decode an in-memory code array through the canonical release function."""

    (
        meters,
        valid_mask,
        _floor_or_lower_clipped_mask,
        saturated_mask,
    ) = decode_depth_codes(codes)
    if saturated_policy not in {"exclude", "include"}:
        raise ValueError(f"Unsupported saturated policy: {saturated_policy}")
    return DepthBatch(
        codes=np.asarray(codes, dtype=np.uint16),
        meters=meters,
        valid_mask=valid_mask,
        saturated_mask=saturated_mask,
    )


def decode_selected_depth_batch(
    *,
    depth_path: Path,
    frame_indices: Sequence[int],
    width: int,
    height: int,
    ffmpeg_path: str,
    output_size: Optional[int],
    saturated_policy: str,
) -> DepthBatch:
    """Decode selected frame ordinals as gray16le, then apply log decoding."""

    filters = [_select_filter(frame_indices)]
    if output_size is not None:
        if int(output_size) <= 0:
            raise ValueError(f"output_size must be positive, got {output_size}.")
        filters.append(f"scale={int(output_size)}:{int(output_size)}:flags=neighbor")
    filters.append("format=gray16le")
    command = [
        ffmpeg_path,
        "-v",
        "error",
        "-i",
        str(depth_path),
        "-vf",
        ",".join(filters),
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray16le",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg failed for {depth_path}: {stderr.strip()}")

    out_width = int(output_size or width)
    out_height = int(output_size or height)
    bytes_per_frame = out_width * out_height * np.dtype("<u2").itemsize
    if len(completed.stdout) % bytes_per_frame:
        raise RuntimeError(
            f"Depth payload for {depth_path} is not divisible by "
            f"{out_width}x{out_height}x2 bytes."
        )
    codes = np.frombuffer(completed.stdout, dtype="<u2").reshape(
        -1, out_height, out_width
    )
    if codes.shape[0] != len(frame_indices):
        raise RuntimeError(
            f"Expected {len(frame_indices)} selected depth frames from {depth_path}, "
            f"decoded {codes.shape[0]}."
        )
    return decode_depth_code_array(codes, saturated_policy=saturated_policy)


def run_depth_validity_check(
    *,
    scene_infos: Sequence[Dict[str, object]],
    frame_indices: Sequence[int],
    ffmpeg_path: str,
    ffprobe_path: str,
    saturated_policy: str,
) -> Dict[str, object]:
    total_pixels = 0
    invalid_pixels = 0
    canonical_valid_pixels = 0
    saturated_pixels = 0
    lower_bound_code_pixels = 0
    geometry_eligible_pixels = 0
    verified_stream_count = 0
    scene_rows = []

    for scene_info in scene_infos:
        scene_dir = Path(scene_info["record"]["scene_dir"])
        intrinsics: legacy.CameraIntrinsics = scene_info["intrinsics"]
        camera_rows = []
        for camera_index in range(6):
            depth_path = scene_dir / f"cam_{camera_index:02d}_depth.mkv"
            stream = legacy.probe_video_stream(depth_path, ffprobe_path)
            if stream["codec_name"].lower() != "ffv1":
                raise RuntimeError(
                    f"Expected FFV1 depth stream, got {stream['codec_name']}: {depth_path}"
                )
            if stream["pix_fmt"].lower() != "gray16le":
                raise RuntimeError(
                    f"Expected gray16le depth stream, got {stream['pix_fmt']}: {depth_path}"
                )
            if (
                int(stream["width"]) != int(intrinsics.width)
                or int(stream["height"]) != int(intrinsics.height)
            ):
                raise RuntimeError(
                    f"RGB/depth resolution mismatch in {scene_dir}: "
                    f"RGB={intrinsics.width}x{intrinsics.height}, "
                    f"depth={stream['width']}x{stream['height']}"
                )
            verified_stream_count += 1
            batch = decode_selected_depth_batch(
                depth_path=depth_path,
                frame_indices=frame_indices,
                width=intrinsics.width,
                height=intrinsics.height,
                ffmpeg_path=ffmpeg_path,
                output_size=None,
                saturated_policy=saturated_policy,
            )
            count = int(batch.codes.size)
            invalid_count = int(np.count_nonzero(batch.codes == 0))
            saturated_count = int(np.count_nonzero(batch.saturated_mask))
            lower_bound_count = int(np.count_nonzero(batch.codes == 1))
            valid_count = int(np.count_nonzero(batch.valid_mask))
            eligible_mask = batch.valid_mask.copy()
            if saturated_policy == "exclude":
                eligible_mask &= ~batch.saturated_mask
            eligible_count = int(np.count_nonzero(eligible_mask))

            total_pixels += count
            invalid_pixels += invalid_count
            saturated_pixels += saturated_count
            lower_bound_code_pixels += lower_bound_count
            canonical_valid_pixels += valid_count
            geometry_eligible_pixels += eligible_count
            finite_depth = batch.meters[eligible_mask]
            camera_rows.append(
                {
                    "camera_index": camera_index,
                    "selected_frame_count": len(frame_indices),
                    "pixel_count": count,
                    "canonical_valid_ratio": valid_count / count,
                    "invalid_q0_ratio": invalid_count / count,
                    "saturated_q65535_ratio": saturated_count / count,
                    "lower_bound_q1_ratio": lower_bound_count / count,
                    "geometry_eligible_ratio": eligible_count / count,
                    "eligible_depth_m": {
                        "minimum": (
                            float(np.min(finite_depth)) if finite_depth.size else None
                        ),
                        "median": (
                            float(np.median(finite_depth)) if finite_depth.size else None
                        ),
                        "maximum": (
                            float(np.max(finite_depth)) if finite_depth.size else None
                        ),
                    },
                }
            )
        scene_rows.append(
            {
                "scene": scene_info["record"]["relative_path"],
                "camera_rows": camera_rows,
            }
        )
        print(f"[geometry_logdepth_v2] depth scan: {scene_info['record']['relative_path']}")

    def ratio(value: int) -> float:
        return float(value / total_pixels) if total_pixels else 0.0

    return {
        "scene_count": len(scene_infos),
        "camera_stream_count": verified_stream_count,
        "selected_frame_indices": [int(value) for value in frame_indices],
        "selected_depth_frame_count": verified_stream_count * len(frame_indices),
        "pixel_count": total_pixels,
        "canonical_valid_pixel_count": canonical_valid_pixels,
        "canonical_valid_ratio": ratio(canonical_valid_pixels),
        "invalid_q0_pixel_count": invalid_pixels,
        "invalid_q0_ratio": ratio(invalid_pixels),
        "saturated_q65535_pixel_count": saturated_pixels,
        "saturated_q65535_ratio": ratio(saturated_pixels),
        "lower_bound_q1_pixel_count": lower_bound_code_pixels,
        "lower_bound_q1_ratio": ratio(lower_bound_code_pixels),
        "geometry_eligible_pixel_count": geometry_eligible_pixels,
        "geometry_eligible_ratio": ratio(geometry_eligible_pixels),
        "saturated_policy_for_geometry": saturated_policy,
        "scene_rows": scene_rows,
    }


def install_legacy_logdepth_adapter(saturated_policy: str) -> None:
    """Make legacy projection routines consume decoded metres, never raw codes."""

    def adapter(
        depth_path: Path,
        frame_indices: Sequence[int],
        width: int,
        height: int,
        ffmpeg_path: str,
        ffprobe_path: str,
        default_meters_per_unit: float,
        output_size: Optional[int],
    ) -> Tuple[np.ndarray, float, bool]:
        del ffprobe_path, default_meters_per_unit
        batch = decode_selected_depth_batch(
            depth_path=depth_path,
            frame_indices=frame_indices,
            width=width,
            height=height,
            ffmpeg_path=ffmpeg_path,
            output_size=output_size,
            saturated_policy=saturated_policy,
        )
        meters = batch.meters.copy()
        if saturated_policy == "exclude":
            meters[batch.saturated_mask] = np.nan
        # The legacy routines multiply the returned array by scale*100 to get
        # centimetres. Returning decoded metres with scale=1 is an explicit
        # compatibility adapter; no uint16 code is treated as a linear unit.
        return meters, 1.0, True

    legacy.decode_selected_depth_frames_u16 = adapter


def _safe_float(value: object) -> Optional[float]:
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def write_markdown_summary(report_path: Path, report: Dict[str, object]) -> Path:
    summary_path = report_path.with_suffix(".md")
    contract = report["audit_contract"]
    intrinsics = report["metadata_checks"]["intrinsics"]
    pose = report["metadata_checks"]["pose_baseline"]
    depth = report["depth_scan"]
    convention = report["geometry_checks"]["depth_convention_experiment"]
    warp = report["geometry_checks"]["reprojection_and_oracle_warp"]
    lines = [
        "# StereoGenBench log-depth geometry audit v2",
        "",
        (
            f"- Fixed sample: {contract['evaluated_scene_count']} scenes; "
            f"frames {contract['frame_indices']}."
        ),
        (
            f"- Geometry pairs: {contract['primary_pair']} and "
            f"{contract['long_pair']}."
        ),
        (
            f"- Decoder: `{contract['depth_decoder']}`; q=0 invalid, "
            f"q>0 logarithmic metric depth."
        ),
        (
            f"- Saturated policy: `{contract['saturated_policy_for_geometry']}`; "
            "q=65535 remains separately reported."
        ),
        "",
        "## Checks",
        "",
        (
            f"- Intrinsics formula max deltas: fx "
            f"{intrinsics['max_fx_formula_delta_px']:.12g} px, fy "
            f"{intrinsics['max_fy_formula_delta_px']:.12g} px."
        ),
        (
            f"- Pose/baseline max absolute errors: adjacent "
            f"{pose['max_adjacent_abs_error_cm']:.12g} cm, pairwise "
            f"{pose['max_pairwise_abs_error_cm']:.12g} cm."
        ),
        (
            f"- Depth scan: {depth['selected_depth_frame_count']} frames from "
            f"{depth['camera_stream_count']} FFV1/gray16le streams; canonical "
            f"valid ratio {depth['canonical_valid_ratio']:.8f}; saturated ratio "
            f"{depth['saturated_q65535_ratio']:.8f}."
        ),
        (
            f"- Selected depth convention: "
            f"`{convention['selected_depth_convention']}`."
        ),
        (
            f"- Aggregate convention medians (cm): "
            f"{convention['aggregate_median_depth_residual_cm']}."
        ),
        (
            f"- Reprojection: median "
            f"{warp['median_reprojection_error_px']:.8g} px, p95 "
            f"{warp['p95_reprojection_error_px']:.8g} px."
        ),
        (
            f"- Reduced-resolution oracle warp: mean PSNR "
            f"{warp['mean_oracle_psnr']:.6g} dB, mean global masked SSIM "
            f"{warp['mean_oracle_ssim']:.6g}."
        ),
        "",
        "## Scope limits",
        "",
    ]
    lines.extend(f"- {item}" for item in report["limitations"])
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def main() -> None:
    args = parse_args()
    started = datetime.now().astimezone()
    start_clock = time.perf_counter()

    dataset_root = args.dataset_root.resolve()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    sample = load_sample_contract(args.scene_list_json)
    relative_paths = [str(value) for value in sample["scene_paths"]]
    if args.smoke_test_scenes:
        if args.smoke_test_scenes < 1:
            raise ValueError("--smoke-test-scenes must be non-negative.")
        relative_paths = relative_paths[: int(args.smoke_test_scenes)]
    frames = [
        int(value)
        for value in (
            args.frames if args.frames is not None else sample["frame_indices"]
        )
    ]
    if len(frames) != len(set(frames)):
        raise ValueError("Frame indices must be unique.")
    audit_size = int(
        args.audit_size if args.audit_size is not None else sample["audit_size"]
    )
    if audit_size <= 0:
        raise ValueError("audit size must be positive.")
    primary_pair = tuple(int(value) for value in sample["primary_pair"])
    long_pair = tuple(int(value) for value in sample["long_pair"])
    if len(primary_pair) != 2 or len(long_pair) != 2:
        raise ValueError("primary_pair and long_pair must each have two indices.")

    records = records_from_relative_paths(dataset_root, relative_paths)
    print(
        f"[geometry_logdepth_v2] loading {len(records)} fixed-sample scenes; "
        f"frames={frames}; audit_size={audit_size}"
    )
    scene_infos = [
        legacy.build_scene_info(record, args.ffprobe) for record in records
    ]
    for scene_info in scene_infos:
        missing_frames = [
            frame for frame in frames if frame not in scene_info["pose_by_frame"]
        ]
        if missing_frames:
            raise RuntimeError(
                f"Missing trajectory frames {missing_frames} in "
                f"{scene_info['record']['relative_path']}"
            )

    intrinsics_summary = legacy.run_intrinsics_check(scene_infos)
    pose_summary = legacy.run_pose_baseline_check(scene_infos)
    depth_summary = run_depth_validity_check(
        scene_infos=scene_infos,
        frame_indices=frames,
        ffmpeg_path=args.ffmpeg,
        ffprobe_path=args.ffprobe,
        saturated_policy=args.saturated_policy,
    )

    install_legacy_logdepth_adapter(args.saturated_policy)
    convention_scene_count = max(
        1, min(int(args.max_convention_scenes), len(scene_infos))
    )
    convention_summary = legacy.run_depth_convention_experiment(
        scene_infos=scene_infos[:convention_scene_count],
        frame_indices=frames,
        ffmpeg_path=args.ffmpeg,
        ffprobe_path=args.ffprobe,
        default_depth_meters_per_unit=1.0,
        audit_size=audit_size,
        primary_pair=primary_pair,
        long_pair=long_pair,
    )
    chosen_convention = str(convention_summary["selected_depth_convention"])
    warp_summary = legacy.run_expensive_audit(
        scene_infos=scene_infos,
        frame_indices=frames,
        ffmpeg_path=args.ffmpeg,
        ffprobe_path=args.ffprobe,
        default_depth_meters_per_unit=1.0,
        audit_size=audit_size,
        depth_convention=chosen_convention,
        primary_pair=primary_pair,
        long_pair=long_pair,
    )

    finished = datetime.now().astimezone()
    report = {
        "schema_version": 2,
        "audit_contract": {
            "script_version": SCRIPT_VERSION,
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "legacy_geometry_implementation_sha256": sha256_file(
                Path(legacy.__file__).resolve()
            ),
            "canonical_depth_decoder_file": str(
                (RELEASE_ROOT / "stereogenbench_io" / "depth.py").relative_to(
                    RELEASE_ROOT
                )
            ).replace("\\", "/"),
            "canonical_depth_decoder_sha256": sha256_file(
                RELEASE_ROOT / "stereogenbench_io" / "depth.py"
            ),
            "depth_decoder": "stereogenbench_io.depth.decode_depth_codes",
            "depth_formula": (
                "q=0: invalid; q>0: "
                "0.1 * 50000 ** ((q - 1) / 65534) metres"
            ),
            "dataset_root": str(dataset_root),
            "sample_contract_path": str(Path(args.scene_list_json).resolve()),
            "sample_contract_sha256": sample["_contract_sha256"],
            "sample_provenance": sample.get("provenance"),
            "fixed_sample_scene_count": len(sample["scene_paths"]),
            "evaluated_scene_count": len(scene_infos),
            "smoke_test_scene_limit": int(args.smoke_test_scenes),
            "frame_indices": frames,
            "audit_size": audit_size,
            "primary_pair": list(primary_pair),
            "long_pair": list(long_pair),
            "depth_convention_scene_count": convention_scene_count,
            "saturated_policy_for_geometry": args.saturated_policy,
            "sampled_scenes": [
                scene_info["record"]["relative_path"] for scene_info in scene_infos
            ],
        },
        "metadata_checks": {
            "intrinsics": intrinsics_summary,
            "pose_baseline": pose_summary,
        },
        "depth_scan": depth_summary,
        "geometry_checks": {
            "depth_convention_experiment": convention_summary,
            "reprojection_and_oracle_warp": warp_summary,
        },
        "limitations": [
            (
                "This report covers only the listed scenes and selected frames; "
                "it is not an exhaustive dataset validation."
            ),
            (
                "Cross-view geometry is tested only for cam_00->cam_01 and "
                "cam_00->cam_05."
            ),
            (
                "Projection assumes Unreal local axes +X forward, +Y right, "
                "+Z up and treats stored quaternions as camera-to-world rotations."
            ),
            (
                "Intrinsics are derived from focal length, physical sensor size, "
                "and decoded image dimensions; no independently measured "
                "principal point or distortion model is available."
            ),
            (
                f"Reprojection and oracle-warp metrics use nearest-neighbour "
                f"depth resizing at {audit_size}x{audit_size}, not native resolution."
            ),
            (
                "The depth-convention choice is an empirical comparison of "
                "cross-view residuals, not independent documentation of the "
                "renderer pass semantics."
            ),
            (
                "Oracle-warp PSNR and global masked SSIM are diagnostics of this "
                "specific z-buffer/threshold implementation, not benchmark model "
                "scores."
            ),
        ],
        "runtime": {
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_seconds": time.perf_counter() - start_clock,
            "ffmpeg": args.ffmpeg,
            "ffprobe": args.ffprobe,
        },
    }
    timestamp = finished.strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"geometry_validation_logdepth_v2_{timestamp}.json"
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary_path = write_markdown_summary(report_path, report)
    print(f"[geometry_logdepth_v2] wrote {report_path}")
    print(f"[geometry_logdepth_v2] wrote {summary_path}")


if __name__ == "__main__":
    main()
