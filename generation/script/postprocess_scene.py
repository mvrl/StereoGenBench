import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from convert_depth_archives_uint16_m import convert_archive
from depth_archive_utils import DEPTH_CLIPPED_VALUE_COUNT_KEY, DEPTH_INVALID_VALUE_COUNT_KEY, read_depth_archive_metadata


LOGGER = logging.getLogger("render_process_delete")
DEPTH_DIR_PREFERENCES = ("MultiLayerEXR", "FinalImageZDepth", "ZDepth", "Depth")
RGB_DIR_PREFERENCES = ("FinalImage", "RGB", "Color")
FINAL_IMAGE_Z_DEPTH_LAYER = "FinalImageZDepth"
FINAL_IMAGE_Z_DEPTH_R_CHANNEL = f"{FINAL_IMAGE_Z_DEPTH_LAYER}.R"
DEPTH_ARCHIVE_FORMAT_FP32_NPZ = "fp32_npz"
DEPTH_ARCHIVE_FORMAT_FFV1_MKV = "ffv1_mkv"
DEPTH_ROUNDTRIP_VALIDATION_SAMPLE = "sample"
DEFAULT_DEPTH_ROUNDTRIP_VALIDATION_SAMPLE_COUNT = 3
DEPTH_SOURCE_METERS_PER_UNIT = 0.01
UINT16_MAX = int(np.iinfo(np.uint16).max)
_DEPTH_ROUNDTRIP_API = None
_CAMERA_NAME_SUFFIX_PATTERN = re.compile(r"(?:^|_)Cam_(\d+)$", re.IGNORECASE)


def _env_bool(name: str, default: bool = False) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return bool(default)
    return str(raw_value).strip().lower() in {"1", "true", "yes", "on"}


def _short_camera_dir_name(camera_name: str) -> str:
    raw_camera_name = str(camera_name or "").strip()
    suffix_match = _CAMERA_NAME_SUFFIX_PATTERN.search(raw_camera_name)
    if suffix_match:
        try:
            return f"c{int(suffix_match.group(1)):02d}"
        except Exception:
            pass
    sanitized_name = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_camera_name).strip("_")
    if len(sanitized_name) > 12:
        sanitized_name = sanitized_name[:12]
    return sanitized_name or "cam"


def _preferred_rgb_directory_names() -> Tuple[str, ...]:
    if _env_bool("STEREO_OUTPUT_SHORT_RENDER_FOLDERS", False):
        return ("rgb", *RGB_DIR_PREFERENCES)
    return RGB_DIR_PREFERENCES


def _preferred_depth_directory_names() -> Tuple[str, ...]:
    if _env_bool("STEREO_OUTPUT_SHORT_RENDER_FOLDERS", False):
        return ("exr", *DEPTH_DIR_PREFERENCES)
    return DEPTH_DIR_PREFERENCES


def resolve_camera_directory(scene_dir: Path, camera_name: str) -> Path:
    candidate_dirs = [scene_dir / str(camera_name)]
    if _env_bool("STEREO_OUTPUT_SHORT_CAMERA_NAMES", False):
        candidate_dirs.append(scene_dir / _short_camera_dir_name(camera_name))

    seen_paths = set()
    for candidate_dir in candidate_dirs:
        normalized_candidate = str(candidate_dir).lower()
        if normalized_candidate in seen_paths:
            continue
        seen_paths.add(normalized_candidate)
        if path_is_dir(candidate_dir):
            return candidate_dir

    searched_dirs = ", ".join(str(candidate_dir) for candidate_dir in candidate_dirs)
    raise FileNotFoundError(
        f"camera directory does not exist for {camera_name}; searched: {searched_dirs}"
    )


def windows_long_path(path) -> str:
    raw_path = os.fspath(path)
    if os.name != "nt":
        return raw_path
    normalized_path = raw_path.replace("/", "\\")
    if normalized_path.startswith("\\\\?\\"):
        return normalized_path
    if normalized_path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + normalized_path.lstrip("\\")
    if not re.match(r"^[A-Za-z]:\\", normalized_path):
        normalized_path = os.path.abspath(normalized_path).replace("/", "\\")
    return "\\\\?\\" + normalized_path


def long_path(path) -> Path:
    return Path(windows_long_path(path))


def path_is_file(path) -> bool:
    return long_path(path).is_file()


def path_is_dir(path) -> bool:
    return long_path(path).is_dir()


def path_size(path) -> int:
    return long_path(path).stat().st_size


@dataclass
class DepthStageJob:
    camera_name: str
    camera_index: int
    output_stem: str
    output_path: Path
    scratch_dir: Path
    scratch_pattern: str
    start_number: int
    frame_count: int
    scratch_png_files: List[Path]


@dataclass
class CameraPostprocessResult:
    camera_name: str
    errors: List[str]
    depth_stage_job: Optional[DepthStageJob] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compress and clean a rendered stereo scene.")
    parser.add_argument("--scene-dir", required=True, help="Scene output directory.")
    parser.add_argument("--raw-pose", required=True, help="Raw pose JSON exported from UE.")
    parser.add_argument("--left-camera", required=True, help="Left camera directory name.")
    parser.add_argument("--right-camera", required=True, help="Right camera directory name.")
    parser.add_argument("--fps", required=True, type=int, help="Frame rate for RGB video encoding.")
    parser.add_argument("--rgb-crf", default=18, type=int, help="libx264 CRF for RGB MP4.")
    parser.add_argument(
        "--rgb-pix-fmt",
        default="yuv420p",
        help="Output pixel format for libx264, e.g. yuv420p or yuv444p.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable.")
    parser.add_argument("--ffprobe", default="ffprobe", help="ffprobe executable.")
    parser.add_argument("--trajectory-name", default="trajectory.json", help="Trajectory JSON file name.")
    parser.add_argument("--baseline-name", default="baseline.json", help="Baseline JSON file name.")
    parser.add_argument(
        "--depth-archive-format",
        default=DEPTH_ARCHIVE_FORMAT_FP32_NPZ,
        help="Depth archive format. Supported: fp32_npz, ffv1_mkv.",
    )
    parser.add_argument(
        "--depth-roundtrip-validation-mode",
        default=DEPTH_ROUNDTRIP_VALIDATION_SAMPLE,
        help="MKV round-trip validation mode. Supported by the converter: full, sample, none.",
    )
    parser.add_argument(
        "--depth-roundtrip-validation-sample-count",
        default=DEFAULT_DEPTH_ROUNDTRIP_VALIDATION_SAMPLE_COUNT,
        type=int,
        help="Number of frames to validate when MKV round-trip validation mode is sample.",
    )
    parser.add_argument(
        "--depth-scratch-root",
        default="",
        help="Optional high-speed scratch root for temporary uint16 PNG depth frames.",
    )
    parser.add_argument(
        "--depth-meters-per-unit",
        default=0.1,
        type=float,
        help="Meters represented by one uint16 unit in the depth PNG/MKV pipeline.",
    )
    parser.add_argument(
        "--depth-png-compression",
        default=1,
        type=int,
        help="PNG compression level for temporary depth frames.",
    )
    parser.add_argument("--depth-ffv1-level", default=3, type=int, help="FFV1 compression level.")
    parser.add_argument("--depth-ffmpeg-threads", default=8, type=int, help="FFmpeg threads per depth job.")
    parser.add_argument("--depth-ffmpeg-slices", default=16, type=int, help="FFV1 slices per depth job.")
    parser.add_argument(
        "--depth-parallel-encode-workers",
        default=6,
        type=int,
        help="Maximum concurrent FFmpeg depth encodes per scene.",
    )
    parser.add_argument(
        "--parallel-camera-workers",
        default=2,
        type=int,
        help="Maximum concurrent camera post-process workers for fp32_npz depth scenes.",
    )
    parser.add_argument(
        "--depth-keep-scratch-on-failure",
        action="store_true",
        help="Keep staged depth PNG frames when FFmpeg encoding fails.",
    )
    parser.add_argument(
        "--delete-depth-preview-png",
        action="store_true",
        help="Delete preview PNG files in depth folders after depth staging succeeds.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate discovery and metadata generation without writing outputs or deleting files.",
    )
    return parser.parse_args()


def configure_logging(scene_dir: Path) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    log_path = scene_dir / "postprocess.log"

    handlers: List[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def main() -> int:
    args = parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    configure_logging(scene_dir)

    try:
        errors = process_scene(
            scene_dir=scene_dir,
            raw_pose_path=Path(args.raw_pose).resolve(),
            left_camera_name=args.left_camera,
            right_camera_name=args.right_camera,
            fps=args.fps,
            rgb_crf=args.rgb_crf,
            rgb_pixel_format=args.rgb_pix_fmt,
            ffmpeg_path=args.ffmpeg,
            ffprobe_path=args.ffprobe,
            trajectory_name=args.trajectory_name,
            baseline_name=args.baseline_name,
            depth_archive_format=args.depth_archive_format,
            depth_roundtrip_validation_mode=args.depth_roundtrip_validation_mode,
            depth_roundtrip_validation_sample_count=args.depth_roundtrip_validation_sample_count,
            depth_scratch_root=Path(args.depth_scratch_root).resolve() if args.depth_scratch_root else None,
            depth_meters_per_unit=args.depth_meters_per_unit,
            depth_png_compression=args.depth_png_compression,
            depth_ffv1_level=args.depth_ffv1_level,
            depth_ffmpeg_threads=args.depth_ffmpeg_threads,
            depth_ffmpeg_slices=args.depth_ffmpeg_slices,
            depth_parallel_encode_workers=args.depth_parallel_encode_workers,
            parallel_camera_workers=args.parallel_camera_workers,
            depth_keep_scratch_on_failure=args.depth_keep_scratch_on_failure,
            delete_depth_preview_png=args.delete_depth_preview_png,
            dry_run=args.dry_run,
        )
    except Exception:
        LOGGER.exception("Scene post-process crashed.")
        return 1

    if errors:
        for error in errors:
            LOGGER.error(error)
        return 1

    LOGGER.info("Scene post-process completed successfully: %s", scene_dir)
    return 0


def process_scene(
    scene_dir: Path,
    raw_pose_path: Path,
    left_camera_name: str,
    right_camera_name: str,
    fps: int,
    rgb_crf: int,
    rgb_pixel_format: str,
    ffmpeg_path: str,
    ffprobe_path: str,
    trajectory_name: str,
    baseline_name: str,
    depth_archive_format: str,
    depth_roundtrip_validation_mode: str,
    depth_roundtrip_validation_sample_count: int,
    depth_scratch_root: Optional[Path],
    depth_meters_per_unit: float,
    depth_png_compression: int,
    depth_ffv1_level: int,
    depth_ffmpeg_threads: int,
    depth_ffmpeg_slices: int,
    depth_parallel_encode_workers: int,
    parallel_camera_workers: int,
    depth_keep_scratch_on_failure: bool,
    delete_depth_preview_png: bool = False,
    dry_run: bool = False,
) -> List[str]:
    depth_archive_format = str(depth_archive_format).strip().lower()
    if depth_archive_format not in (DEPTH_ARCHIVE_FORMAT_FP32_NPZ, DEPTH_ARCHIVE_FORMAT_FFV1_MKV):
        raise ValueError(f"Unsupported depth archive format: {depth_archive_format}")
    depth_roundtrip_validation_mode = str(depth_roundtrip_validation_mode).strip().lower()
    depth_roundtrip_validation_sample_count = max(0, int(depth_roundtrip_validation_sample_count))

    raw_pose = load_raw_pose(raw_pose_path)
    camera_entries = get_camera_entries(raw_pose)
    write_metadata(
        raw_pose=raw_pose,
        camera_entries=camera_entries,
        left_camera_name=left_camera_name,
        right_camera_name=right_camera_name,
        trajectory_path=scene_dir / trajectory_name,
        baseline_path=scene_dir / baseline_name,
        dry_run=dry_run,
    )

    errors: List[str] = []
    use_parallel_camera_workers = (
        len(camera_entries) > 1
        and max(1, int(parallel_camera_workers)) > 1
    )
    if use_parallel_camera_workers:
        worker_count = min(len(camera_entries), max(1, int(parallel_camera_workers)))
        LOGGER.info(
            "Processing %d camera(s) in parallel for %s post-process (workers=%d).",
            len(camera_entries),
            depth_archive_format,
            worker_count,
        )
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_camera_name = {
                executor.submit(
                    process_camera_outputs,
                    scene_dir,
                    camera_entry,
                    left_camera_name,
                    right_camera_name,
                    fps,
                    rgb_crf,
                    rgb_pixel_format,
                    ffmpeg_path,
                    ffprobe_path,
                    depth_archive_format,
                    depth_scratch_root,
                    depth_meters_per_unit,
                    depth_png_compression,
                    depth_ffv1_level,
                    depth_ffmpeg_threads,
                    depth_ffmpeg_slices,
                    depth_roundtrip_validation_mode,
                    depth_roundtrip_validation_sample_count,
                    depth_keep_scratch_on_failure,
                    delete_depth_preview_png,
                    dry_run,
                    False,
                ): str(camera_entry.get("camera_name", "camera"))
                for camera_entry in camera_entries
            }
            for future in as_completed(future_to_camera_name):
                camera_name = future_to_camera_name[future]
                try:
                    result = future.result()
                except Exception as exc:
                    LOGGER.exception("%s camera post-process crashed.", camera_name)
                    errors.append(f"{camera_name}: camera post-process crashed: {exc}")
                    continue
                errors.extend(result.errors)
    else:
        for camera_entry in camera_entries:
            result = process_camera_outputs(
                scene_dir,
                camera_entry,
                left_camera_name,
                right_camera_name,
                fps,
                rgb_crf,
                rgb_pixel_format,
                ffmpeg_path,
                ffprobe_path,
                depth_archive_format,
                depth_scratch_root,
                depth_meters_per_unit,
                depth_png_compression,
                depth_ffv1_level,
                depth_ffmpeg_threads,
                depth_ffmpeg_slices,
                depth_roundtrip_validation_mode,
                depth_roundtrip_validation_sample_count,
                depth_keep_scratch_on_failure,
                delete_depth_preview_png,
                dry_run,
                False,
            )
            errors.extend(result.errors)

    if errors:
        return errors

    return errors


def process_camera_outputs(
    scene_dir: Path,
    camera_entry: Dict[str, object],
    left_camera_name: str,
    right_camera_name: str,
    fps: int,
    rgb_crf: int,
    rgb_pixel_format: str,
    ffmpeg_path: str,
    ffprobe_path: str,
    depth_archive_format: str,
    depth_scratch_root: Optional[Path],
    depth_meters_per_unit: float,
    depth_png_compression: int,
    depth_ffv1_level: int,
    depth_ffmpeg_threads: int,
    depth_ffmpeg_slices: int,
    depth_roundtrip_validation_mode: str,
    depth_roundtrip_validation_sample_count: int,
    depth_keep_scratch_on_failure: bool,
    delete_depth_preview_png: bool,
    dry_run: bool,
    keep_render_source_files: bool = False,
) -> CameraPostprocessResult:
    camera_name = str(camera_entry["camera_name"])
    camera_index = int(camera_entry["camera_index"])
    output_stem = camera_output_stem(
        camera_name=camera_name,
        camera_index=camera_index,
        left_camera_name=left_camera_name,
        right_camera_name=right_camera_name,
    )
    try:
        camera_dir = resolve_camera_directory(scene_dir, camera_name)
    except Exception as exc:
        return CameraPostprocessResult(
            camera_name=camera_name,
            errors=[f"{camera_name}: {exc}"],
        )

    errors: List[str] = []
    depth_stage_job: Optional[DepthStageJob] = None

    try:
        rgb_dir = resolve_rgb_directory(camera_dir)
        process_video(
            png_files=discover_sequence_files(rgb_dir, ".png"),
            output_path=scene_dir / f"{output_stem}_rgb.mp4",
            fps=fps,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            crf=rgb_crf,
            pixel_format=rgb_pixel_format,
            dry_run=dry_run,
            delete_source_files=not bool(keep_render_source_files),
        )
    except Exception as exc:
        LOGGER.exception("%s RGB compression failed.", camera_name)
        errors.append(f"{camera_name}: RGB compression failed: {exc}")

    try:
        depth_dir = resolve_depth_directory(camera_dir)
        exr_files = discover_sequence_files(depth_dir, ".exr")
        if depth_archive_format == DEPTH_ARCHIVE_FORMAT_FP32_NPZ:
            process_depth_fp32_archive(
                exr_files=exr_files,
                output_path=scene_dir / f"{output_stem}_depth.npz",
                delete_preview_png=delete_depth_preview_png,
                dry_run=dry_run,
                delete_source_files=not bool(keep_render_source_files),
            )
        else:
            process_depth_ffv1_archive(
                exr_files=exr_files,
                scene_dir=scene_dir,
                camera_name=camera_name,
                camera_index=camera_index,
                output_stem=output_stem,
                output_path=scene_dir / f"{output_stem}_depth.mkv",
                scratch_root=depth_scratch_root,
                meters_per_unit=depth_meters_per_unit,
                png_compression=depth_png_compression,
                ffmpeg_path=ffmpeg_path,
                ffprobe_path=ffprobe_path,
                fps=fps,
                ffv1_level=depth_ffv1_level,
                ffmpeg_threads=depth_ffmpeg_threads,
                ffmpeg_slices=depth_ffmpeg_slices,
                roundtrip_validation_mode=depth_roundtrip_validation_mode,
                roundtrip_validation_sample_count=depth_roundtrip_validation_sample_count,
                keep_scratch_on_failure=depth_keep_scratch_on_failure,
                delete_preview_png=delete_depth_preview_png,
                dry_run=dry_run,
                keep_render_source_files=bool(keep_render_source_files),
            )
    except Exception as exc:
        LOGGER.exception("%s depth compression failed.", camera_name)
        errors.append(f"{camera_name}: depth compression failed: {exc}")

    return CameraPostprocessResult(
        camera_name=camera_name,
        errors=errors,
        depth_stage_job=depth_stage_job,
    )


def process_video(
    png_files: Sequence[Path],
    output_path: Path,
    fps: int,
    ffmpeg_path: str,
    ffprobe_path: str,
    crf: int = 18,
    pixel_format: str = "yuv420p",
    dry_run: bool = False,
    delete_source_files: bool = True,
) -> None:
    if not png_files:
        raise FileNotFoundError("No PNG frames were found for RGB encoding.")

    sequence_pattern, start_number = build_sequence_pattern(png_files)
    LOGGER.info("Encoding RGB video: %s", output_path)

    if dry_run:
        LOGGER.info("Dry-run enabled; skip ffmpeg and PNG deletion.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(start_number),
        "-i",
        sequence_pattern,
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        "-pix_fmt",
        pixel_format,
        str(output_path),
    ]
    run_subprocess(command, "ffmpeg RGB encoding")
    verify_video_file(output_path, ffprobe_path)
    if delete_source_files:
        delete_files(png_files)
        LOGGER.info("RGB video ready and PNG frames deleted: %s", output_path)
    else:
        LOGGER.info("RGB video ready and PNG frames retained: %s", output_path)


def process_depth_fp32_archive(
    exr_files: Sequence[Path],
    output_path: Path,
    delete_preview_png: bool = False,
    dry_run: bool = False,
    delete_source_files: bool = True,
) -> None:
    if not exr_files:
        raise FileNotFoundError("No EXR frames were found for fp32 depth compression.")

    LOGGER.info("Encoding fp32 depth archive: %s", output_path)
    frame_numbers = np.asarray([extract_frame_number(path) for path in exr_files], dtype=np.int32)

    if dry_run:
        for exr_path in exr_files[: min(3, len(exr_files))]:
            _ = read_depth_frame(exr_path)
        LOGGER.info("Dry-run enabled; verified EXR readability on sample frames only.")
        return

    depth_frames = [read_depth_frame(exr_path) for exr_path in exr_files]
    frame_shape = depth_frames[0].shape
    for depth_frame in depth_frames[1:]:
        if depth_frame.shape != frame_shape:
            raise ValueError(f"Depth frame shape mismatch: {depth_frame.shape} != {frame_shape}")

    stacked_depth = np.stack(depth_frames, axis=0).astype(np.float32, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, depth=stacked_depth, frame_numbers=frame_numbers)
    verify_npz_file(output_path, stacked_depth.shape)
    if delete_source_files:
        delete_files(exr_files)

    if delete_preview_png and delete_source_files:
        preview_pngs = discover_sequence_files(exr_files[0].parent, ".png")
        if preview_pngs:
            delete_files(preview_pngs)

    if delete_source_files:
        LOGGER.info("FP32 depth archive ready and EXR frames deleted: %s", output_path)
    else:
        LOGGER.info("FP32 depth archive ready and EXR frames retained: %s", output_path)


def process_depth_ffv1_archive(
    exr_files: Sequence[Path],
    scene_dir: Path,
    camera_name: str,
    camera_index: int,
    output_stem: str,
    output_path: Path,
    scratch_root: Optional[Path],
    meters_per_unit: float,
    png_compression: int,
    ffmpeg_path: str,
    ffprobe_path: str,
    fps: int,
    ffv1_level: int,
    ffmpeg_threads: int,
    ffmpeg_slices: int,
    roundtrip_validation_mode: str,
    roundtrip_validation_sample_count: int,
    keep_scratch_on_failure: bool,
    delete_preview_png: bool = False,
    dry_run: bool = False,
    keep_render_source_files: bool = False,
) -> None:
    staging_fp32_npz_path = scene_dir / f"{output_stem}_depth_fp32_staging.npz"

    process_depth_fp32_archive(
        exr_files=exr_files,
        output_path=staging_fp32_npz_path,
        delete_preview_png=delete_preview_png,
        dry_run=dry_run,
        delete_source_files=not bool(keep_render_source_files),
    )
    try:
        convert_depth_archive_to_mkv(
            input_path=staging_fp32_npz_path,
            scene_dir=scene_dir,
            camera_name=camera_name,
            camera_index=camera_index,
            output_stem=output_stem,
            output_path=output_path,
            scratch_root=scratch_root,
            meters_per_unit=meters_per_unit,
            png_compression=png_compression,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            fps=fps,
            ffv1_level=ffv1_level,
            ffmpeg_threads=ffmpeg_threads,
            ffmpeg_slices=ffmpeg_slices,
            roundtrip_validation_mode=roundtrip_validation_mode,
            roundtrip_validation_sample_count=roundtrip_validation_sample_count,
            keep_scratch_on_failure=keep_scratch_on_failure,
            dry_run=dry_run,
        )
    finally:
        if not dry_run and staging_fp32_npz_path.exists():
            try:
                staging_fp32_npz_path.unlink()
            except Exception:
                pass


def convert_depth_archive_to_mkv(
    input_path: Path,
    scene_dir: Path,
    camera_name: str,
    camera_index: int,
    output_stem: str,
    output_path: Path,
    scratch_root: Optional[Path],
    meters_per_unit: float,
    png_compression: int,
    ffmpeg_path: str,
    ffprobe_path: str,
    fps: int,
    ffv1_level: int,
    ffmpeg_threads: int,
    ffmpeg_slices: int,
    roundtrip_validation_mode: str,
    roundtrip_validation_sample_count: int,
    keep_scratch_on_failure: bool,
    dry_run: bool = False,
) -> None:
    if not path_is_file(input_path) and not dry_run:
        raise FileNotFoundError(f"Depth staging archive does not exist: {input_path}")

    if dry_run:
        _load_depth_roundtrip_api()
        LOGGER.info("Dry-run enabled; validated FFV1 roundtrip tool availability for %s.", output_path)
        return

    encoding_config_cls, convert_depth_file = _load_depth_roundtrip_api()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = scene_dir / f"{output_stem}_depth_report.json"
    roundtrip_config = encoding_config_cls(
        mode="log",
        log_min_depth_m=0.1,
        log_max_depth_m=5000.0,
    )
    report, _frame_numbers = convert_depth_file(
        input_path,
        array_key="depth",
        meters_per_unit=DEPTH_SOURCE_METERS_PER_UNIT,
        config=roundtrip_config,
        output_mkv=output_path,
        preview_path=None,
        report_path=report_path,
        frame_index=None,
        validation_mode=roundtrip_validation_mode,
        validation_sample_count=roundtrip_validation_sample_count,
    )
    LOGGER.info(
        "Depth MKV ready via roundtrip tool | output=%s | camera=%s | source_meters_per_unit=%.4f | "
        "encoding=%s | clipped_pct=%.6f | invalid=%d | codec=%s | pix_fmt=%s | "
        "validation=%s | validated_frames=%d | decoded_frames=%d | lossless=%s",
        output_path,
        camera_name,
        DEPTH_SOURCE_METERS_PER_UNIT,
        report.encoding,
        report.clipped_percentage,
        report.invalid_pixels,
        report.codec,
        report.pixel_format,
        getattr(report, "validation_mode", roundtrip_validation_mode),
        int(getattr(report, "validated_frame_count", 0)),
        int(getattr(report, "decoded_frame_count", 0)),
        getattr(report, "lossless_uint16_roundtrip", None),
    )


def _load_depth_roundtrip_api():
    global _DEPTH_ROUNDTRIP_API
    if _DEPTH_ROUNDTRIP_API is not None:
        return _DEPTH_ROUNDTRIP_API

    for tools_dir in _candidate_depth_roundtrip_tool_dirs():
        if tools_dir is None:
            continue
        candidate_dir = Path(tools_dir)
        module_path = candidate_dir / "depth_npz_ffv1_roundtrip.py"
        if not module_path.is_file():
            continue
        if str(candidate_dir) not in sys.path:
            sys.path.insert(0, str(candidate_dir))
        from depth_npz_ffv1_roundtrip import EncodingConfig, convert_depth_file

        _DEPTH_ROUNDTRIP_API = (EncodingConfig, convert_depth_file)
        return _DEPTH_ROUNDTRIP_API

    raise RuntimeError(
        "Could not locate depth_npz_ffv1_roundtrip.py. "
        "Use the release-local tools directory or set STEREO_DATASET_TOOLS_DIR explicitly."
    )


def _candidate_depth_roundtrip_tool_dirs() -> List[Path]:
    repo_root = Path(__file__).resolve().parent.parent
    configured_tools_dir = os.environ.get("STEREO_DATASET_TOOLS_DIR", "").strip()
    candidates = []
    if configured_tools_dir:
        candidates.append(Path(configured_tools_dir))
    candidates.append(repo_root / "tools")

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        normalized_candidate = str(candidate)
        if normalized_candidate in seen:
            continue
        seen.add(normalized_candidate)
        unique_candidates.append(candidate)
    return unique_candidates


def stage_depth_archive_from_uint16_npz(
    archive_path: Path,
    scene_dir: Path,
    camera_name: str,
    camera_index: int,
    output_stem: str,
    output_path: Path,
    scratch_root: Optional[Path],
    png_compression: int = 1,
    dry_run: bool = False,
) -> DepthStageJob:
    if not path_is_file(archive_path) and not dry_run:
        raise FileNotFoundError(f"Converted uint16 depth archive does not exist: {archive_path}")

    LOGGER.info("Staging uint16 depth PNG sequence from archive: %s", archive_path)

    if dry_run:
        frame_numbers = np.asarray([0], dtype=np.int32)
        scratch_dir = build_depth_scratch_directory(scene_dir, scratch_root)
        scratch_prefix = f"cam{int(camera_index):02d}"
        scratch_png_files = [scratch_dir / f"{scratch_prefix}_0000.png"]
        return DepthStageJob(
            camera_name=camera_name,
            camera_index=camera_index,
            output_stem=output_stem,
            output_path=output_path,
            scratch_dir=scratch_dir,
            scratch_pattern=str(scratch_dir / f"{scratch_prefix}_%04d.png"),
            start_number=0,
            frame_count=1,
            scratch_png_files=scratch_png_files,
        )

    with np.load(windows_long_path(archive_path), allow_pickle=False) as payload:
        metadata = read_depth_archive_metadata(payload)
        if bool(metadata.get("is_legacy", True)):
            raise RuntimeError(f"Expected uint16-meter depth archive, found legacy payload: {archive_path}")
        if str(metadata.get("storage_unit", "")) != "m":
            raise RuntimeError(f"Expected meter depth archive, found {metadata.get('storage_unit')}: {archive_path}")
        depth_payload = np.asarray(payload["depth"])
        if str(depth_payload.dtype) != "uint16":
            raise RuntimeError(f"Expected uint16 depth archive, found {depth_payload.dtype}: {archive_path}")
        if depth_payload.ndim != 3:
            raise RuntimeError(f"Expected depth archive shape (frames, h, w), found {depth_payload.shape}: {archive_path}")
        if "frame_numbers" in payload.files:
            frame_numbers = np.asarray(payload["frame_numbers"], dtype=np.int32)
        else:
            frame_numbers = np.arange(depth_payload.shape[0], dtype=np.int32)
        invalid_value_count = int(payload[DEPTH_INVALID_VALUE_COUNT_KEY].item()) if DEPTH_INVALID_VALUE_COUNT_KEY in payload.files else 0
        clipped_value_count = int(payload[DEPTH_CLIPPED_VALUE_COUNT_KEY].item()) if DEPTH_CLIPPED_VALUE_COUNT_KEY in payload.files else 0

    scratch_dir = build_depth_scratch_directory(scene_dir, scratch_root)
    scratch_prefix = f"cam{int(camera_index):02d}"
    scratch_png_files = [
        scratch_dir / f"{scratch_prefix}_{int(frame_number):04d}.png"
        for frame_number in frame_numbers
    ]
    scratch_dir.mkdir(parents=True, exist_ok=True)

    for encoded_frame, png_path in zip(depth_payload, scratch_png_files):
        write_uint16_png_frame(png_path, encoded_frame, compression_level=png_compression)

    verify_png_sequence(scratch_png_files)
    LOGGER.info(
        "Depth PNG staging ready from uint16 archive | output=%s | scratch_dir=%s | frames=%d | invalid=%d | clipped=%d",
        output_path,
        scratch_dir,
        len(scratch_png_files),
        invalid_value_count,
        clipped_value_count,
    )
    return DepthStageJob(
        camera_name=camera_name,
        camera_index=camera_index,
        output_stem=output_stem,
        output_path=output_path,
        scratch_dir=scratch_dir,
        scratch_pattern=str(scratch_dir / f"{scratch_prefix}_%04d.png"),
        start_number=int(frame_numbers[0]),
        frame_count=len(frame_numbers),
        scratch_png_files=scratch_png_files,
    )


def stage_depth_frames(
    exr_files: Sequence[Path],
    scene_dir: Path,
    camera_name: str,
    camera_index: int,
    output_stem: str,
    output_path: Path,
    scratch_root: Optional[Path],
    meters_per_unit: float,
    png_compression: int = 1,
    delete_preview_png: bool = False,
    dry_run: bool = False,
) -> DepthStageJob:
    if not exr_files:
        raise FileNotFoundError("No EXR frames were found for depth staging.")

    LOGGER.info("Staging uint16 depth PNG sequence: %s", output_path)
    frame_numbers = np.asarray([extract_frame_number(path) for path in exr_files], dtype=np.int32)
    scratch_dir = build_depth_scratch_directory(scene_dir, scratch_root)
    scratch_prefix = f"cam{int(camera_index):02d}"
    scratch_png_files = [
        scratch_dir / f"{scratch_prefix}_{int(frame_number):04d}.png"
        for frame_number in frame_numbers
    ]

    if dry_run:
        for exr_path in exr_files[: min(3, len(exr_files))]:
            depth_frame = read_depth_frame(exr_path)
            _encode_depth_frame_to_uint16(depth_frame, meters_per_unit)
        LOGGER.info("Dry-run enabled; verified EXR readability and uint16 conversion on sample frames only.")
        return DepthStageJob(
            camera_name=camera_name,
            camera_index=camera_index,
            output_stem=output_stem,
            output_path=output_path,
            scratch_dir=scratch_dir,
            scratch_pattern=str(scratch_dir / f"{scratch_prefix}_%04d.png"),
            start_number=int(frame_numbers[0]),
            frame_count=len(frame_numbers),
            scratch_png_files=scratch_png_files,
        )

    scratch_dir.mkdir(parents=True, exist_ok=True)
    expected_shape: Optional[Tuple[int, int]] = None
    invalid_value_count = 0
    clipped_value_count = 0

    for exr_path, png_path in zip(exr_files, scratch_png_files):
        depth_frame = read_depth_frame(exr_path)
        if expected_shape is None:
            expected_shape = tuple(depth_frame.shape)
        elif tuple(depth_frame.shape) != expected_shape:
            raise ValueError(f"Depth frame shape mismatch: {depth_frame.shape} != {expected_shape}")

        encoded_frame, frame_invalid_count, frame_clipped_count = _encode_depth_frame_to_uint16(
            depth_frame,
            meters_per_unit,
        )
        invalid_value_count += frame_invalid_count
        clipped_value_count += frame_clipped_count
        write_uint16_png_frame(png_path, encoded_frame, compression_level=png_compression)

    verify_png_sequence(scratch_png_files)
    delete_files(exr_files)

    if delete_preview_png:
        preview_pngs = discover_sequence_files(exr_files[0].parent, ".png")
        if preview_pngs:
            delete_files(preview_pngs)

    LOGGER.info(
        "Depth PNG staging ready | output=%s | scratch_dir=%s | frames=%d | invalid=%d | clipped=%d",
        output_path,
        scratch_dir,
        len(scratch_png_files),
        invalid_value_count,
        clipped_value_count,
    )
    return DepthStageJob(
        camera_name=camera_name,
        camera_index=camera_index,
        output_stem=output_stem,
        output_path=output_path,
        scratch_dir=scratch_dir,
        scratch_pattern=str(scratch_dir / f"{scratch_prefix}_%04d.png"),
        start_number=int(frame_numbers[0]),
        frame_count=len(frame_numbers),
        scratch_png_files=scratch_png_files,
    )


def build_depth_scratch_directory(scene_dir: Path, scratch_root: Optional[Path]) -> Path:
    if scratch_root is None:
        return scene_dir / "_depth_png_scratch"

    scene_hash = hashlib.sha1(str(scene_dir).encode("utf-8")).hexdigest()[:12]
    scene_token = scene_dir.name
    return scratch_root / f"{scene_token}_{scene_hash}"


def encode_depth_archives(
    jobs: Sequence[DepthStageJob],
    fps: int,
    ffmpeg_path: str,
    ffprobe_path: str,
    ffv1_level: int,
    ffmpeg_threads: int,
    ffmpeg_slices: int,
    parallel_workers: int,
    meters_per_unit: float,
    keep_scratch_on_failure: bool,
    dry_run: bool = False,
) -> None:
    if not jobs:
        return

    LOGGER.info(
        "Encoding %d depth archive(s) to FFV1 MKV in parallel (workers=%d).",
        len(jobs),
        max(1, int(parallel_workers)),
    )
    if dry_run:
        LOGGER.info("Dry-run enabled; skip FFV1 encoding and scratch cleanup.")
        return

    failures: List[str] = []
    with ThreadPoolExecutor(max_workers=max(1, int(parallel_workers))) as executor:
        future_to_job = {
            executor.submit(
                encode_single_depth_archive,
                job,
                fps,
                ffmpeg_path,
                ffprobe_path,
                ffv1_level,
                ffmpeg_threads,
                ffmpeg_slices,
                meters_per_unit,
            ): job
            for job in jobs
        }
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            try:
                future.result()
            except Exception as exc:
                failures.append(f"{job.camera_name}: {exc}")

    if failures:
        if not keep_scratch_on_failure:
            delete_depth_scratch_pngs(jobs)
        raise RuntimeError("; ".join(failures))

    delete_depth_scratch_pngs(jobs)
    remove_empty_scratch_directories(jobs)
    LOGGER.info("All depth MKV archives are ready; scratch PNG frames deleted.")


def encode_single_depth_archive(
    job: DepthStageJob,
    fps: int,
    ffmpeg_path: str,
    ffprobe_path: str,
    ffv1_level: int,
    ffmpeg_threads: int,
    ffmpeg_slices: int,
    meters_per_unit: float,
) -> None:
    LOGGER.info("Starting FFV1 depth encode: %s", job.output_path)
    job.output_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_depth_ffmpeg_command(
        job=job,
        fps=fps,
        ffmpeg_path=ffmpeg_path,
        ffv1_level=ffv1_level,
        ffmpeg_threads=ffmpeg_threads,
        ffmpeg_slices=ffmpeg_slices,
        meters_per_unit=meters_per_unit,
    )
    run_subprocess(command, f"ffmpeg depth encoding for {job.camera_name}")
    verify_video_file(
        job.output_path,
        ffprobe_path,
        expected_codec="ffv1",
        expected_pixel_format="gray16le",
    )
    verify_depth_video_scale_metadata(job.output_path, ffprobe_path, meters_per_unit)
    LOGGER.info("Depth MKV ready: %s", job.output_path)


def build_depth_ffmpeg_command(
    job: DepthStageJob,
    fps: int,
    ffmpeg_path: str,
    ffv1_level: int,
    ffmpeg_threads: int,
    ffmpeg_slices: int,
    meters_per_unit: float,
) -> List[str]:
    return [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(job.start_number),
        "-i",
        job.scratch_pattern,
        "-c:v",
        "ffv1",
        "-level",
        str(ffv1_level),
        "-threads",
        str(ffmpeg_threads),
        "-slices",
        str(ffmpeg_slices),
        "-pix_fmt",
        "gray16le",
        "-g",
        "1",
        "-metadata:s:v:0",
        "depth_unit=m",
        "-metadata:s:v:0",
        f"depth_meters_per_unit={meters_per_unit:.8f}",
        "-metadata:s:v:0",
        f"depth_frame_count={job.frame_count}",
        str(job.output_path),
    ]


def delete_depth_scratch_pngs(jobs: Sequence[DepthStageJob]) -> None:
    for job in jobs:
        delete_files(job.scratch_png_files)


def remove_empty_scratch_directories(jobs: Sequence[DepthStageJob]) -> None:
    unique_dirs = []
    seen = set()
    for job in jobs:
        scratch_dir = job.scratch_dir
        if scratch_dir in seen:
            continue
        seen.add(scratch_dir)
        unique_dirs.append(scratch_dir)

    for scratch_dir in unique_dirs:
        try:
            scratch_dir.rmdir()
        except Exception:
            continue


def verify_png_sequence(files: Sequence[Path]) -> None:
    if not files:
        raise RuntimeError("Temporary depth PNG sequence is empty.")
    for path in files:
        if not path_is_file(path) or path_size(path) <= 0:
            raise RuntimeError(f"Temporary depth PNG is missing or empty: {path}")


def _encode_depth_frame_to_uint16(
    depth_frame_cm: np.ndarray,
    meters_per_unit: float,
) -> Tuple[np.ndarray, int, int]:
    if meters_per_unit <= 0.0:
        raise ValueError("meters_per_unit must be positive")

    depth_frame_cm = np.asarray(depth_frame_cm, dtype=np.float32)
    depth_frame_m = depth_frame_cm / 100.0
    invalid_mask = ~np.isfinite(depth_frame_m)
    if np.any(invalid_mask):
        depth_frame_m = depth_frame_m.copy()
        depth_frame_m[invalid_mask] = 0.0

    quantized_units = np.rint(depth_frame_m / float(meters_per_unit))
    clipped_mask = (quantized_units < 0.0) | (quantized_units > float(UINT16_MAX))
    quantized_units = np.clip(quantized_units, 0.0, float(UINT16_MAX))
    encoded_depth = quantized_units.astype(np.uint16)
    return encoded_depth, int(np.count_nonzero(invalid_mask)), int(np.count_nonzero(clipped_mask))


def write_uint16_png_frame(path: Path, frame_uint16: np.ndarray, compression_level: int = 1) -> None:
    frame_uint16 = np.asarray(frame_uint16, dtype=np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import cv2

        success = cv2.imwrite(
            windows_long_path(path),
            frame_uint16,
            [cv2.IMWRITE_PNG_COMPRESSION, max(0, min(9, int(compression_level)))],
        )
        if not success:
            raise RuntimeError(f"cv2.imwrite returned False for {path}")
        return
    except Exception:
        pass

    try:
        import imageio.v3 as iio

        iio.imwrite(windows_long_path(path), frame_uint16, extension=".png")
        return
    except Exception:
        pass

    try:
        from PIL import Image

        Image.fromarray(frame_uint16, mode="I;16").save(
            windows_long_path(path),
            format="PNG",
            compress_level=max(0, min(9, int(compression_level))),
        )
        return
    except Exception as exc:
        raise RuntimeError(f"Unable to write uint16 PNG frame {path}: {exc}") from exc


def calculate_baseline(
    raw_pose: dict,
    camera_entries: Sequence[dict],
    left_camera_name: str,
    right_camera_name: str,
) -> dict:
    if len(camera_entries) < 2:
        raise ValueError("At least two cameras are required to calculate baselines.")

    cumulative_offsets_cm = raw_pose.get("cumulative_offsets_cm") or []
    offsets_available = len(cumulative_offsets_cm) == len(camera_entries)
    baseline_offsets = cumulative_offsets_cm if offsets_available else []
    indexed_frames = build_indexed_frames(camera_entries)
    common_frames = common_frame_numbers(indexed_frames)
    reference_frame = common_frames[0] if common_frames else None

    adjacent_pairs = []
    pairwise_pairs = []
    baseline_values = []

    for camera_index in range(len(camera_entries) - 1):
        baseline_cm = calculate_pairwise_baseline_cm(
                camera_entries[camera_index],
                camera_entries[camera_index + 1],
                baseline_offsets,
                indexed_frames,
                reference_frame,
            )
        adjacent_pairs.append(
            {
                "camera_a": camera_entries[camera_index]["camera_name"],
                "camera_b": camera_entries[camera_index + 1]["camera_name"],
                "camera_index_a": camera_entries[camera_index]["camera_index"],
                "camera_index_b": camera_entries[camera_index + 1]["camera_index"],
                "baseline_cm": baseline_cm,
            }
        )

    for left_index in range(len(camera_entries) - 1):
        for right_index in range(left_index + 1, len(camera_entries)):
            baseline_cm = calculate_pairwise_baseline_cm(
                camera_entries[left_index],
                camera_entries[right_index],
                baseline_offsets,
                indexed_frames,
                reference_frame,
            )
            baseline_values.append(baseline_cm)
            pairwise_pairs.append(
                {
                    "camera_a": camera_entries[left_index]["camera_name"],
                    "camera_b": camera_entries[right_index]["camera_name"],
                    "camera_index_a": camera_entries[left_index]["camera_index"],
                    "camera_index_b": camera_entries[right_index]["camera_index"],
                    "baseline_cm": baseline_cm,
                }
            )

    return {
        "scene_label": raw_pose["scene_label"],
        "scene_index": raw_pose["scene_index"],
        "unit": "cm",
        "camera_count": len(camera_entries),
        "character": dict(raw_pose.get("character") or {}),
        "camera_intrinsics": dict(raw_pose.get("camera_intrinsics") or {}),
        "baseline_sampling": dict(raw_pose.get("baseline_sampling") or {}),
        "primary_stereo_pair": {
            "left_camera": left_camera_name,
            "right_camera": right_camera_name,
        },
        "is_rigid_rig": True,
        "method": "cumulative_offsets_cm" if offsets_available else "reference_frame_euclidean_distance_cm",
        "reference_frame": reference_frame,
        "adjacent_baselines_cm": [item["baseline_cm"] for item in adjacent_pairs],
        "adjacent_pairs": adjacent_pairs,
        "pair_count": len(pairwise_pairs),
        "pairwise_pairs": pairwise_pairs,
        "summary": {
            "min_cm": float(min(baseline_values)),
            "max_cm": float(max(baseline_values)),
            "mean_cm": float(np.mean(np.asarray(baseline_values, dtype=np.float64))),
            "std_cm": float(np.std(np.asarray(baseline_values, dtype=np.float64))),
        },
    }


def write_metadata(
    raw_pose: dict,
    camera_entries: Sequence[dict],
    left_camera_name: str,
    right_camera_name: str,
    trajectory_path: Path,
    baseline_path: Path,
    dry_run: bool = False,
) -> None:
    trajectory = build_trajectory(
        raw_pose=raw_pose,
        camera_entries=camera_entries,
        left_camera_name=left_camera_name,
        right_camera_name=right_camera_name,
    )
    baseline = calculate_baseline(
        raw_pose=raw_pose,
        camera_entries=camera_entries,
        left_camera_name=left_camera_name,
        right_camera_name=right_camera_name,
    )

    if dry_run:
        LOGGER.info("Dry-run enabled; metadata JSON will not be written.")
        return

    write_json(trajectory_path, trajectory)
    write_json(baseline_path, baseline)
    LOGGER.info("Metadata written: %s | %s", trajectory_path, baseline_path)


def build_trajectory(
    raw_pose: dict,
    camera_entries: Sequence[dict],
    left_camera_name: str,
    right_camera_name: str,
) -> dict:
    indexed_frames = build_indexed_frames(camera_entries)
    common_frames = common_frame_numbers(indexed_frames)
    if not common_frames:
        raise ValueError("No common frame numbers exist across the camera rig.")

    return {
        "scene_label": raw_pose["scene_label"],
        "scene_index": raw_pose["scene_index"],
        "map_name": raw_pose["map_name"],
        "character": dict(raw_pose.get("character") or {}),
        "unit": "cm",
        "rotation_representation": "quaternion_xyzw",
        "camera_count": len(camera_entries),
        "primary_stereo_pair": {
            "left_camera": left_camera_name,
            "right_camera": right_camera_name,
        },
        "camera_order": [
            {
                "camera_name": camera_entry["camera_name"],
                "camera_index": camera_entry["camera_index"],
                "output_stem": camera_output_stem(
                    camera_name=camera_entry["camera_name"],
                    camera_index=camera_entry["camera_index"],
                    left_camera_name=left_camera_name,
                    right_camera_name=right_camera_name,
                ),
            }
            for camera_entry in camera_entries
        ],
        "frames": [
            {
                "frame": int(frame_number),
                "camera_poses": [
                    {
                        "camera_name": camera_entry["camera_name"],
                        "camera_index": camera_entry["camera_index"],
                        "translation_cm": indexed_frames[camera_entry["camera_name"]][frame_number]["location_cm"],
                        "rotation_deg": indexed_frames[camera_entry["camera_name"]][frame_number]["rotation_deg"],
                        "quaternion_xyzw": indexed_frames[camera_entry["camera_name"]][frame_number]["quaternion_xyzw"],
                    }
                    for camera_entry in camera_entries
                ],
            }
            for frame_number in common_frames
        ],
    }


def get_camera_entries(raw_pose: dict) -> List[dict]:
    camera_entries = []
    for camera_name, camera_payload in raw_pose.get("cameras", {}).items():
        camera_entries.append(
            {
                "camera_name": camera_name,
                "camera_index": int(camera_payload.get("camera_index", len(camera_entries))),
                "frames": list(camera_payload.get("frames", [])),
            }
        )
    camera_entries.sort(key=lambda item: (item["camera_index"], item["camera_name"]))
    return camera_entries


def build_indexed_frames(camera_entries: Sequence[dict]) -> Dict[str, Dict[int, dict]]:
    indexed = {}
    for camera_entry in camera_entries:
        indexed[camera_entry["camera_name"]] = index_frames_by_number(camera_entry["frames"])
    return indexed


def common_frame_numbers(indexed_frames: Dict[str, Dict[int, dict]]) -> List[int]:
    frame_sets = [set(camera_frames.keys()) for camera_frames in indexed_frames.values() if camera_frames]
    if not frame_sets:
        return []
    return sorted(set.intersection(*frame_sets))


def calculate_pairwise_baseline_cm(
    camera_a: dict,
    camera_b: dict,
    cumulative_offsets_cm: Sequence[float],
    indexed_frames: Dict[str, Dict[int, dict]],
    reference_frame: Optional[int],
) -> float:
    if cumulative_offsets_cm:
        return float(
            abs(
                float(cumulative_offsets_cm[camera_b["camera_index"]])
                - float(cumulative_offsets_cm[camera_a["camera_index"]])
            )
        )

    if reference_frame is None:
        raise ValueError("No reference frame is available to estimate the baseline.")

    location_a = indexed_frames[camera_a["camera_name"]][reference_frame]["location_cm"]
    location_b = indexed_frames[camera_b["camera_name"]][reference_frame]["location_cm"]
    return euclidean_distance_cm(location_a, location_b)


def euclidean_distance_cm(location_a: dict, location_b: dict) -> float:
    return float(
        math.sqrt(
            ((location_a["x"] - location_b["x"]) ** 2)
            + ((location_a["y"] - location_b["y"]) ** 2)
            + ((location_a["z"] - location_b["z"]) ** 2)
        )
    )


def camera_output_stem(
    camera_name: str,
    camera_index: int,
    left_camera_name: str,
    right_camera_name: str,
) -> str:
    if camera_name == left_camera_name:
        return "left"
    if camera_name == right_camera_name:
        return "right"
    return f"cam_{int(camera_index):02d}"


def index_frames_by_number(frames: Iterable[dict]) -> Dict[int, dict]:
    frame_map: Dict[int, dict] = {}
    for frame in frames:
        frame_number = int(frame["frame"])
        frame_map[frame_number] = frame
    return frame_map


def load_raw_pose(raw_pose_path: Path) -> dict:
    with long_path(raw_pose_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with long_path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def resolve_rgb_directory(camera_dir: Path) -> Path:
    for directory_name in _preferred_rgb_directory_names():
        candidate = camera_dir / directory_name
        if path_is_dir(candidate) and discover_sequence_files(candidate, ".png"):
            return candidate

    for child in sorted(long_path(camera_dir).iterdir(), key=lambda path: path.name):
        if path_is_dir(child) and "depth" not in child.name.lower() and discover_sequence_files(child, ".png"):
            return child

    raise FileNotFoundError(f"Could not find RGB PNG directory under {camera_dir}")


def resolve_depth_directory(camera_dir: Path) -> Path:
    for directory_name in _preferred_depth_directory_names():
        candidate = camera_dir / directory_name
        if path_is_dir(candidate) and discover_sequence_files(candidate, ".exr"):
            return candidate

    for child in sorted(long_path(camera_dir).iterdir(), key=lambda path: path.name):
        lowered_name = child.name.lower()
        if not path_is_dir(child):
            continue
        if "depth" in lowered_name or "exr" in lowered_name:
            if discover_sequence_files(child, ".exr"):
                return child

    raise FileNotFoundError(f"Could not find depth EXR directory under {camera_dir}")


def discover_sequence_files(directory: Path, extension: str) -> List[Path]:
    if not path_is_dir(directory):
        return []
    long_directory = long_path(directory)
    files = [
        path
        for path in long_directory.iterdir()
        if path.is_file() and path.suffix.lower() == extension.lower()
    ]
    files.sort(key=lambda path: path.name)
    return files


def build_sequence_pattern(files: Sequence[Path]) -> Tuple[str, int]:
    if not files:
        raise ValueError("Cannot build a sequence pattern from an empty file list.")

    match = re.match(r"^(?P<prefix>.*?)(?P<number>\d+)$", files[0].stem)
    if match is None:
        raise ValueError(f"File name does not end with a frame number: {files[0].name}")

    prefix = match.group("prefix")
    digit_count = len(match.group("number"))
    frame_numbers = [extract_frame_number(path) for path in files]
    expected_numbers = list(range(frame_numbers[0], frame_numbers[0] + len(frame_numbers)))
    if frame_numbers != expected_numbers:
        raise ValueError(
            f"Frame sequence is not contiguous from {frame_numbers[0]}: found {frame_numbers[:10]}"
        )

    pattern = str(files[0].parent / f"{prefix}%0{digit_count}d{files[0].suffix}")
    return pattern, frame_numbers[0]


def extract_frame_number(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if match is None:
        raise ValueError(f"Could not parse frame number from {path.name}")
    return int(match.group(1))


def verify_video_file(
    output_path: Path,
    ffprobe_path: str,
    expected_codec: Optional[str] = None,
    expected_pixel_format: Optional[str] = None,
) -> None:
    if not path_is_file(output_path) or path_size(output_path) <= 0:
        raise RuntimeError(f"Encoded video file is missing or empty: {output_path}")

    command = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt",
        "-of",
        "json",
        windows_long_path(output_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe verification failed: {completed.stderr.strip()}")

    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe did not report a video stream for {output_path}")

    stream = streams[0]
    codec_name = str(stream.get("codec_name", "") or "").strip().lower()
    pixel_format = str(stream.get("pix_fmt", "") or "").strip().lower()
    if expected_codec and codec_name != str(expected_codec).strip().lower():
        raise RuntimeError(f"Unexpected codec for {output_path}: {codec_name} != {expected_codec}")
    if expected_pixel_format and pixel_format != str(expected_pixel_format).strip().lower():
        raise RuntimeError(
            f"Unexpected pixel format for {output_path}: {pixel_format} != {expected_pixel_format}"
        )


def verify_npz_file(output_path: Path, expected_shape: Tuple[int, ...]) -> None:
    if not path_is_file(output_path) or path_size(output_path) <= 0:
        raise RuntimeError(f"Depth archive is missing or empty: {output_path}")

    with np.load(windows_long_path(output_path), allow_pickle=False) as payload:
        depth = payload["depth"]
        if tuple(depth.shape) != tuple(expected_shape):
            raise RuntimeError(f"Depth archive shape mismatch: {depth.shape} != {expected_shape}")


def verify_depth_video_scale_metadata(output_path: Path, ffprobe_path: str, meters_per_unit: float) -> None:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream_tags=depth_meters_per_unit",
        "-of",
        "json",
        windows_long_path(output_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe metadata verification failed: {completed.stderr.strip()}")

    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe did not report a video stream for {output_path}")

    tags = streams[0].get("tags") or {}
    raw_value = str(tags.get("DEPTH_METERS_PER_UNIT", tags.get("depth_meters_per_unit", ""))).strip()
    if not raw_value:
        raise RuntimeError(f"Depth MKV is missing depth_meters_per_unit metadata: {output_path}")
    parsed_value = float(raw_value)
    if abs(parsed_value - float(meters_per_unit)) > 1e-6:
        raise RuntimeError(
            f"Depth MKV scale metadata mismatch: {parsed_value} != {meters_per_unit} for {output_path}"
        )


def read_depth_frame(exr_path: Path) -> np.ndarray:
    # OpenEXR exposes the named multilayer channels needed to bind the
    # production contract to FinalImageZDepth.R.  Generic image readers do not
    # expose that provenance and therefore cannot be the primary path.
    frame = try_read_depth_with_openexr(exr_path)
    if frame is not None:
        return frame

    unnamed_reader_rejections: List[str] = []
    for reader in (try_read_depth_with_cv2, try_read_depth_with_imageio):
        try:
            frame = reader(exr_path)
        except ValueError as exc:
            unnamed_reader_rejections.append(str(exc))
            continue
        if frame is not None:
            return frame

    rejection_suffix = ""
    if unnamed_reader_rejections:
        rejection_suffix = " " + " ".join(unnamed_reader_rejections)
    raise RuntimeError(
        "Unable to read named FinalImageZDepth.R from the EXR. Install OpenEXR "
        "3.x and retain the named multilayer channel; unnamed cv2/imageio "
        f"arrays are intentionally rejected.{rejection_suffix}"
    )


def try_read_depth_with_cv2(exr_path: Path) -> Optional[np.ndarray]:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    try:
        import cv2
    except Exception:
        return None

    image = cv2.imread(
        windows_long_path(exr_path),
        cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR,
    )
    if image is None:
        return None
    return reject_unnamed_depth_array(
        np.asarray(image),
        source_label=f"cv2:{exr_path.name}",
    )


def try_read_depth_with_imageio(exr_path: Path) -> Optional[np.ndarray]:
    try:
        import imageio.v3 as iio
    except Exception:
        return None

    try:
        image = iio.imread(windows_long_path(exr_path))
    except Exception:
        return None
    return reject_unnamed_depth_array(
        np.asarray(image),
        source_label=f"imageio:{exr_path.name}",
    )


def try_read_depth_with_openexr(exr_path: Path) -> Optional[np.ndarray]:
    try:
        import OpenEXR
    except Exception:
        return None

    exr_file = OpenEXR.File(windows_long_path(exr_path))
    for part in exr_file.parts:
        preferred = select_openexr_channel(part.channels)
        if preferred is not None:
            return preferred
    return None


def select_openexr_channel(channels) -> Optional[np.ndarray]:
    """Return only the named ``FinalImageZDepth.R`` optical-axis plane.

    OpenEXR 3.x may expose the file either as split scalar keys such as
    ``FinalImageZDepth.R`` or as one grouped ``FinalImageZDepth`` RGBA array.
    In the grouped representation, OpenEXR's channel order is R, G, B, A, so
    array index zero is the explicitly requested R component.
    """

    if not channels:
        return None

    names_by_casefold: Dict[str, List[str]] = {}
    for raw_name in channels:
        name = str(raw_name)
        names_by_casefold.setdefault(name.casefold(), []).append(name)

    scalar_names = names_by_casefold.get(
        FINAL_IMAGE_Z_DEPTH_R_CHANNEL.casefold(),
        [],
    )
    if len(scalar_names) > 1:
        raise ValueError(
            "OpenEXR: ambiguous case-insensitive FinalImageZDepth.R channels: "
            f"{sorted(scalar_names)}"
        )
    if scalar_names:
        name = scalar_names[0]
        pixels = np.asarray(channels[name].pixels)
        if pixels.ndim == 3 and pixels.shape[2] == 1:
            pixels = pixels[..., 0]
        if pixels.ndim != 2:
            raise ValueError(
                f"OpenEXR:{name}: named R channel must be scalar, got {pixels.shape}"
            )
        return validate_depth_plane(pixels, source_label=f"OpenEXR:{name}")

    layer_names = names_by_casefold.get(FINAL_IMAGE_Z_DEPTH_LAYER.casefold(), [])
    if len(layer_names) > 1:
        raise ValueError(
            "OpenEXR: ambiguous case-insensitive FinalImageZDepth layers: "
            f"{sorted(layer_names)}"
        )
    if layer_names:
        name = layer_names[0]
        pixels = np.asarray(channels[name].pixels)
        if pixels.ndim != 3 or pixels.shape[2] < 1:
            raise ValueError(
                f"OpenEXR:{name}: grouped layer must contain R as its first "
                f"component, got {pixels.shape}"
            )
        return validate_depth_plane(
            pixels[..., 0],
            source_label=f"OpenEXR:{name}.R",
        )

    return None


def reject_unnamed_depth_array(image: np.ndarray, source_label: str) -> np.ndarray:
    image = np.asarray(image)
    raise ValueError(
        f"{source_label}: decoded array shape {image.shape} has no named EXR "
        "channel metadata, so FinalImageZDepth.R cannot be proven"
    )


def validate_depth_plane(depth: np.ndarray, source_label: str) -> np.ndarray:
    depth = np.asarray(depth)
    if depth.ndim != 2:
        raise ValueError(f"{source_label}: expected a scalar depth plane, got {depth.shape}")
    depth = depth.astype(np.float32, copy=False)
    if depth.size == 0:
        raise ValueError(f"{source_label}: empty depth frame")
    if not np.isfinite(depth).any():
        raise ValueError(f"{source_label}: no finite depth values were found")
    return depth


def run_subprocess(command: Sequence[str], description: str) -> None:
    completed = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{description} failed with exit code {completed.returncode}: {completed.stderr.strip()}"
        )


def delete_files(files: Sequence[Path]) -> None:
    for path in files:
        long_path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
