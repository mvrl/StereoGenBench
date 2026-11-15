import argparse
import sys
from pathlib import Path

import postprocess_scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-process a single rendered camera in the background.")
    parser.add_argument("--scene-dir", required=True, help="Scene output directory.")
    parser.add_argument("--camera-name", required=True, help="Rendered camera folder name.")
    parser.add_argument("--camera-index", required=True, type=int, help="Camera index in the rig.")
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
    parser.add_argument(
        "--depth-archive-format",
        default=postprocess_scene.DEPTH_ARCHIVE_FORMAT_FFV1_MKV,
        help="Depth archive format. Supported: fp32_npz, ffv1_mkv.",
    )
    parser.add_argument(
        "--depth-roundtrip-validation-mode",
        default=postprocess_scene.DEPTH_ROUNDTRIP_VALIDATION_SAMPLE,
        help="MKV round-trip validation mode. Supported by the converter: full, sample, none.",
    )
    parser.add_argument(
        "--depth-roundtrip-validation-sample-count",
        default=postprocess_scene.DEFAULT_DEPTH_ROUNDTRIP_VALIDATION_SAMPLE_COUNT,
        type=int,
        help="Number of frames to validate when MKV round-trip validation mode is sample.",
    )
    parser.add_argument(
        "--depth-scratch-root",
        default="",
        help="Optional high-speed scratch root for temporary depth PNG frames.",
    )
    parser.add_argument(
        "--depth-meters-per-unit",
        default=0.1,
        type=float,
        help="Meters represented by one uint16 unit in the depth pipeline.",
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
        "--depth-keep-scratch-on-failure",
        action="store_true",
        help="Keep staged depth PNG frames when FFmpeg encoding fails.",
    )
    parser.add_argument(
        "--delete-depth-preview-png",
        action="store_true",
        help="Delete preview PNG files in depth folders after depth processing succeeds.",
    )
    parser.add_argument(
        "--keep-render-sources",
        action="store_true",
        help="Retain the original rendered PNG/EXR source sequences after encoding outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate discovery and output generation without writing outputs or deleting files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    postprocess_scene.configure_logging(scene_dir)

    camera_entry = {
        "camera_name": str(args.camera_name),
        "camera_index": int(args.camera_index),
    }
    result = postprocess_scene.process_camera_outputs(
        scene_dir=scene_dir,
        camera_entry=camera_entry,
        left_camera_name=str(args.left_camera),
        right_camera_name=str(args.right_camera),
        fps=int(args.fps),
        rgb_crf=int(args.rgb_crf),
        rgb_pixel_format=str(args.rgb_pix_fmt),
        ffmpeg_path=str(args.ffmpeg),
        ffprobe_path=str(args.ffprobe),
        depth_archive_format=str(args.depth_archive_format),
        depth_scratch_root=Path(args.depth_scratch_root).resolve() if args.depth_scratch_root else None,
        depth_meters_per_unit=float(args.depth_meters_per_unit),
        depth_png_compression=int(args.depth_png_compression),
        depth_ffv1_level=int(args.depth_ffv1_level),
        depth_ffmpeg_threads=int(args.depth_ffmpeg_threads),
        depth_ffmpeg_slices=int(args.depth_ffmpeg_slices),
        depth_roundtrip_validation_mode=str(args.depth_roundtrip_validation_mode),
        depth_roundtrip_validation_sample_count=int(args.depth_roundtrip_validation_sample_count),
        depth_keep_scratch_on_failure=bool(args.depth_keep_scratch_on_failure),
        delete_depth_preview_png=bool(args.delete_depth_preview_png),
        dry_run=bool(args.dry_run),
        keep_render_source_files=bool(args.keep_render_sources),
    )
    if result.errors:
        for error in result.errors:
            postprocess_scene.LOGGER.error(error)
        return 1
    postprocess_scene.LOGGER.info("Single-camera post-process completed: %s", args.camera_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
