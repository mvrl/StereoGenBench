import json
import math
import os
import subprocess
from pathlib import Path
from typing import Iterable, Tuple

import unreal

from ue_dataset_engine.config import EngineConfig
from ue_dataset_engine.models import SceneExecutionContext


def maybe_postprocess_scene(scene_context: SceneExecutionContext, config: EngineConfig) -> None:
    if not config.postprocess.enabled:
        return

    try:
        raw_pose_path, left_camera_name, right_camera_name = export_raw_pose_data(scene_context, config)
        command = _build_scene_postprocess_command(
            scene_context=scene_context,
            config=config,
            raw_pose_path=raw_pose_path,
            left_camera_name=left_camera_name,
            right_camera_name=right_camera_name,
        )
        unreal.log(
            f"[DatasetEngine] Starting post-process for {scene_context.scene_label} "
            f"with stereo pair ({left_camera_name}, {right_camera_name})."
        )
        _run_postprocess_subprocess(
            command=command,
            config=config,
            step_label=f"scene post-process for {scene_context.scene_label}",
        )
    except Exception as exc:
        message = f"[DatasetEngine] Post-process failed for {scene_context.scene_label}: {exc}"
        if config.postprocess.strict:
            raise RuntimeError(message) from exc
        unreal.log_warning(message)


def export_raw_pose_data(
    scene_context: SceneExecutionContext,
    config: EngineConfig,
) -> Tuple[str, str, str]:
    os.makedirs(scene_context.output_directory, exist_ok=True)

    left_camera_name, right_camera_name = _resolve_stereo_pair(
        scene_context.camera_rig.camera_names,
        config.postprocess.stereo_camera_indices,
    )
    raw_pose_path = os.path.join(
        scene_context.output_directory,
        config.postprocess.raw_pose_file_name,
    )

    payload = {
        "map_name": scene_context.map_name,
        "map_path": scene_context.map_path,
        "scene_index": scene_context.scene_index,
        "scene_label": scene_context.scene_label,
        "output_directory": scene_context.output_directory,
        "spawn_key": scene_context.spawn_key,
        "trajectory_key": scene_context.trajectory_key,
        "units": {
            "translation": "cm",
            "rotation": "degrees",
            "baseline": "cm",
            "focal_length": "mm",
            "sensor": "mm",
            "aperture": "f-stop",
        },
        "sequence": {
            "fps": config.sequence.fps,
            "start_frame": config.sequence.start_frame,
            "end_frame": config.sequence.end_frame,
            "frame_count": config.sequence.frame_count,
        },
        "character": {
            "mesh_asset_path": _safe_asset_path(scene_context.character.mesh_asset),
            "mesh_asset_name": _safe_asset_name(scene_context.character.mesh_asset),
            "animation_asset_path": _safe_asset_path(scene_context.character.animation_asset),
            "animation_asset_name": _safe_asset_name(scene_context.character.animation_asset),
        },
        "camera_intrinsics": {
            "focal_length_mm": float(scene_context.camera_rig.focal_length_mm),
            "aperture_fstop": float(scene_context.camera_rig.aperture_fstop),
            "max_aperture_fstop": float(scene_context.camera_rig.max_aperture_fstop),
            "sensor_width_mm": float(scene_context.camera_rig.sensor_width_mm),
            "sensor_height_mm": float(scene_context.camera_rig.sensor_height_mm),
        },
        "baseline_sampling": {
            "distribution_mode": str(getattr(config.camera_rig, "baseline_distribution_mode", "gaussian") or "gaussian"),
            "pairwise_uniform_min_cm": float(getattr(config.camera_rig, "pairwise_uniform_min_cm", 10.0)),
            "pairwise_uniform_max_cm": float(getattr(config.camera_rig, "pairwise_uniform_max_cm", 200.0)),
            "pairwise_uniform_bin_size_cm": float(getattr(config.camera_rig, "pairwise_uniform_bin_size_cm", 10.0)),
            "pairwise_uniform_min_adjacent_gap_cm": float(
                getattr(config.camera_rig, "pairwise_uniform_min_adjacent_gap_cm", 10.0)
            ),
            "pairwise_uniform_max_total_span_cm": float(
                getattr(config.camera_rig, "pairwise_uniform_max_total_span_cm", 200.0)
            ),
        },
        "stereo_pair": {
            "camera_indices": list(config.postprocess.stereo_camera_indices),
            "left_camera": left_camera_name,
            "right_camera": right_camera_name,
        },
        "adjacent_baselines_cm": [float(value) for value in scene_context.camera_rig.adjacent_baselines_cm],
        "cumulative_offsets_cm": [float(value) for value in scene_context.camera_rig.cumulative_offsets_cm],
        "cameras": {},
    }

    for camera_index, camera_name in enumerate(scene_context.camera_rig.camera_names):
        poses = scene_context.camera_rig.poses_by_camera.get(camera_name, [])
        payload["cameras"][camera_name] = {
            "camera_index": camera_index,
            "frames": [_serialize_pose(pose) for pose in poses],
        }

    with open(raw_pose_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return raw_pose_path.replace("\\", "/"), left_camera_name, right_camera_name


def build_camera_postprocess_command(
    scene_context: SceneExecutionContext,
    config: EngineConfig,
    *,
    camera_name: str,
    camera_index: int,
    left_camera_name: str,
    right_camera_name: str,
    keep_render_sources: bool,
):
    command = [
        config.postprocess.host_python_executable,
        _default_postprocess_camera_script_path(),
        "--scene-dir",
        scene_context.output_directory,
        "--camera-name",
        str(camera_name),
        "--camera-index",
        str(int(camera_index)),
        "--left-camera",
        left_camera_name,
        "--right-camera",
        right_camera_name,
        "--fps",
        str(config.sequence.fps),
        "--rgb-crf",
        str(config.postprocess.rgb_crf),
        "--rgb-pix-fmt",
        config.postprocess.rgb_pixel_format,
        "--ffmpeg",
        config.postprocess.ffmpeg_executable,
        "--ffprobe",
        config.postprocess.ffprobe_executable,
        "--depth-archive-format",
        str(config.postprocess.depth_archive_format),
        "--depth-roundtrip-validation-mode",
        str(getattr(config.postprocess, "depth_roundtrip_validation_mode", "sample")),
        "--depth-roundtrip-validation-sample-count",
        str(getattr(config.postprocess, "depth_roundtrip_validation_sample_count", 3)),
        "--depth-meters-per-unit",
        str(config.postprocess.depth_meters_per_unit),
        "--depth-png-compression",
        str(config.postprocess.depth_png_compression),
        "--depth-ffv1-level",
        str(config.postprocess.depth_ffv1_level),
        "--depth-ffmpeg-threads",
        str(config.postprocess.depth_ffmpeg_threads),
        "--depth-ffmpeg-slices",
        str(config.postprocess.depth_ffmpeg_slices),
    ]
    if config.postprocess.depth_png_scratch_root:
        command.extend(
            [
                "--depth-scratch-root",
                str(config.postprocess.depth_png_scratch_root),
            ]
        )
    if config.postprocess.depth_keep_scratch_png_on_failure:
        command.append("--depth-keep-scratch-on-failure")
    if config.postprocess.delete_depth_preview_png:
        command.append("--delete-depth-preview-png")
    if keep_render_sources:
        command.append("--keep-render-sources")
    return command


def run_metadata_postprocess(
    scene_context: SceneExecutionContext,
    config: EngineConfig,
    *,
    raw_pose_path: str,
    left_camera_name: str,
    right_camera_name: str,
) -> None:
    command = _build_metadata_postprocess_command(
        scene_context=scene_context,
        config=config,
        raw_pose_path=raw_pose_path,
        left_camera_name=left_camera_name,
        right_camera_name=right_camera_name,
    )
    unreal.log(
        f"[DatasetEngine] Writing scene metadata for {scene_context.scene_label} "
        f"with stereo pair ({left_camera_name}, {right_camera_name})."
    )
    _run_postprocess_subprocess(
        command=command,
        config=config,
        step_label=f"scene metadata post-process for {scene_context.scene_label}",
    )


def _build_scene_postprocess_command(
    scene_context: SceneExecutionContext,
    config: EngineConfig,
    raw_pose_path: str,
    left_camera_name: str,
    right_camera_name: str,
):
    script_path = config.postprocess.script_path or _default_postprocess_script_path()
    command = [
        config.postprocess.host_python_executable,
        script_path,
        "--scene-dir",
        scene_context.output_directory,
        "--raw-pose",
        raw_pose_path,
        "--left-camera",
        left_camera_name,
        "--right-camera",
        right_camera_name,
        "--fps",
        str(config.sequence.fps),
        "--rgb-crf",
        str(config.postprocess.rgb_crf),
        "--rgb-pix-fmt",
        config.postprocess.rgb_pixel_format,
        "--ffmpeg",
        config.postprocess.ffmpeg_executable,
        "--ffprobe",
        config.postprocess.ffprobe_executable,
        "--trajectory-name",
        config.postprocess.trajectory_file_name,
        "--baseline-name",
        config.postprocess.baseline_file_name,
        "--depth-archive-format",
        str(config.postprocess.depth_archive_format),
        "--depth-roundtrip-validation-mode",
        str(getattr(config.postprocess, "depth_roundtrip_validation_mode", "sample")),
        "--depth-roundtrip-validation-sample-count",
        str(getattr(config.postprocess, "depth_roundtrip_validation_sample_count", 3)),
        "--depth-meters-per-unit",
        str(config.postprocess.depth_meters_per_unit),
        "--depth-png-compression",
        str(config.postprocess.depth_png_compression),
        "--depth-ffv1-level",
        str(config.postprocess.depth_ffv1_level),
        "--depth-ffmpeg-threads",
        str(config.postprocess.depth_ffmpeg_threads),
        "--depth-ffmpeg-slices",
        str(config.postprocess.depth_ffmpeg_slices),
        "--depth-parallel-encode-workers",
        str(config.postprocess.depth_parallel_encode_workers),
        "--parallel-camera-workers",
        str(config.postprocess.parallel_camera_workers),
    ]
    if config.postprocess.depth_png_scratch_root:
        command.extend(
            [
                "--depth-scratch-root",
                str(config.postprocess.depth_png_scratch_root),
            ]
        )
    if config.postprocess.depth_keep_scratch_png_on_failure:
        command.append("--depth-keep-scratch-on-failure")
    if config.postprocess.delete_depth_preview_png:
        command.append("--delete-depth-preview-png")
    return command


def _build_metadata_postprocess_command(
    scene_context: SceneExecutionContext,
    config: EngineConfig,
    raw_pose_path: str,
    left_camera_name: str,
    right_camera_name: str,
):
    return [
        config.postprocess.host_python_executable,
        _default_postprocess_metadata_script_path(),
        "--scene-dir",
        scene_context.output_directory,
        "--raw-pose",
        raw_pose_path,
        "--left-camera",
        left_camera_name,
        "--right-camera",
        right_camera_name,
        "--trajectory-name",
        config.postprocess.trajectory_file_name,
        "--baseline-name",
        config.postprocess.baseline_file_name,
    ]


def _default_postprocess_script_path() -> str:
    return str((Path(__file__).resolve().parent.parent / "postprocess_scene.py"))


def _default_postprocess_camera_script_path() -> str:
    return str((Path(__file__).resolve().parent.parent / "postprocess_camera.py"))


def _default_postprocess_metadata_script_path() -> str:
    return str((Path(__file__).resolve().parent.parent / "postprocess_metadata.py"))


def _resolve_stereo_pair(camera_names: Iterable[str], indices) -> Tuple[str, str]:
    names = list(camera_names)
    if len(names) < 2:
        raise RuntimeError("[DatasetEngine] Post-process requires at least two cameras.")

    left_index, right_index = indices
    if left_index < 0 or right_index < 0:
        raise RuntimeError("[DatasetEngine] Stereo camera indices must be non-negative.")
    if left_index >= len(names) or right_index >= len(names):
        raise RuntimeError(
            f"[DatasetEngine] Stereo camera indices {indices} are out of range for {len(names)} cameras."
        )
    if left_index == right_index:
        raise RuntimeError("[DatasetEngine] Left and right camera indices must differ.")

    return names[left_index], names[right_index]


def _serialize_pose(pose) -> dict:
    location = pose.location
    rotation = pose.rotation
    focus_point = pose.focus_point
    quat_x, quat_y, quat_z, quat_w = _quat_components(rotation)
    return {
        "frame": int(pose.frame),
        "location_cm": {
            "x": float(location.x),
            "y": float(location.y),
            "z": float(location.z),
        },
        "rotation_deg": {
            "roll": float(rotation.roll),
            "pitch": float(rotation.pitch),
            "yaw": float(rotation.yaw),
        },
        "quaternion_xyzw": {
            "x": quat_x,
            "y": quat_y,
            "z": quat_z,
            "w": quat_w,
        },
        "focus_point_cm": {
            "x": float(focus_point.x),
            "y": float(focus_point.y),
            "z": float(focus_point.z),
        },
    }


def _quat_components(rotation) -> Tuple[float, float, float, float]:
    try:
        quat = rotation.quaternion()
        return float(quat.x), float(quat.y), float(quat.z), float(quat.w)
    except Exception:
        pass

    try:
        quat = unreal.MathLibrary.conv_rotator_to_quaternion(rotation)
        return float(quat.x), float(quat.y), float(quat.z), float(quat.w)
    except Exception:
        pass

    roll = math.radians(float(rotation.roll))
    pitch = math.radians(float(rotation.pitch))
    yaw = math.radians(float(rotation.yaw))

    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    quat_w = (cr * cp * cy) + (sr * sp * sy)
    quat_x = (sr * cp * cy) - (cr * sp * sy)
    quat_y = (cr * sp * cy) + (sr * cp * sy)
    quat_z = (cr * cp * sy) - (sr * sp * cy)
    return quat_x, quat_y, quat_z, quat_w


def _safe_asset_path(asset) -> str:
    if asset is None:
        return ""
    try:
        return str(asset.get_path_name())
    except Exception:
        return ""


def _safe_asset_name(asset) -> str:
    if asset is None:
        return ""
    try:
        return str(asset.get_name())
    except Exception:
        return ""


def _emit_subprocess_stream(lines, emit) -> None:
    for line in lines:
        line = line.strip()
        if line:
            emit(f"[DatasetEngine][PostProcess] {line}")


def _run_postprocess_subprocess(command, config: EngineConfig, step_label: str) -> None:
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=max(60, int(config.postprocess.subprocess_timeout_seconds)),
    )
    _emit_subprocess_stream(completed.stdout.splitlines(), unreal.log)
    _emit_subprocess_stream(completed.stderr.splitlines(), unreal.log_warning)

    if completed.returncode != 0:
        raise RuntimeError(
            f"{step_label} exited with code {completed.returncode}."
        )
