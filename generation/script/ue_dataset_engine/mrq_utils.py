import json
import math
import os
import re
import shutil
import struct
import zlib
from array import array
from shutil import disk_usage, which
from typing import Callable, Dict, List, Optional, Sequence

import unreal

from ue_dataset_engine.asset_utils import asset_leaf_name, normalize_asset_path, sanitize_identifier
from ue_dataset_engine.config import EngineConfig
from ue_dataset_engine.models import SceneExecutionContext


DEPTH_MATERIAL_PATH = "/MovieRenderPipeline/Materials/MovieRenderQueue_WorldDepth"
_DEPTH_VALIDATION_WARNING_EMITTED = False
_OUTPUT_ROOT_SELECTION_STATE = None
_SCENE_INDEX_RESOLUTION_STATE = None
_SCENE_DIR_NAME_PATTERN = re.compile(r"^scene_(\d+)$", re.IGNORECASE)
_CAMERA_NAME_SUFFIX_PATTERN = re.compile(r"(?:^|_)Cam_(\d+)$", re.IGNORECASE)


class SceneValidationError(RuntimeError):
    pass


def _windows_long_path(path: str) -> str:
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


def _is_file(path: str) -> bool:
    return os.path.isfile(_windows_long_path(path))


def _is_dir(path: str) -> bool:
    return os.path.isdir(_windows_long_path(path))


def _env_bool(name: str, default: bool = False) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return bool(default)
    normalized_value = str(raw_value).strip().lower()
    if normalized_value in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized_value in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def build_output_directory(
    base_output_dir: str,
    map_name: str,
    scene_index: int,
    config: EngineConfig,
    *,
    spawn_key: str = "",
    trajectory_key: str = "",
) -> str:
    base_output_dir = _select_output_base_directory(base_output_dir, config)
    scene_folder = _scene_folder_name(scene_index, config)
    if spawn_key and trajectory_key:
        safe_spawn_key = _filesystem_safe_output_component(spawn_key, fallback="spawn")
        safe_trajectory_key = _filesystem_safe_output_component(trajectory_key, fallback="trajectory")
        output_dir = os.path.join(base_output_dir, map_name, safe_spawn_key, safe_trajectory_key, scene_folder)
    else:
        output_dir = os.path.join(base_output_dir, map_name, scene_folder)
    return output_dir.replace("\\", "/")


def _filesystem_safe_output_component(raw_value: str, *, fallback: str) -> str:
    sanitized_value = sanitize_identifier(str(raw_value or "").strip())
    return sanitized_value or fallback


def _camera_output_token(camera_name: str, config: EngineConfig) -> str:
    raw_camera_name = str(camera_name or "").strip()
    if not _env_bool("STEREO_OUTPUT_SHORT_CAMERA_NAMES", False):
        return raw_camera_name

    suffix_match = _CAMERA_NAME_SUFFIX_PATTERN.search(raw_camera_name)
    if suffix_match:
        try:
            return f"c{int(suffix_match.group(1)):02d}"
        except Exception:
            pass

    sanitized_name = sanitize_identifier(raw_camera_name)
    if len(sanitized_name) > 12:
        sanitized_name = sanitized_name[:12]
    return sanitized_name or "cam"


def _exr_output_folder_name(config: EngineConfig) -> str:
    if _env_bool("STEREO_OUTPUT_SHORT_RENDER_FOLDERS", False):
        return "exr"
    return str(config.render.exr_output_folder_name)


def _png_output_folder_name(config: EngineConfig) -> str:
    if _env_bool("STEREO_OUTPUT_SHORT_RENDER_FOLDERS", False):
        return "rgb"
    return str(config.render.png_output_folder_name)


def resolve_scene_index_offset(base_output_dir: str, config: EngineConfig) -> int:
    if not config.render.resume_scene_index_from_existing_output:
        return 0

    return scan_existing_output_state(base_output_dir, config)["next_scene_index"]


def scan_existing_output_state(
    base_output_dir: str,
    config: EngineConfig,
    map_names: Optional[Sequence[str]] = None,
    map_name_aliases_by_primary: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, object]:
    candidate_roots = _unique_output_roots(base_output_dir, config)
    map_name_aliases_by_primary, alias_to_primary_map_name = _build_map_name_alias_lookup(
        map_names=map_names,
        map_name_aliases_by_primary=map_name_aliases_by_primary,
    )
    scene_counts_by_map = {str(map_name): 0 for map_name in map_name_aliases_by_primary}
    seen_scene_dirs = set()
    max_scene_index = -1
    scene_count = 0

    for root_dir in candidate_roots:
        if not os.path.isdir(root_dir):
            continue

        marker_scan_result = _scan_output_root_completion_markers(
            root_dir,
            config,
            scene_counts_by_map,
            alias_to_primary_map_name,
            seen_scene_dirs,
        )
        max_scene_index = max(max_scene_index, int(marker_scan_result["max_scene_index"]))
        scene_count += int(marker_scan_result["scene_count"])

        try:
            for top_level_entry in os.scandir(root_dir):
                if not top_level_entry.is_dir():
                    continue

                direct_scene_match = _SCENE_DIR_NAME_PATTERN.match(top_level_entry.name)
                if direct_scene_match:
                    scene_index = int(direct_scene_match.group(1))
                    max_scene_index = max(max_scene_index, scene_index)
                    scene_dir = os.path.abspath(top_level_entry.path)
                    if scene_dir not in seen_scene_dirs and _is_scene_output_complete(scene_dir, config):
                        seen_scene_dirs.add(scene_dir)
                        scene_count += 1
                    continue

                map_name = _canonicalize_map_name(top_level_entry.name, alias_to_primary_map_name)
                try:
                    for child_entry in os.scandir(top_level_entry.path):
                        if not child_entry.is_dir():
                            continue
                        scene_match = _SCENE_DIR_NAME_PATTERN.match(child_entry.name)
                        if not scene_match:
                            continue

                        scene_index = int(scene_match.group(1))
                        max_scene_index = max(max_scene_index, scene_index)
                        scene_dir = os.path.abspath(child_entry.path)
                        if scene_dir in seen_scene_dirs or not _is_scene_output_complete(scene_dir, config):
                            continue

                        seen_scene_dirs.add(scene_dir)
                        scene_count += 1
                        if map_name in scene_counts_by_map:
                            scene_counts_by_map[map_name] += 1
                except Exception:
                    continue
        except Exception:
            continue

    next_scene_index = max_scene_index + 1
    _log_scene_index_offset(candidate_roots, max_scene_index, next_scene_index)
    return {
        "candidate_roots": candidate_roots,
        "max_scene_index": max_scene_index,
        "next_scene_index": next_scene_index,
        "scene_count": scene_count,
        "scene_counts_by_map": scene_counts_by_map,
    }


def write_scene_completion_marker(scene_context: SceneExecutionContext, config: EngineConfig) -> None:
    scene_dir = scene_context.output_directory
    os.makedirs(scene_dir, exist_ok=True)
    marker_path = _scene_completion_marker_path(scene_dir, config)
    payload = {
        "scene_label": scene_context.scene_label,
        "scene_index": int(scene_context.scene_index),
        "map_name": scene_context.map_name,
        "map_path": scene_context.map_path,
        "spawn_key": scene_context.spawn_key,
        "trajectory_key": scene_context.trajectory_key,
    }
    temporary_marker_path = marker_path + ".tmp"
    with open(_windows_long_path(temporary_marker_path), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(_windows_long_path(temporary_marker_path), _windows_long_path(marker_path))


def remove_scene_output_directory(scene_context: SceneExecutionContext) -> None:
    scene_dir = scene_context.output_directory
    if not scene_dir or not _is_dir(scene_dir):
        return
    shutil.rmtree(_windows_long_path(scene_dir), ignore_errors=True)


def cleanup_render_source_sequences(scene_context: SceneExecutionContext, config: EngineConfig) -> None:
    scene_dir = os.path.abspath(scene_context.output_directory)
    for camera_name in scene_context.camera_rig.camera_names:
        _delete_matching_files(
            _camera_png_directory(scene_context.output_directory, camera_name, config),
            (".png",),
        )
        _delete_matching_files(
            _camera_exr_directory(scene_context.output_directory, camera_name, config),
            (".exr", ".png"),
        )
        _remove_empty_camera_output_tree(scene_dir, os.path.join(scene_dir, str(camera_name)))


def _scan_output_root_completion_markers(
    root_dir: str,
    config: EngineConfig,
    scene_counts_by_map: Dict[str, int],
    alias_to_primary_map_name: Dict[str, str],
    seen_scene_dirs: set,
) -> Dict[str, int]:
    marker_name = str(config.render.completion_marker_file_name)
    max_scene_index = -1
    scene_count = 0

    for current_root, _dir_names, file_names in os.walk(root_dir):
        if marker_name not in file_names:
            continue

        scene_dir = os.path.abspath(current_root)
        if scene_dir in seen_scene_dirs:
            continue

        marker_payload = _load_scene_completion_marker_payload(
            os.path.join(current_root, marker_name)
        )
        marker_scene_index = _infer_scene_index_from_marker_payload_or_dir(marker_payload, scene_dir)
        marker_map_name = _canonicalize_map_name(
            _infer_map_name_from_marker_payload_or_dir(marker_payload, root_dir, scene_dir),
            alias_to_primary_map_name,
        )

        seen_scene_dirs.add(scene_dir)
        scene_count += 1
        max_scene_index = max(max_scene_index, marker_scene_index)
        if marker_map_name in scene_counts_by_map:
            scene_counts_by_map[marker_map_name] += 1

    return {
        "scene_count": scene_count,
        "max_scene_index": max_scene_index,
    }


def _select_output_base_directory(base_output_dir: str, config: EngineConfig) -> str:
    candidate_dirs = _unique_output_roots(base_output_dir, config)
    if not candidate_dirs:
        return base_output_dir

    min_free_bytes = max(0, int(config.render.output_min_free_bytes))
    best_dir = candidate_dirs[0]
    best_free_bytes = -1

    for candidate_dir in candidate_dirs:
        free_bytes = _free_space_bytes(candidate_dir)
        if free_bytes > best_free_bytes:
            best_dir = candidate_dir
            best_free_bytes = free_bytes
        if free_bytes > min_free_bytes:
            _log_output_root_selection(base_output_dir, candidate_dir, free_bytes, min_free_bytes)
            return candidate_dir

    _log_output_root_selection(base_output_dir, best_dir, best_free_bytes, min_free_bytes)
    return best_dir


def _build_map_name_alias_lookup(
    map_names: Optional[Sequence[str]] = None,
    map_name_aliases_by_primary: Optional[Dict[str, Sequence[str]]] = None,
) -> tuple:
    aliases_by_primary: Dict[str, List[str]] = {}

    for map_name in map_names or ():
        primary_name = str(map_name or "").strip()
        if not primary_name:
            continue
        aliases_by_primary.setdefault(primary_name, [])

    for primary_name, aliases in (map_name_aliases_by_primary or {}).items():
        normalized_primary_name = str(primary_name or "").strip()
        if not normalized_primary_name:
            continue
        merged_aliases = aliases_by_primary.setdefault(normalized_primary_name, [])
        for alias in aliases or ():
            normalized_alias = str(alias or "").strip()
            if not normalized_alias or normalized_alias in merged_aliases:
                continue
            merged_aliases.append(normalized_alias)

    alias_to_primary = {}
    for primary_name, aliases in aliases_by_primary.items():
        alias_to_primary[str(primary_name).lower()] = primary_name
        for alias in aliases:
            alias_to_primary[str(alias).lower()] = primary_name

    return aliases_by_primary, alias_to_primary


def _canonicalize_map_name(map_name: str, alias_to_primary_map_name: Dict[str, str]) -> str:
    normalized_map_name = str(map_name or "").strip()
    if not normalized_map_name:
        return ""
    return alias_to_primary_map_name.get(normalized_map_name.lower(), normalized_map_name)


def _unique_output_roots(base_output_dir: str, config: EngineConfig) -> List[str]:
    unique_roots = []
    seen = set()
    for candidate_dir in [base_output_dir] + list(config.render.output_fallback_dirs):
        normalized_dir = os.path.abspath(candidate_dir)
        if normalized_dir in seen:
            continue
        unique_roots.append(candidate_dir)
        seen.add(normalized_dir)
    return unique_roots


def _free_space_bytes(path: str) -> int:
    try:
        usage_target = _disk_usage_probe_path(path)
        return int(disk_usage(usage_target).free)
    except Exception:
        return -1


def _scan_output_root_for_max_scene_index(root_dir: str) -> int:
    if not os.path.isdir(root_dir):
        return -1

    max_scene_index = -1
    try:
        for top_level_entry in os.scandir(root_dir):
            if not top_level_entry.is_dir():
                continue

            direct_scene_match = _SCENE_DIR_NAME_PATTERN.match(top_level_entry.name)
            if direct_scene_match:
                max_scene_index = max(max_scene_index, int(direct_scene_match.group(1)))
                continue

            try:
                for child_entry in os.scandir(top_level_entry.path):
                    if not child_entry.is_dir():
                        continue
                    scene_match = _SCENE_DIR_NAME_PATTERN.match(child_entry.name)
                    if scene_match:
                        max_scene_index = max(max_scene_index, int(scene_match.group(1)))
            except Exception:
                continue
    except Exception:
        return -1

    return max_scene_index


def _load_scene_completion_marker_payload(marker_path: str) -> Dict[str, object]:
    try:
        with open(marker_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _infer_scene_index_from_marker_payload_or_dir(marker_payload: Dict[str, object], scene_dir: str) -> int:
    try:
        return int(marker_payload.get("scene_index", -1))
    except Exception:
        pass

    scene_match = _SCENE_DIR_NAME_PATTERN.match(os.path.basename(scene_dir))
    if scene_match:
        try:
            return int(scene_match.group(1))
        except Exception:
            pass
    return -1


def _infer_map_name_from_marker_payload_or_dir(
    marker_payload: Dict[str, object],
    root_dir: str,
    scene_dir: str,
) -> str:
    map_name = str(marker_payload.get("map_name", "") or "").strip()
    if map_name:
        return map_name

    try:
        relative_scene_dir = os.path.relpath(scene_dir, root_dir)
    except Exception:
        relative_scene_dir = scene_dir
    relative_parts = [
        part
        for part in relative_scene_dir.replace("\\", "/").split("/")
        if part and part not in (".", "..")
    ]
    if relative_parts:
        return relative_parts[0]
    return ""


def _is_scene_output_complete(scene_dir: str, config: EngineConfig) -> bool:
    if not _is_dir(scene_dir):
        return False

    if _is_file(_scene_completion_marker_path(scene_dir, config)):
        return True

    if not config.postprocess.enabled:
        try:
            return any(
                entry.is_file()
                and entry.name.lower().endswith((".exr", ".png", ".jpg"))
                for entry in os.scandir(_windows_long_path(scene_dir))
            )
        except Exception:
            return False

    baseline_path = os.path.join(scene_dir, config.postprocess.baseline_file_name)
    trajectory_path = os.path.join(scene_dir, config.postprocess.trajectory_file_name)
    if not _is_file(baseline_path) or not _is_file(trajectory_path):
        return False

    try:
        with open(_windows_long_path(trajectory_path), "r", encoding="utf-8") as handle:
            trajectory_payload = json.load(handle)
    except Exception:
        return False

    camera_order = trajectory_payload.get("camera_order") or []
    if not camera_order:
        return False

    for camera_entry in camera_order:
        output_stem = str(camera_entry.get("output_stem", "")).strip()
        if not output_stem:
            return False
        rgb_path = os.path.join(scene_dir, f"{output_stem}_rgb.mp4")
        if not _is_file(rgb_path):
            return False
        if not any(_is_file(candidate) for candidate in _candidate_depth_output_paths(scene_dir, output_stem)):
            return False

    return True


def _candidate_depth_output_paths(scene_dir: str, output_stem: str) -> List[str]:
    return [
        os.path.join(scene_dir, f"{output_stem}_depth.mkv"),
        os.path.join(scene_dir, f"{output_stem}_depth.npz"),
    ]


def _scene_completion_marker_path(scene_dir: str, config: EngineConfig) -> str:
    return os.path.join(scene_dir, config.render.completion_marker_file_name)


def _delete_matching_files(directory: str, extensions: Sequence[str]) -> None:
    if not _is_dir(directory):
        return

    normalized_extensions = tuple(str(extension).lower() for extension in extensions)
    try:
        for entry in os.scandir(_windows_long_path(directory)):
            if not entry.is_file():
                continue
            if not entry.name.lower().endswith(normalized_extensions):
                continue
            try:
                os.remove(entry.path)
            except Exception:
                continue
    except Exception:
        return


def _remove_empty_camera_output_tree(scene_root: str, camera_dir: str) -> None:
    scene_root = os.path.abspath(scene_root)
    current_dir = os.path.abspath(camera_dir)

    while current_dir.startswith(scene_root) and current_dir != scene_root:
        try:
            if _is_dir(current_dir) and not any(os.scandir(_windows_long_path(current_dir))):
                os.rmdir(_windows_long_path(current_dir))
            else:
                break
        except Exception:
            break
        current_dir = os.path.dirname(current_dir)


def _disk_usage_probe_path(path: str) -> str:
    normalized_path = os.path.abspath(path)
    probe_path = normalized_path

    while probe_path and not os.path.exists(probe_path):
        parent = os.path.dirname(probe_path)
        if not parent or parent == probe_path:
            break
        probe_path = parent

    if os.path.exists(probe_path):
        return probe_path

    drive, _ = os.path.splitdrive(normalized_path)
    if drive:
        return f"{drive}{os.sep}"
    return os.path.abspath(os.sep)


def _log_output_root_selection(primary_dir: str, selected_dir: str, free_bytes: int, min_free_bytes: int) -> None:
    global _OUTPUT_ROOT_SELECTION_STATE
    selection_state = (selected_dir, free_bytes, min_free_bytes)
    if selection_state == _OUTPUT_ROOT_SELECTION_STATE:
        return

    free_gb = max(0.0, float(free_bytes) / float(1024 ** 3))
    reserve_gb = float(min_free_bytes) / float(1024 ** 3)
    if selected_dir == primary_dir:
        unreal.log(
            "[DatasetEngine] Output root selected | "
            f"path={selected_dir} | free_gb={free_gb:.2f} | reserve_gb={reserve_gb:.2f}"
        )
    else:
        unreal.log_warning(
            "[DatasetEngine] Primary output root is low on space. "
            f"Switching output to {selected_dir} | free_gb={free_gb:.2f} | reserve_gb={reserve_gb:.2f}"
        )

    _OUTPUT_ROOT_SELECTION_STATE = selection_state


def _log_scene_index_offset(candidate_roots: List[str], max_scene_index: int, next_scene_index: int) -> None:
    global _SCENE_INDEX_RESOLUTION_STATE
    resolution_state = (tuple(candidate_roots), max_scene_index, next_scene_index)
    if resolution_state == _SCENE_INDEX_RESOLUTION_STATE:
        return

    if max_scene_index >= 0:
        unreal.log(
            "[DatasetEngine] Existing output detected. "
            f"max_scene_index={max_scene_index} | next_scene_index={next_scene_index} | roots={candidate_roots}"
        )
    else:
        unreal.log(
            "[DatasetEngine] No existing scene output detected. "
            f"Starting fresh at scene_index={next_scene_index} | roots={candidate_roots}"
        )

    _SCENE_INDEX_RESOLUTION_STATE = resolution_state


def _scene_folder_name(scene_index: int, config: EngineConfig) -> str:
    zero_pad = max(0, int(config.render.scene_folder_zero_pad))
    if zero_pad > 0:
        return f"scene_{scene_index:0{zero_pad}d}"
    return f"scene_{scene_index}"


def clear_mrq_queue() -> None:
    queue_subsystem = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    queue = queue_subsystem.get_queue()
    for job in list(queue.get_jobs()):
        queue.delete_job(job)


def submit_to_mrq(
    scene_context: SceneExecutionContext,
    config: EngineConfig,
    on_queue_finished: Callable,
    on_individual_job_finished: Callable,
):
    queue_subsystem = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    queue = queue_subsystem.get_queue()
    clear_mrq_queue()

    for camera_name, sequence_path in scene_context.sequence_set.camera_sequence_paths.items():
        exr_job = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
        exr_job.job_name = _mrq_job_name(scene_context, camera_name, "EXR")
        exr_job.sequence = unreal.SoftObjectPath(_to_object_path(sequence_path))
        exr_job.map = unreal.SoftObjectPath(_to_object_path(scene_context.map_path))
        _configure_multilayer_exr_job(exr_job, camera_name, scene_context.output_directory, config)

        if config.render.write_rgb_png:
            png_job = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
            png_job.job_name = _mrq_job_name(scene_context, camera_name, "RGB")
            png_job.sequence = unreal.SoftObjectPath(_to_object_path(sequence_path))
            png_job.map = unreal.SoftObjectPath(_to_object_path(scene_context.map_path))
            _configure_rgb_png_job(png_job, camera_name, scene_context.output_directory, config)

    executor = unreal.MoviePipelinePIEExecutor()
    executor.on_executor_finished_delegate.add_callable_unique(on_queue_finished)
    executor.on_individual_job_work_finished_delegate.add_callable_unique(on_individual_job_finished)
    queue_subsystem.render_queue_with_executor_instance(executor)
    return executor


def _mrq_job_name(scene_context: SceneExecutionContext, camera_name: str, output_kind: str) -> str:
    return f"{scene_context.scene_label}__{camera_name}__{output_kind}"


def validate_render_outputs(scene_context: SceneExecutionContext, config: EngineConfig) -> None:
    issues: List[str] = []
    fatal_issues: List[str] = []
    configured_brightness_camera_indices = {
        camera_index
        for camera_index in getattr(config.render, "rgb_brightness_camera_indices", ())
        if isinstance(camera_index, int) and camera_index >= 0
    }
    brightness_camera_indices = configured_brightness_camera_indices or {
        camera_index
        for camera_index in getattr(config.postprocess, "stereo_camera_indices", ())
        if isinstance(camera_index, int) and camera_index >= 0
    }
    configured_depth_edge_occlusion_camera_indices = {
        camera_index
        for camera_index in getattr(config.render, "depth_edge_occlusion_camera_indices", ())
        if isinstance(camera_index, int) and camera_index >= 0
    }
    depth_edge_occlusion_camera_indices = configured_depth_edge_occlusion_camera_indices or {
        camera_index
        for camera_index in getattr(config.postprocess, "stereo_camera_indices", ())
        if isinstance(camera_index, int) and camera_index >= 0
    }
    configured_edge_occlusion_camera_indices = {
        camera_index
        for camera_index in getattr(config.render, "rgb_edge_occlusion_camera_indices", ())
        if isinstance(camera_index, int) and camera_index >= 0
    }
    edge_occlusion_camera_indices = configured_edge_occlusion_camera_indices or {
        camera_index
        for camera_index in getattr(config.postprocess, "stereo_camera_indices", ())
        if isinstance(camera_index, int) and camera_index >= 0
    }

    for camera_index, camera_name in enumerate(scene_context.camera_rig.camera_names):
        exr_dir = _camera_exr_directory(scene_context.output_directory, camera_name, config)
        exr_files = _list_sequence_files(exr_dir, ".exr")
        if len(exr_files) != config.sequence.frame_count:
            issues.append(
                f"{camera_name}: expected {config.sequence.frame_count} multilayer EXR frames, found {len(exr_files)}"
            )
            continue

        if config.render.validate_depth_after_render:
            validation_issue = _validate_multilayer_depth_payload(exr_files, config)
            if validation_issue:
                issues.append(f"{camera_name}: {validation_issue}")
        if (
            config.render.validate_depth_edge_occlusion_after_render
            and (not depth_edge_occlusion_camera_indices or camera_index in depth_edge_occlusion_camera_indices)
        ):
            depth_edge_occlusion_issue = _validate_depth_edge_occlusion_payload(exr_files, config)
            if depth_edge_occlusion_issue:
                fatal_issues.append(f"{camera_name}: {depth_edge_occlusion_issue}")

        if config.render.write_rgb_png:
            png_dir = _camera_png_directory(scene_context.output_directory, camera_name, config)
            png_files = _list_sequence_files(png_dir, ".png")
            if len(png_files) != config.sequence.frame_count:
                issues.append(
                    f"{camera_name}: expected {config.sequence.frame_count} RGB PNG frames, found {len(png_files)}"
                )
            elif (
                config.render.validate_rgb_brightness_after_render
                and (not brightness_camera_indices or camera_index in brightness_camera_indices)
            ):
                brightness_issue = _validate_rgb_brightness_payload(png_files, config)
                if brightness_issue:
                    fatal_issues.append(f"{camera_name}: {brightness_issue}")
            if (
                config.render.validate_rgb_edge_occlusion_after_render
                and (not edge_occlusion_camera_indices or camera_index in edge_occlusion_camera_indices)
            ):
                edge_occlusion_issue = _validate_rgb_edge_occlusion_payload(png_files, config)
                if edge_occlusion_issue:
                    fatal_issues.append(f"{camera_name}: {edge_occlusion_issue}")

    if issues:
        for issue in issues:
            unreal.log_warning(f"[DatasetEngine] Render validation warning | {issue}")

    if fatal_issues:
        for issue in fatal_issues:
            unreal.log_warning(f"[DatasetEngine] Render validation rejected scene | {issue}")
        raise SceneValidationError("; ".join(fatal_issues))

    unreal.log(
        f"[DatasetEngine] Render validation passed for {scene_context.map_name} scene_{scene_context.scene_index}."
    )


def _configure_multilayer_exr_job(job, camera_name: str, output_directory: str, config: EngineConfig) -> None:
    job_config = job.get_configuration()
    output_setting = _configure_output_setting(
        job_config,
        output_directory,
        _exr_file_name_format(camera_name, config),
        config,
    )
    _configure_common_quality_settings(job_config, config)

    exr_output = job_config.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_EXR)
    exr_output.multilayer = True

    deferred_pass = job_config.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
    deferred_pass.render_main_pass = True
    deferred_pass.disable_multisample_effects = True
    deferred_pass.additional_post_process_materials = _enable_depth_pass(
        deferred_pass.additional_post_process_materials
    )

    # Keep the output deterministic for CV consumption and aligned with Epic's documented
    # post-process-pass workflow: world depth is packed into the multilayer EXR alongside RGB,
    # instead of writing a separate low-dynamic-range preview image for the depth pass.
    output_setting.flush_disk_writes_per_shot = config.render.flush_disk_writes_per_shot


def _configure_rgb_png_job(job, camera_name: str, output_directory: str, config: EngineConfig) -> None:
    job_config = job.get_configuration()
    _configure_output_setting(
        job_config,
        output_directory,
        _png_file_name_format(camera_name, config),
        config,
    )
    _configure_common_quality_settings(job_config, config)

    job_config.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)

    deferred_pass = job_config.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
    deferred_pass.render_main_pass = True
    deferred_pass.disable_multisample_effects = bool(
        getattr(config.render, "rgb_disable_multisample_effects", False)
    )
    deferred_pass.additional_post_process_materials = []


def _configure_output_setting(job_config, output_directory: str, file_name_format: str, config: EngineConfig):
    output_setting = job_config.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
    output_setting.output_directory = unreal.DirectoryPath(output_directory)
    output_setting.file_name_format = file_name_format
    output_setting.output_resolution = unreal.IntPoint(
        config.render.output_resolution_x,
        config.render.output_resolution_y,
    )
    output_setting.zero_pad_frame_numbers = config.render.zero_pad_frame_numbers
    output_setting.override_existing_output = config.render.overwrite_existing_output
    output_setting.flush_disk_writes_per_shot = config.render.flush_disk_writes_per_shot
    output_setting.use_custom_playback_range = True
    output_setting.custom_start_frame = config.sequence.start_frame
    # MRQ's custom playback range uses an exclusive end frame in this pipeline.
    # Request [start, end+1) so a 0..80 sequence emits 81 frames (0000-0080).
    output_setting.custom_end_frame = config.sequence.section_end_frame_exclusive
    output_setting.use_custom_frame_rate = True
    output_setting.output_frame_rate = unreal.FrameRate(config.sequence.fps, 1)
    return output_setting


def _configure_common_quality_settings(job_config, config: EngineConfig) -> None:
    _configure_anti_aliasing_setting(job_config, config)
    _configure_game_overrides(job_config, config)
    _configure_shadow_stability_console_variables(job_config, config)
    _configure_depth_of_field_console_variables(job_config, config)
    _configure_clean_snapshot_console_variables(job_config, config)
    unreal.log(
        "[DatasetEngine] MRQ quality overrides | "
        f"engine_warm_up={config.render.engine_warm_up_count} | "
        f"render_warm_up={config.render.render_warm_up_count} | "
        f"temporal_samples={getattr(config.render, 'temporal_sample_count', 0)} | "
        f"spatial_samples={getattr(config.render, 'spatial_sample_count', 0)} | "
        f"override_aa={getattr(config.render, 'override_anti_aliasing', False)} | "
        f"aa_method={getattr(config.render, 'anti_aliasing_method', '') or 'default'} | "
        f"rgb_disable_multisample={getattr(config.render, 'rgb_disable_multisample_effects', False)} | "
        f"texture_streaming={config.render.texture_streaming_method} | "
        f"cinematic_quality={config.render.cinematic_quality_settings} | "
        f"shadow_stability_cvars={getattr(config.render, 'apply_shadow_stability_cvars', False)} | "
        f"disable_dof={getattr(config.render, 'disable_depth_of_field', False)} | "
        f"clean_snapshot_cvars={getattr(config.render, 'apply_clean_snapshot_cvars', False)}"
    )


def _configure_anti_aliasing_setting(job_config, config: EngineConfig) -> None:
    anti_aliasing_setting = job_config.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
    _safe_set_editor_property(anti_aliasing_setting, "engine_warm_up_count", config.render.engine_warm_up_count)
    _safe_set_editor_property(anti_aliasing_setting, "render_warm_up_count", config.render.render_warm_up_count)
    _safe_set_editor_property(
        anti_aliasing_setting,
        "use_camera_cut_for_warm_up",
        config.render.use_camera_cut_for_warm_up,
    )
    temporal_sample_count = max(0, int(getattr(config.render, "temporal_sample_count", 0) or 0))
    spatial_sample_count = max(0, int(getattr(config.render, "spatial_sample_count", 0) or 0))
    if temporal_sample_count > 0:
        _safe_set_editor_property(
            anti_aliasing_setting,
            "temporal_sample_count",
            temporal_sample_count,
        )
    if spatial_sample_count > 0:
        _safe_set_editor_property(
            anti_aliasing_setting,
            "spatial_sample_count",
            spatial_sample_count,
        )

    override_anti_aliasing = bool(getattr(config.render, "override_anti_aliasing", False))
    anti_aliasing_method_name = str(
        getattr(config.render, "anti_aliasing_method", "") or ""
    ).strip()
    if override_anti_aliasing:
        _safe_set_editor_property(anti_aliasing_setting, "override_anti_aliasing", True)
    if anti_aliasing_method_name:
        resolved_anti_aliasing_method = _resolve_anti_aliasing_method(anti_aliasing_method_name)
        if resolved_anti_aliasing_method is not None:
            _safe_set_editor_property(
                anti_aliasing_setting,
                "anti_aliasing_method",
                resolved_anti_aliasing_method,
            )
        else:
            unreal.log_warning(
                "[DatasetEngine] Unknown MRQ anti-aliasing method requested: "
                f"{anti_aliasing_method_name}"
            )


def _configure_game_overrides(job_config, config: EngineConfig) -> None:
    game_override_setting = job_config.find_or_add_setting_by_class(unreal.MoviePipelineGameOverrideSetting)
    _safe_set_editor_property(
        game_override_setting,
        "cinematic_quality_settings",
        config.render.cinematic_quality_settings,
    )
    _safe_set_editor_property(game_override_setting, "disable_hlods", config.render.disable_hlods)
    _safe_set_editor_property(game_override_setting, "use_lod_zero", config.render.use_lod_zero)
    _safe_set_editor_property(
        game_override_setting,
        "use_high_quality_shadows",
        config.render.use_high_quality_shadows,
    )
    _safe_set_editor_property(
        game_override_setting,
        "flush_grass_streaming",
        config.render.flush_grass_streaming,
    )
    _safe_set_editor_property(
        game_override_setting,
        "flush_streaming_managers",
        config.render.flush_streaming_managers,
    )
    _safe_set_editor_property(
        game_override_setting,
        "override_virtual_texture_feedback_factor",
        config.render.override_virtual_texture_feedback_factor,
    )
    _safe_set_editor_property(
        game_override_setting,
        "virtual_texture_feedback_factor",
        config.render.virtual_texture_feedback_factor,
    )
    _safe_set_editor_property(
        game_override_setting,
        "override_view_distance_scale",
        config.render.override_view_distance_scale,
    )
    _safe_set_editor_property(game_override_setting, "view_distance_scale", config.render.view_distance_scale)

    texture_streaming_method = _resolve_texture_streaming_method(config.render.texture_streaming_method)
    if texture_streaming_method is not None:
        _safe_set_editor_property(game_override_setting, "texture_streaming", texture_streaming_method)


def _configure_shadow_stability_console_variables(job_config, config: EngineConfig) -> None:
    if not bool(getattr(config.render, "apply_shadow_stability_cvars", False)):
        return

    console_variable_setting_class = getattr(unreal, "MoviePipelineConsoleVariableSetting", None)
    if console_variable_setting_class is None:
        unreal.log_warning("[DatasetEngine] MoviePipelineConsoleVariableSetting is unavailable; shadow stability CVars were skipped.")
        return

    setting = job_config.find_or_add_setting_by_class(console_variable_setting_class)
    cvar_pairs = list(getattr(config.render, "shadow_stability_cvars", ()) or ())
    applied_count = 0
    failed_names = []

    for raw_name, raw_value in cvar_pairs:
        name = str(raw_name).strip()
        if not name:
            continue
        try:
            value = float(raw_value)
        except Exception:
            failed_names.append(name)
            continue

        if _apply_movie_pipeline_console_variable(setting, name, value):
            applied_count += 1
        else:
            failed_names.append(name)

    if applied_count:
        unreal.log(f"[DatasetEngine] MRQ shadow stability CVars applied: {applied_count}")
    if failed_names:
        unreal.log_warning(
            "[DatasetEngine] Some shadow stability CVars could not be applied: "
            + ", ".join(failed_names[:12])
        )


def _configure_depth_of_field_console_variables(job_config, config: EngineConfig) -> None:
    if not bool(getattr(config.render, "disable_depth_of_field", False)):
        return

    console_variable_setting_class = getattr(unreal, "MoviePipelineConsoleVariableSetting", None)
    if console_variable_setting_class is None:
        unreal.log_warning("[DatasetEngine] MoviePipelineConsoleVariableSetting is unavailable; DOF disable CVars were skipped.")
        return

    setting = job_config.find_or_add_setting_by_class(console_variable_setting_class)
    cvar_pairs = list(getattr(config.render, "disable_depth_of_field_cvars", ()) or ())
    applied_count = 0
    failed_names = []

    for raw_name, raw_value in cvar_pairs:
        name = str(raw_name).strip()
        if not name:
            continue
        try:
            value = float(raw_value)
        except Exception:
            failed_names.append(name)
            continue

        if _apply_movie_pipeline_console_variable(setting, name, value):
            applied_count += 1
        else:
            failed_names.append(name)

    if applied_count:
        unreal.log(f"[DatasetEngine] MRQ depth-of-field disable CVars applied: {applied_count}")
    if failed_names:
        unreal.log_warning(
            "[DatasetEngine] Some depth-of-field disable CVars could not be applied: "
            + ", ".join(failed_names[:12])
        )


def _configure_clean_snapshot_console_variables(job_config, config: EngineConfig) -> None:
    if not bool(getattr(config.render, "apply_clean_snapshot_cvars", False)):
        return

    console_variable_setting_class = getattr(unreal, "MoviePipelineConsoleVariableSetting", None)
    if console_variable_setting_class is None:
        unreal.log_warning(
            "[DatasetEngine] MoviePipelineConsoleVariableSetting is unavailable; clean snapshot CVars were skipped."
        )
        return

    setting = job_config.find_or_add_setting_by_class(console_variable_setting_class)
    cvar_pairs = list(getattr(config.render, "clean_snapshot_cvars", ()) or ())
    applied_count = 0
    failed_names = []

    for raw_name, raw_value in cvar_pairs:
        name = str(raw_name).strip()
        if not name:
            continue
        try:
            value = float(raw_value)
        except Exception:
            failed_names.append(name)
            continue

        if _apply_movie_pipeline_console_variable(setting, name, value):
            applied_count += 1
        else:
            failed_names.append(name)

    if applied_count:
        unreal.log(f"[DatasetEngine] MRQ clean snapshot CVars applied: {applied_count}")
    if failed_names:
        unreal.log_warning(
            "[DatasetEngine] Some clean snapshot CVars could not be applied: "
            + ", ".join(failed_names[:12])
        )


def _apply_movie_pipeline_console_variable(setting, name: str, value: float) -> bool:
    try:
        add_or_update = getattr(setting, "add_or_update_console_variable", None)
        if callable(add_or_update):
            add_or_update(name, value)
            return True
    except Exception:
        pass

    try:
        console_variables = setting.get_editor_property("console_variables")
        console_variables[name] = value
        setting.set_editor_property("console_variables", console_variables)
        return True
    except Exception:
        pass

    try:
        existing = getattr(setting, "console_variables", None)
        if existing is not None:
            existing[name] = value
            return True
    except Exception:
        pass

    return False


def _enable_depth_pass(existing_passes) -> List[object]:
    depth_material = unreal.load_asset(DEPTH_MATERIAL_PATH)
    if depth_material is None:
        raise RuntimeError(f"[DatasetEngine] Could not load WorldDepth material at {DEPTH_MATERIAL_PATH}")

    passes = list(existing_passes) if existing_passes else []
    depth_pass = None

    for post_process_pass in passes:
        material = post_process_pass.material
        material_path = material.get_path_name() if material else ""
        if material_path.startswith(DEPTH_MATERIAL_PATH):
            depth_pass = post_process_pass
            break

    if depth_pass is None:
        depth_pass = unreal.MoviePipelinePostProcessPass(
            enabled=True,
            name="ZDepth",
            material=depth_material,
            high_precision_output=True,
        )
        passes.append(depth_pass)
        return passes

    depth_pass.enabled = True
    depth_pass.name = "ZDepth"
    depth_pass.material = depth_material
    depth_pass.high_precision_output = True
    return passes


def _camera_exr_directory(output_directory: str, camera_name: str, config: EngineConfig) -> str:
    return os.path.join(
        output_directory,
        _camera_output_token(camera_name, config),
        _exr_output_folder_name(config),
    ).replace("\\", "/")


def _camera_png_directory(output_directory: str, camera_name: str, config: EngineConfig) -> str:
    return os.path.join(
        output_directory,
        _camera_output_token(camera_name, config),
        _png_output_folder_name(config),
    ).replace("\\", "/")


def _exr_file_name_format(camera_name: str, config: EngineConfig) -> str:
    camera_token = _camera_output_token(camera_name, config)
    return f"{camera_token}/{_exr_output_folder_name(config)}/{camera_token}.{{frame_number}}"


def _png_file_name_format(camera_name: str, config: EngineConfig) -> str:
    camera_token = _camera_output_token(camera_name, config)
    return f"{camera_token}/{_png_output_folder_name(config)}/{camera_token}.{{frame_number}}"


def _list_sequence_files(directory: str, extension: str) -> List[str]:
    if not _is_dir(directory):
        return []
    files = [
        os.path.join(directory, filename).replace("\\", "/")
        for filename in os.listdir(_windows_long_path(directory))
        if filename.lower().endswith(extension.lower())
    ]
    files.sort()
    return files


def _validate_multilayer_depth_payload(exr_files: Sequence[str], config: EngineConfig) -> Optional[str]:
    channels = _load_openexr_channels(exr_files[0])
    if channels is None:
        return _warn_unavailable_depth_validation()

    depth_channel_names = [
        channel_name
        for channel_name in channels
        if any(token in channel_name.lower() for token in ("depth", "zdepth", "worlddepth"))
    ]
    if not depth_channel_names:
        return f"multilayer EXR is missing a channel with 'depth' in the name: {channels}"

    channel_name = depth_channel_names[0]
    sample_files = _pick_sample_files(exr_files, config.render.depth_validation_sample_frames)

    min_mid_ratio = None
    max_value = None
    min_value = None

    for exr_path in sample_files:
        channel_values = _read_openexr_channel(exr_path, channel_name)
        if not channel_values:
            return f"depth channel {channel_name} in {os.path.basename(exr_path)} was empty"

        stats = _float_array_stats(channel_values)
        if min_mid_ratio is None or stats["mid_ratio"] < min_mid_ratio:
            min_mid_ratio = stats["mid_ratio"]
        if max_value is None or stats["max"] > max_value:
            max_value = stats["max"]
        if min_value is None or stats["min"] < min_value:
            min_value = stats["min"]

    # A healthy metric depth layer should contain a meaningful amount of values between
    # the extrema, not collapse into an almost binary 0/1 image. This check is intentionally
    # conservative; it only warns when the sampled depth channel is nearly all endpoint values.
    if min_mid_ratio is not None and min_mid_ratio < config.render.depth_validation_warn_mid_ratio_below:
        return (
            f"depth channel {channel_name} looks quantized or binary "
            f"(min={min_value}, max={max_value}, min_mid_ratio={min_mid_ratio:.6f})"
        )

    unreal.log(
        "[DatasetEngine] Depth sanity check passed | "
        f"channel={channel_name} | min={min_value} | max={max_value} | min_mid_ratio={min_mid_ratio:.6f}"
    )
    return None


def _validate_depth_edge_occlusion_payload(exr_files: Sequence[str], config: EngineConfig) -> Optional[str]:
    channels = _load_openexr_channels(exr_files[0])
    if channels is None:
        return _warn_unavailable_depth_validation()

    depth_channel_names = [
        channel_name
        for channel_name in channels
        if any(token in channel_name.lower() for token in ("depth", "zdepth", "worlddepth"))
    ]
    if not depth_channel_names:
        return f"multilayer EXR is missing a channel with 'depth' in the name: {channels}"

    channel_name = depth_channel_names[0]
    window_span = max(1, int(getattr(config.render, "depth_edge_occlusion_window_frame_span", 24)))
    sample_count_per_window = max(
        1,
        int(getattr(config.render, "depth_edge_occlusion_sample_count_per_window", 4)),
    )
    min_rejected_sample_count = max(
        1,
        int(getattr(config.render, "depth_edge_occlusion_min_rejected_sample_count", 3)),
    )
    near_depth_threshold_cm = max(
        1.0,
        float(getattr(config.render, "depth_edge_occlusion_near_depth_threshold_cm", 250.0)),
    )
    min_near_pixel_ratio = max(
        0.0,
        min(1.0, float(getattr(config.render, "depth_edge_occlusion_min_near_pixel_ratio", 0.98))),
    )

    start_window_samples = _pick_edge_window_sample_files(
        exr_files,
        start_index=0,
        window_span=window_span,
        sample_count=sample_count_per_window,
    )
    end_window_samples = _pick_edge_window_sample_files(
        exr_files,
        start_index=max(0, len(exr_files) - window_span),
        window_span=window_span,
        sample_count=sample_count_per_window,
    )

    rejected_window_summaries = []
    for window_name, sample_files in (("start", start_window_samples), ("end", end_window_samples)):
        rejected_samples = []
        for exr_path in sample_files:
            channel_values = _read_openexr_channel(exr_path, channel_name)
            if not channel_values:
                return f"depth channel {channel_name} in {os.path.basename(exr_path)} was empty"

            near_ratio, finite_ratio = _measure_depth_near_ratio(channel_values, near_depth_threshold_cm)
            if finite_ratio <= 0.0:
                return f"depth channel {channel_name} in {os.path.basename(exr_path)} had no finite values"
            if near_ratio >= min_near_pixel_ratio:
                rejected_samples.append(
                    (
                        os.path.basename(exr_path),
                        near_ratio,
                        finite_ratio,
                    )
                )

        if len(rejected_samples) >= min_rejected_sample_count:
            rejected_window_summaries.append((window_name, rejected_samples))

    if not rejected_window_summaries:
        return None

    formatted_windows = []
    for window_name, rejected_samples in rejected_window_summaries:
        formatted_windows.append(
            f"{window_name} window near-depth frames="
            + ", ".join(
                f"{file_name}(near_ratio={near_ratio:.3f}, finite_ratio={finite_ratio:.3f})"
                for file_name, near_ratio, finite_ratio in rejected_samples
            )
        )
    return (
        "depth edge-window frames appear dominated by a near surface: "
        + " | ".join(formatted_windows)
    )


def _validate_rgb_brightness_payload(png_files: Sequence[str], config: EngineConfig) -> Optional[str]:
    sample_files = _pick_sample_files(png_files, config.render.rgb_brightness_sample_frames)
    if not sample_files:
        return "no RGB PNG frames were available for brightness validation"

    mean_lumas: List[float] = []
    non_dark_ratios: List[float] = []
    passing_sample_count = 0
    dark_threshold = max(0, min(255, int(config.render.rgb_brightness_dark_pixel_threshold)))
    min_frame_mean_luma = float(getattr(config.render, "rgb_brightness_min_frame_mean_luma", 0.05))
    min_frame_non_dark_ratio = float(getattr(config.render, "rgb_brightness_min_frame_non_dark_ratio", 0.08))

    for png_path in sample_files:
        mean_luma, non_dark_ratio = _measure_png_brightness(png_path, dark_threshold)
        mean_lumas.append(mean_luma)
        non_dark_ratios.append(non_dark_ratio)
        if mean_luma >= min_frame_mean_luma and non_dark_ratio >= min_frame_non_dark_ratio:
            passing_sample_count += 1

    average_mean_luma = sum(mean_lumas) / float(len(mean_lumas))
    average_non_dark_ratio = sum(non_dark_ratios) / float(len(non_dark_ratios))
    min_passing_sample_count = max(
        1,
        min(
            len(sample_files),
            int(getattr(config.render, "rgb_brightness_min_passing_sample_count", 3)),
        ),
    )
    if (
        average_mean_luma < float(config.render.rgb_brightness_min_mean_luma)
        or average_non_dark_ratio < float(config.render.rgb_brightness_min_non_dark_ratio)
        or passing_sample_count < min_passing_sample_count
    ):
        return (
            "RGB frames are too dark "
            f"(mean_luma={average_mean_luma:.4f}, non_dark_ratio={average_non_dark_ratio:.4f}, "
            f"passing_samples={passing_sample_count}/{len(sample_files)}, dark_threshold={dark_threshold})"
        )

    unreal.log(
        "[DatasetEngine] RGB brightness check passed | "
        f"mean_luma={average_mean_luma:.4f} | non_dark_ratio={average_non_dark_ratio:.4f} | "
        f"passing_samples={passing_sample_count}/{len(sample_files)}"
    )
    return None


def _validate_rgb_edge_occlusion_payload(png_files: Sequence[str], config: EngineConfig) -> Optional[str]:
    if not png_files:
        return "no RGB PNG frames were available for edge-window occlusion validation"

    window_span = max(1, int(getattr(config.render, "rgb_edge_occlusion_window_frame_span", 8)))
    sample_count_per_window = max(
        1,
        int(getattr(config.render, "rgb_edge_occlusion_sample_count_per_window", 4)),
    )
    min_rejected_sample_count = max(
        1,
        int(getattr(config.render, "rgb_edge_occlusion_min_rejected_sample_count", 3)),
    )
    max_frame_luma_stddev = max(
        0.0,
        float(getattr(config.render, "rgb_edge_occlusion_max_frame_luma_stddev", 12.0)),
    )
    max_center_luma_stddev = max(
        0.0,
        float(getattr(config.render, "rgb_edge_occlusion_max_center_luma_stddev", 6.0)),
    )

    start_window_samples = _pick_edge_window_sample_files(
        png_files,
        start_index=0,
        window_span=window_span,
        sample_count=sample_count_per_window,
    )
    end_window_samples = _pick_edge_window_sample_files(
        png_files,
        start_index=max(0, len(png_files) - window_span),
        window_span=window_span,
        sample_count=sample_count_per_window,
    )

    window_checks = (
        ("start", start_window_samples),
        ("end", end_window_samples),
    )
    rejected_window_summaries = []

    for window_name, sample_files in window_checks:
        low_variance_samples = []
        for png_path in sample_files:
            frame_stddev, center_stddev = _measure_png_luma_stddevs(png_path)
            if frame_stddev <= max_frame_luma_stddev and center_stddev <= max_center_luma_stddev:
                low_variance_samples.append(
                    (
                        os.path.basename(png_path),
                        frame_stddev,
                        center_stddev,
                    )
                )

        if len(low_variance_samples) >= min_rejected_sample_count:
            rejected_window_summaries.append(
                (
                    window_name,
                    low_variance_samples,
                )
            )

    if not rejected_window_summaries:
        return None

    formatted_windows = []
    for window_name, low_variance_samples in rejected_window_summaries:
        formatted_windows.append(
            f"{window_name} window low-variance frames="
            + ", ".join(
                f"{file_name}(std={frame_stddev:.2f}, center_std={center_stddev:.2f})"
                for file_name, frame_stddev, center_stddev in low_variance_samples
            )
        )
    return (
        "RGB edge-window frames appear fully occluded by a near surface: "
        + " | ".join(formatted_windows)
    )


def _measure_png_brightness(png_path: str, dark_threshold: int) -> tuple:
    width, height, image_data, color_type = _read_png_image_data(png_path)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"PNG image has invalid dimensions: {png_path}")

    total_luma = 0.0
    non_dark_pixels = 0
    pixel_count = width * height

    if color_type == 0:
        for value in image_data:
            luma = float(value) / 255.0
            total_luma += luma
            if value > dark_threshold:
                non_dark_pixels += 1
    elif color_type == 2:
        for offset in range(0, len(image_data), 3):
            luma = _rgb_luma(image_data[offset], image_data[offset + 1], image_data[offset + 2])
            total_luma += luma
            if luma > (float(dark_threshold) / 255.0):
                non_dark_pixels += 1
    elif color_type == 4:
        for offset in range(0, len(image_data), 2):
            grayscale = image_data[offset]
            alpha = image_data[offset + 1]
            luma = (float(grayscale) / 255.0) * (float(alpha) / 255.0)
            total_luma += luma
            if luma > (float(dark_threshold) / 255.0):
                non_dark_pixels += 1
    elif color_type == 6:
        for offset in range(0, len(image_data), 4):
            alpha = float(image_data[offset + 3]) / 255.0
            luma = _rgb_luma(image_data[offset], image_data[offset + 1], image_data[offset + 2]) * alpha
            total_luma += luma
            if luma > (float(dark_threshold) / 255.0):
                non_dark_pixels += 1
    else:
        raise RuntimeError(f"Unsupported PNG color type for brightness validation: {color_type}")

    return total_luma / float(pixel_count), float(non_dark_pixels) / float(pixel_count)


def _measure_png_luma_stddevs(png_path: str) -> tuple:
    width, height, image_data, color_type = _read_png_image_data(png_path)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"PNG image has invalid dimensions: {png_path}")

    center_min_x = int(width * 0.25)
    center_max_x = max(center_min_x + 1, int(width * 0.75))
    center_min_y = int(height * 0.25)
    center_max_y = max(center_min_y + 1, int(height * 0.75))

    total_sum = 0.0
    total_sum_sq = 0.0
    center_sum = 0.0
    center_sum_sq = 0.0
    center_pixel_count = 0
    pixel_count = width * height

    pixel_index = 0
    for y in range(height):
        for x in range(width):
            luma = _png_pixel_luma(image_data, color_type, pixel_index)
            total_sum += luma
            total_sum_sq += (luma * luma)
            if center_min_x <= x < center_max_x and center_min_y <= y < center_max_y:
                center_sum += luma
                center_sum_sq += (luma * luma)
                center_pixel_count += 1
            pixel_index += 1

    frame_stddev = _standard_deviation_from_sums(total_sum, total_sum_sq, pixel_count)
    center_stddev = _standard_deviation_from_sums(
        center_sum,
        center_sum_sq,
        max(1, center_pixel_count),
    )
    return frame_stddev, center_stddev


def _png_pixel_luma(image_data, color_type: int, pixel_index: int) -> float:
    if color_type == 0:
        return float(image_data[pixel_index])
    if color_type == 2:
        offset = pixel_index * 3
        return _rgb_luma(
            image_data[offset],
            image_data[offset + 1],
            image_data[offset + 2],
        ) * 255.0
    if color_type == 4:
        offset = pixel_index * 2
        grayscale = float(image_data[offset])
        alpha = float(image_data[offset + 1]) / 255.0
        return grayscale * alpha
    if color_type == 6:
        offset = pixel_index * 4
        alpha = float(image_data[offset + 3]) / 255.0
        return (
            _rgb_luma(
                image_data[offset],
                image_data[offset + 1],
                image_data[offset + 2],
            )
            * 255.0
            * alpha
        )
    raise RuntimeError(f"Unsupported PNG color type for luma stddev validation: {color_type}")


def _standard_deviation_from_sums(value_sum: float, value_sum_sq: float, sample_count: int) -> float:
    if sample_count <= 0:
        return 0.0
    mean_value = value_sum / float(sample_count)
    variance = max(0.0, (value_sum_sq / float(sample_count)) - (mean_value * mean_value))
    return math.sqrt(variance)


def _pick_edge_window_sample_files(
    sequence_files: Sequence[str],
    *,
    start_index: int,
    window_span: int,
    sample_count: int,
) -> List[str]:
    if not sequence_files:
        return []

    bounded_start_index = max(0, min(len(sequence_files) - 1, int(start_index)))
    bounded_end_index = min(
        len(sequence_files) - 1,
        bounded_start_index + max(0, int(window_span) - 1),
    )
    candidate_indices = list(range(bounded_start_index, bounded_end_index + 1))
    if not candidate_indices:
        return []

    sample_count = max(1, min(len(candidate_indices), int(sample_count)))
    if sample_count >= len(candidate_indices):
        return [sequence_files[index] for index in candidate_indices]

    sampled_indices = []
    for sample_index in range(sample_count):
        alpha = float(sample_index) / float(max(1, sample_count - 1))
        candidate_offset = int(round(alpha * float(len(candidate_indices) - 1)))
        sampled_indices.append(candidate_indices[candidate_offset])

    deduped_indices = []
    seen = set()
    for candidate_index in sampled_indices:
        if candidate_index in seen:
            continue
        seen.add(candidate_index)
        deduped_indices.append(candidate_index)
    return [sequence_files[index] for index in deduped_indices]


def _read_png_image_data(png_path: str) -> tuple:
    with open(_windows_long_path(png_path), "rb") as handle:
        payload = handle.read()

    signature = b"\x89PNG\r\n\x1a\n"
    if not payload.startswith(signature):
        raise RuntimeError(f"File is not a PNG image: {png_path}")

    offset = len(signature)
    width = height = bit_depth = color_type = None
    compressed_chunks = []

    while offset + 8 <= len(payload):
        chunk_length = struct.unpack(">I", payload[offset : offset + 4])[0]
        chunk_type = payload[offset + 4 : offset + 8]
        chunk_data_start = offset + 8
        chunk_data_end = chunk_data_start + chunk_length
        chunk_data = payload[chunk_data_start:chunk_data_end]
        offset = chunk_data_end + 4

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
                ">IIBBBBB",
                chunk_data,
            )
            if compression != 0 or filter_method != 0 or interlace != 0:
                raise RuntimeError(f"Unsupported PNG encoding for brightness validation: {png_path}")
            if bit_depth != 8:
                raise RuntimeError(f"Unsupported PNG bit depth for brightness validation: {bit_depth}")
        elif chunk_type == b"IDAT":
            compressed_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if width is None or height is None or color_type is None:
        raise RuntimeError(f"PNG image is missing IHDR metadata: {png_path}")

    bytes_per_pixel = _png_bytes_per_pixel(color_type, bit_depth)
    raw = zlib.decompress(b"".join(compressed_chunks))
    stride = width * bytes_per_pixel
    expected_size = height * (stride + 1)
    if len(raw) < expected_size:
        raise RuntimeError(f"PNG image data is truncated: {png_path}")

    reconstructed = bytearray(height * stride)
    raw_offset = 0
    recon_offset = 0
    previous_row = bytearray(stride)

    for _ in range(height):
        filter_type = raw[raw_offset]
        raw_offset += 1
        current_row = bytearray(raw[raw_offset : raw_offset + stride])
        raw_offset += stride
        _apply_png_filter(current_row, previous_row, filter_type, bytes_per_pixel)
        reconstructed[recon_offset : recon_offset + stride] = current_row
        recon_offset += stride
        previous_row = current_row

    return width, height, bytes(reconstructed), color_type


def _png_bytes_per_pixel(color_type: int, bit_depth: int) -> int:
    if bit_depth != 8:
        raise RuntimeError(f"Unsupported PNG bit depth: {bit_depth}")

    if color_type == 0:
        return 1
    if color_type == 2:
        return 3
    if color_type == 4:
        return 2
    if color_type == 6:
        return 4
    raise RuntimeError(f"Unsupported PNG color type: {color_type}")


def _apply_png_filter(current_row: bytearray, previous_row: bytearray, filter_type: int, bytes_per_pixel: int) -> None:
    if filter_type == 0:
        return

    if filter_type == 1:
        for index in range(len(current_row)):
            left = current_row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            current_row[index] = (current_row[index] + left) & 0xFF
        return

    if filter_type == 2:
        for index in range(len(current_row)):
            up = previous_row[index] if index < len(previous_row) else 0
            current_row[index] = (current_row[index] + up) & 0xFF
        return

    if filter_type == 3:
        for index in range(len(current_row)):
            left = current_row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            up = previous_row[index] if index < len(previous_row) else 0
            current_row[index] = (current_row[index] + ((left + up) // 2)) & 0xFF
        return

    if filter_type == 4:
        for index in range(len(current_row)):
            left = current_row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            up = previous_row[index] if index < len(previous_row) else 0
            up_left = previous_row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            current_row[index] = (current_row[index] + _png_paeth_predictor(left, up, up_left)) & 0xFF
        return

    raise RuntimeError(f"Unsupported PNG filter type: {filter_type}")


def _png_paeth_predictor(left: int, up: int, up_left: int) -> int:
    predictor = left + up - up_left
    left_distance = abs(predictor - left)
    up_distance = abs(predictor - up)
    up_left_distance = abs(predictor - up_left)
    if left_distance <= up_distance and left_distance <= up_left_distance:
        return left
    if up_distance <= up_left_distance:
        return up
    return up_left


def _rgb_luma(red: int, green: int, blue: int) -> float:
    return (
        (0.2126 * float(red))
        + (0.7152 * float(green))
        + (0.0722 * float(blue))
    ) / 255.0


def _load_openexr_channels(exr_path: str) -> Optional[List[str]]:
    openexr_module, _ = _try_import_openexr_modules()
    if openexr_module is None:
        return None

    input_file = openexr_module.InputFile(_windows_long_path(exr_path))
    try:
        header = input_file.header()
        channels = header.get("channels", {})
        return sorted(channels.keys())
    finally:
        _close_openexr_file(input_file)


def _read_openexr_channel(exr_path: str, channel_name: str) -> List[float]:
    openexr_module, imath_module = _try_import_openexr_modules()
    if openexr_module is None or imath_module is None:
        return []

    input_file = openexr_module.InputFile(_windows_long_path(exr_path))
    try:
        pixel_type = imath_module.PixelType(imath_module.PixelType.FLOAT)
        raw = input_file.channel(channel_name, pixel_type)
        values = array("f")
        values.frombytes(raw)
        return list(values)
    finally:
        _close_openexr_file(input_file)


def _try_import_openexr_modules():
    try:
        import OpenEXR  # type: ignore
        import Imath  # type: ignore

        return OpenEXR, Imath
    except Exception:
        return None, None


def _close_openexr_file(input_file) -> None:
    close_fn = getattr(input_file, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _warn_unavailable_depth_validation() -> Optional[str]:
    global _DEPTH_VALIDATION_WARNING_EMITTED

    ffmpeg_path = which("ffmpeg")
    if not _DEPTH_VALIDATION_WARNING_EMITTED:
        unreal.log_warning(
            "[DatasetEngine] Skipping numeric multilayer depth validation because the OpenEXR Python module "
            "is not available in the Unreal Python environment. Frame-count validation still ran. "
            f"ffmpeg_available={'yes' if ffmpeg_path else 'no'}"
        )
        _DEPTH_VALIDATION_WARNING_EMITTED = True
    return None


def _resolve_texture_streaming_method(method_name: str):
    if not method_name:
        return None

    enum_type = getattr(unreal, "MoviePipelineTextureStreamingMethod", None)
    if enum_type is None:
        return None

    normalized_name = str(method_name).strip().upper()
    candidates = [
        normalized_name,
        f"MoviePipelineTextureStreamingMethod::{normalized_name}",
        f"TSM_{normalized_name}",
    ]

    for candidate_name in candidates:
        try:
            return getattr(enum_type, candidate_name)
        except Exception:
            pass

    for attribute_name in dir(enum_type):
        if attribute_name.upper() == normalized_name or attribute_name.upper().endswith(normalized_name):
            try:
                return getattr(enum_type, attribute_name)
            except Exception:
                pass

    unreal.log_warning(f"[DatasetEngine] Unknown texture streaming method requested: {method_name}")
    return None


def _resolve_anti_aliasing_method(method_name: str):
    normalized_method_name = str(method_name or "").strip().lower().replace("-", "_")
    if not normalized_method_name:
        return None

    enum_type_candidates = (
        getattr(unreal, "MoviePipelineAntiAliasingMethod", None),
        getattr(unreal, "AntiAliasingMethod", None),
    )
    candidate_names_by_method = {
        "none": ("AAM_NONE", "NONE", "NO_AA"),
        "fxaa": ("AAM_FXAA", "FXAA"),
        "taa": ("AAM_TAA", "TAA"),
        "msaa": ("AAM_MSAA", "MSAA"),
        "tsr": ("AAM_TSR", "TSR"),
    }
    candidate_names = candidate_names_by_method.get(
        normalized_method_name,
        (normalized_method_name.upper(),),
    )

    for enum_type in enum_type_candidates:
        if enum_type is None:
            continue
        for candidate_name in candidate_names:
            try:
                return getattr(enum_type, candidate_name)
            except Exception:
                continue
        for attribute_name in dir(enum_type):
            normalized_attribute_name = str(attribute_name).strip().lower()
            if normalized_attribute_name.endswith(normalized_method_name):
                try:
                    return getattr(enum_type, attribute_name)
                except Exception:
                    pass

    return None


def _safe_set_editor_property(target, property_name: str, value) -> None:
    if target is None:
        return
    try:
        target.set_editor_property(property_name, value)
    except Exception:
        pass


def _pick_sample_files(exr_files: Sequence[str], requested_frames: Sequence[int]) -> List[str]:
    if not exr_files:
        return []

    sample_files: List[str] = []
    max_index = len(exr_files) - 1
    for frame_number in requested_frames:
        clamped_index = min(max(frame_number, 0), max_index)
        sample_path = exr_files[clamped_index]
        if sample_path not in sample_files:
            sample_files.append(sample_path)
    if not sample_files:
        sample_files.append(exr_files[0])
    return sample_files


def _float_array_stats(values: Sequence[float]):
    minimum = min(values)
    maximum = max(values)
    if minimum == maximum:
        return {
            "min": minimum,
            "max": maximum,
            "mid_ratio": 0.0,
        }

    low = minimum + ((maximum - minimum) * 0.001)
    high = maximum - ((maximum - minimum) * 0.001)
    mid_count = 0
    for value in values:
        if low < value < high:
            mid_count += 1

    return {
        "min": minimum,
        "max": maximum,
        "mid_ratio": float(mid_count) / float(len(values)),
    }


def _measure_depth_near_ratio(values: Sequence[float], near_depth_threshold_cm: float):
    finite_count = 0
    near_count = 0
    total_count = len(values)
    for value in values:
        if not math.isfinite(value):
            continue
        finite_count += 1
        if value <= near_depth_threshold_cm:
            near_count += 1

    if finite_count <= 0 or total_count <= 0:
        return 0.0, 0.0
    return (
        float(near_count) / float(finite_count),
        float(finite_count) / float(total_count),
    )


def _to_object_path(asset_path: str) -> str:
    normalized = normalize_asset_path(asset_path)
    return f"{normalized}.{asset_leaf_name(normalized)}"
