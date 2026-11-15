import importlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


TARGET_MAP_PATH = ""
OUTPUT_ROOT = "./_workspace/legal selection"
GRID_DIVISIONS_X = 28
GRID_DIVISIONS_Y = 28
MAX_RENDERED_SELECTIONS = 0
GRID_BBOX_PADDING_RATIO = 0.05
GRID_BBOX_MIN_PADDING_CM = 120.0
SCREENSHOT_RESOLUTION_X = 1280
SCREENSHOT_RESOLUTION_Y = 1280
SCREENSHOT_TIMEOUT_SECONDS = 45.0
RANDOM_SEED = 77
CLEAR_EXISTING_MAP_OUTPUT = False
PREVIEW_CHARACTER_MESH_PATH = ""
PREVIEW_ANIMATION_PATH = ""
PREVIEW_POSE_MODE = "reference_pose"
PREVIEW_CHARACTER_SORT_SEED = ""


def _reload_dataset_engine_modules():
    module_names = (
        "ue_dataset_engine.models",
        "ue_dataset_engine.config",
        "ue_dataset_engine.asset_utils",
        "ue_dataset_engine.scene_builder",
    )
    for module_name in module_names:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
        else:
            importlib.import_module(module_name)


def _current_editor_map_path() -> str:
    editor_subsystem = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    editor_world = editor_subsystem.get_editor_world()
    if editor_world is None:
        raise RuntimeError("[DatasetEngine] No editor world is currently loaded.")

    map_path = str(editor_world.get_path_name())
    if "." in map_path:
        map_path = map_path.split(".", 1)[0]
    return map_path


def _resolve_target_map_path(asset_utils_module) -> str:
    candidate_map_path = str(TARGET_MAP_PATH or "").strip()
    if not candidate_map_path:
        candidate_map_path = _current_editor_map_path()
    candidate_map_path = asset_utils_module.normalize_asset_path(candidate_map_path)
    if not unreal.EditorAssetLibrary.does_asset_exist(candidate_map_path):
        raise RuntimeError(f"[DatasetEngine] Target map asset does not exist: {candidate_map_path}")
    return candidate_map_path


def _build_base_config(config_module, map_path: str):
    config = config_module.build_default_config()
    config.map_candidates = [map_path]
    config.preferred_first_map = map_path
    config.preferred_map_order = [map_path]
    config.random_seed = int(RANDOM_SEED)
    config.total_scene_limit = 1
    config.scenes_per_map = 1
    config.round_robin_maps = False
    config.source_import.enabled = False
    config.postprocess.enabled = False
    config.render.write_rgb_png = False
    config.render.overwrite_existing_output = False
    config.render.resume_scene_index_from_existing_output = False
    config.camera_rig.camera_count = 1
    config.camera_rig.require_subject_framing_for_keyframe_candidates = True
    config.camera_rig.validate_dense_subject_framing = False
    config.camera_rig.validate_dense_camera_trajectory = False
    config.camera_rig.validate_dense_camera_motion = False
    config.camera_rig.enable_spawn_point_trajectory_bank = False
    config.camera_rig.trajectory_bank_reuse_limit_per_build = 0
    config.camera_rig.render_multiple_trajectories_per_spawn = False
    config.camera_rig.subject_safe_framing_include_feet = True
    config.camera_rig.subject_safe_framing_include_bounds = True
    config.camera_rig.preserve_all_legal_camera_candidates = False
    config.camera_rig.hemisphere_max_candidates_per_keyframe = 48
    config.max_scene_generation_attempts = 1
    config.max_render_retries_per_scene = 0

    if str(PREVIEW_CHARACTER_MESH_PATH or "").strip():
        config.character_mesh_candidates = [str(PREVIEW_CHARACTER_MESH_PATH).strip()]
        config.character_discovery_roots = []
    if str(PREVIEW_ANIMATION_PATH or "").strip():
        config.animation_candidates = [str(PREVIEW_ANIMATION_PATH).strip()]
        config.animation_discovery_roots = []

    return config


def _destroy_actor(actor) -> None:
    if actor is None:
        return
    try:
        unreal.EditorLevelLibrary.destroy_actor(actor)
    except Exception:
        pass


def _timestamp_utc() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _vector_to_tuple(vector) -> Tuple[float, float, float]:
    return (float(vector.x), float(vector.y), float(vector.z))


def _vector_to_dict(vector) -> Dict[str, float]:
    return {"x": float(vector.x), "y": float(vector.y), "z": float(vector.z)}


def _rotator_to_dict(rotator) -> Dict[str, float]:
    return {
        "pitch": float(rotator.pitch),
        "yaw": float(rotator.yaw),
        "roll": float(rotator.roll),
    }


def _write_json(absolute_path: str, payload) -> None:
    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    with open(absolute_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _normalize_asset_path(asset_utils_module, asset_path: str) -> str:
    return asset_utils_module.normalize_asset_path(str(asset_path or "").strip()) if str(asset_path or "").strip() else ""


def _select_preview_character_set(asset_utils_module, character_sets):
    if not character_sets:
        raise RuntimeError("[DatasetEngine] No character sets are available for legal selection preview rendering.")

    requested_mesh_path = _normalize_asset_path(asset_utils_module, PREVIEW_CHARACTER_MESH_PATH)
    normalized_sort_seed = str(PREVIEW_CHARACTER_SORT_SEED or "").strip().lower()

    normalized_sets = []
    for character_set in character_sets:
        mesh_path = _normalize_asset_path(asset_utils_module, character_set.skeletal_mesh_path)
        normalized_sets.append((mesh_path, character_set))

    if requested_mesh_path:
        for mesh_path, character_set in normalized_sets:
            if mesh_path == requested_mesh_path:
                return character_set
        raise RuntimeError(
            "[DatasetEngine] Requested PREVIEW_CHARACTER_MESH_PATH was not found in the compatible character pool: "
            f"{requested_mesh_path}"
        )

    def _sort_key(item):
        mesh_path, _character_set = item
        mesh_name = os.path.basename(mesh_path).lower()
        preferred_rank = 0 if normalized_sort_seed and normalized_sort_seed in mesh_name else 1
        return (preferred_rank, mesh_name, mesh_path.lower())

    normalized_sets.sort(key=_sort_key)
    return normalized_sets[0][1]


def _resolve_preview_animation_asset(asset_utils_module, character_set):
    if str(PREVIEW_POSE_MODE or "").strip().lower() == "reference_pose":
        return None

    requested_animation_path = _normalize_asset_path(asset_utils_module, PREVIEW_ANIMATION_PATH)
    if not requested_animation_path:
        return None

    for animation_asset in tuple(getattr(character_set, "animation_assets", ()) or ()):
        try:
            animation_path = _normalize_asset_path(asset_utils_module, animation_asset.get_path_name())
        except Exception:
            animation_path = ""
        if animation_path == requested_animation_path:
            return animation_asset

    raise RuntimeError(
        "[DatasetEngine] Requested PREVIEW_ANIMATION_PATH is not compatible with the selected preview character: "
        f"{requested_animation_path}"
    )


def _dedupe_location_tuples(location_tuples: Sequence[Tuple[float, float, float]], bin_size_cm: float = 50.0):
    deduped_locations = []
    seen_bins = set()
    normalized_bin_size_cm = max(1.0, float(bin_size_cm))
    for location_tuple in location_tuples:
        key = (
            int(round(float(location_tuple[0]) / normalized_bin_size_cm)),
            int(round(float(location_tuple[1]) / normalized_bin_size_cm)),
            int(round(float(location_tuple[2]) / normalized_bin_size_cm)),
        )
        if key in seen_bins:
            continue
        seen_bins.add(key)
        deduped_locations.append(
            (
                float(location_tuple[0]),
                float(location_tuple[1]),
                float(location_tuple[2]),
            )
        )
    return deduped_locations


def _explicit_spawn_locations_cm(config) -> List[Tuple[float, float, float]]:
    explicit_locations = []
    for raw_location in tuple(getattr(config.spawn, "fixed_spawn_locations_cm", ()) or ()):
        if len(raw_location) < 3:
            continue
        explicit_locations.append((float(raw_location[0]), float(raw_location[1]), float(raw_location[2])))
    for raw_location in tuple(getattr(config.spawn, "preferred_spawn_locations_cm", ()) or ()):
        if len(raw_location) < 3:
            continue
        explicit_locations.append((float(raw_location[0]), float(raw_location[1]), float(raw_location[2])))
    return _dedupe_location_tuples(explicit_locations, bin_size_cm=25.0)


def _grid_axis_values(min_value: float, max_value: float, divisions: int) -> List[float]:
    normalized_divisions = max(1, int(divisions))
    if normalized_divisions == 1:
        return [((float(min_value) + float(max_value)) * 0.5)]
    axis_values = []
    for axis_index in range(normalized_divisions):
        alpha = float(axis_index) / float(normalized_divisions - 1)
        axis_values.append(float(min_value) + ((float(max_value) - float(min_value)) * alpha))
    return axis_values


def _collect_probe_locations(scene_builder_module, map_config, grid_divisions_x: int, grid_divisions_y: int):
    explicit_locations = _explicit_spawn_locations_cm(map_config)
    seed_locations = list(scene_builder_module._collect_seed_locations(map_config))
    probe_locations = list(explicit_locations)

    allowed_polygon = tuple(getattr(map_config.spawn, "allowed_xy_polygon_cm", ()) or ())
    base_z_values = [float(location[2]) for location in explicit_locations]
    base_z_values.extend(float(seed_location.z) for seed_location in seed_locations)
    if base_z_values:
        base_z = float(scene_builder_module._quantile(base_z_values, 0.25))
    else:
        base_z = 0.0

    if len(allowed_polygon) >= 3:
        normalized_polygon = scene_builder_module._normalize_xy_polygon_vertices(allowed_polygon)
        min_x = min(point[0] for point in normalized_polygon)
        max_x = max(point[0] for point in normalized_polygon)
        min_y = min(point[1] for point in normalized_polygon)
        max_y = max(point[1] for point in normalized_polygon)
        for grid_x in _grid_axis_values(min_x, max_x, grid_divisions_x):
            for grid_y in _grid_axis_values(min_y, max_y, grid_divisions_y):
                if not scene_builder_module._xy_point_is_inside_polygon(grid_x, grid_y, normalized_polygon):
                    continue
                probe_locations.append((float(grid_x), float(grid_y), float(base_z)))
    else:
        bbox_points = explicit_locations
        if not bbox_points and seed_locations:
            bbox_points = [_vector_to_tuple(seed_location) for seed_location in seed_locations]
        if bbox_points:
            xs = [float(point[0]) for point in bbox_points]
            ys = [float(point[1]) for point in bbox_points]
            min_x = min(xs)
            max_x = max(xs)
            min_y = min(ys)
            max_y = max(ys)
            span_x = max(0.0, max_x - min_x)
            span_y = max(0.0, max_y - min_y)
            padding_x = max(span_x * float(GRID_BBOX_PADDING_RATIO), float(GRID_BBOX_MIN_PADDING_CM))
            padding_y = max(span_y * float(GRID_BBOX_PADDING_RATIO), float(GRID_BBOX_MIN_PADDING_CM))
            min_x -= padding_x
            max_x += padding_x
            min_y -= padding_y
            max_y += padding_y
            for grid_x in _grid_axis_values(min_x, max_x, grid_divisions_x):
                for grid_y in _grid_axis_values(min_y, max_y, grid_divisions_y):
                    probe_locations.append((float(grid_x), float(grid_y), float(base_z)))

    deduped_probe_locations = _dedupe_location_tuples(probe_locations, bin_size_cm=35.0)
    return deduped_probe_locations, explicit_locations, seed_locations


def _resolve_legal_spawn_location(world, probe_location_cm, scene_builder_module, map_config):
    trace_channel = scene_builder_module._visibility_trace_channel()
    ignore_actors = []
    probe_vector = unreal.Vector(
        float(probe_location_cm[0]),
        float(probe_location_cm[1]),
        float(probe_location_cm[2]),
    )
    grounded = scene_builder_module._project_point_to_ground(
        world,
        probe_vector,
        trace_channel,
        ignore_actors,
        map_config,
    )
    if grounded is None:
        return None, "no_ground_projection"

    if not scene_builder_module._point_is_inside_allowed_xy_region(grounded, map_config):
        return None, "outside_allowed_region"

    if not scene_builder_module._point_is_below_spawn_height_limit(grounded, map_config):
        return None, "above_spawn_height_limit"

    if scene_builder_module._point_is_inside_forbidden_xy_region(
        grounded,
        map_config,
        float(getattr(map_config.spawn, "forbidden_spawn_region_margin_cm", 18.0)),
    ):
        return None, "inside_forbidden_region"

    ceiling_hit = unreal.SystemLibrary.line_trace_single(
        world,
        grounded + unreal.Vector(0.0, 0.0, 10.0),
        grounded + unreal.Vector(0.0, 0.0, float(map_config.spawn.ceiling_trace_height_cm)),
        trace_channel,
        True,
        ignore_actors,
        unreal.DrawDebugTrace.NONE,
        True,
    )
    if scene_builder_module._is_blocking_hit(ceiling_hit):
        return None, "ceiling_blocked"

    if not scene_builder_module._has_spawn_edge_clearance(
        world,
        grounded,
        trace_channel,
        ignore_actors,
        map_config,
    ):
        return None, "edge_clearance_failed"

    if not scene_builder_module._has_spawn_support_patch(
        world,
        grounded,
        ignore_actors,
        map_config,
    ):
        return None, "support_patch_failed"

    return grounded, ""


def _build_preview_spawn_config(map_config, spawn_location):
    return replace(
        map_config,
        spawn=replace(
            map_config.spawn,
            fixed_spawn_locations_cm=(
                (
                    float(spawn_location.x),
                    float(spawn_location.y),
                    float(spawn_location.z),
                ),
            ),
            preferred_spawn_locations_cm=(),
            cycle_fixed_spawn_locations_per_scene=False,
            # The preview tool should reuse the validated XY seed, but it should not preserve
            # a synthetic fixed Z. Otherwise the stricter anti-burial guard that we added for
            # production replay batches rejects otherwise legal spawn points on maps like
            # AssetsvilleTown, because every preview point looks like a fixed-Z replay.
            respect_fixed_spawn_location_z=False,
            trust_fixed_spawn_ground_height=False,
            max_spawn_attempts=1,
        ),
        camera_rig=replace(
            map_config.camera_rig,
            camera_count=1,
            enable_spawn_point_trajectory_bank=False,
            render_multiple_trajectories_per_spawn=False,
            trajectory_bank_reuse_limit_per_build=0,
            require_subject_framing_for_keyframe_candidates=True,
            validate_dense_subject_framing=False,
            validate_dense_camera_trajectory=False,
            validate_dense_camera_motion=False,
            hemisphere_max_candidates_per_keyframe=min(
                max(24, int(getattr(map_config.camera_rig, "hemisphere_max_candidates_per_keyframe", 48) or 48)),
                48,
            ),
            preserve_all_legal_camera_candidates=False,
        ),
    )


def _spawn_preview_reference_character(
    world,
    character_set,
    scene_label: str,
    preview_config,
    scene_builder_module,
    models_module,
    preview_animation_asset=None,
):
    actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
        unreal.SkeletalMeshActor.static_class(),
        unreal.Vector(
            float(preview_config.spawn.fixed_spawn_locations_cm[0][0]),
            float(preview_config.spawn.fixed_spawn_locations_cm[0][1]),
            float(preview_config.spawn.fixed_spawn_locations_cm[0][2]),
        ),
        unreal.Rotator(0.0, 0.0, 0.0),
    )
    actor.set_actor_label(f"{scene_label}_PreviewCharacter")

    try:
        mesh_component = actor.skeletal_mesh_component
        scene_builder_module._configure_spawned_mesh_component(mesh_component, character_set.skeletal_mesh)
        if preview_animation_asset is not None:
            scene_builder_module._apply_preview_animation_pose(mesh_component, preview_animation_asset, 0.0)

        normalization_result = scene_builder_module.normalize_spawned_humanoid_actor(
            world=world,
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=preview_animation_asset,
            config=preview_config,
            trusted_ground_height_z=None,
            debug_label=f"{scene_label}_preview_pose",
        )
        alignment_error = scene_builder_module._ground_alignment_compensation_failure(
            normalization_result,
            preview_config,
        )
        if alignment_error is not None:
            raise RuntimeError(f"[DatasetEngine] preview_pose: {alignment_error}")

        if preview_animation_asset is not None:
            scene_builder_module._apply_preview_animation_pose(mesh_component, preview_animation_asset, 0.0)

        focus_point = scene_builder_module._compute_focus_point(actor)
        animation_play_length_seconds = 0.0
        if preview_animation_asset is not None:
            try:
                animation_play_length_seconds = float(preview_animation_asset.get_play_length())
            except Exception:
                animation_play_length_seconds = 0.0

        return models_module.SpawnedCharacter(
            actor=actor,
            skeletal_mesh_component=mesh_component,
            mesh_asset=character_set.skeletal_mesh,
            animation_asset=preview_animation_asset,
            animation_play_length_seconds=animation_play_length_seconds,
            animation_section_end_frame_exclusive=preview_config.sequence.section_end_frame_exclusive,
            animation_playback_mode="reference_pose" if preview_animation_asset is None else "fixed_preview_pose",
            focus_point=focus_point,
            trusted_ground_height_z=None,
        )
    except Exception:
        _destroy_actor(actor)
        raise


def _candidate_unreal_screenshot_dirs() -> List[str]:
    candidate_dirs = []

    project_saved_dir = ""
    try:
        project_saved_dir = str(unreal.Paths.project_saved_dir() or "")
    except Exception:
        project_saved_dir = ""
    project_saved_dir = project_saved_dir.replace("\\", "/").rstrip("/")
    if not project_saved_dir:
        project_saved_dir = "./_workspace/StereoDataset/Saved"

    for relative_dir in (
        "",
        "Screenshots",
        "Screenshots/Windows",
        "Screenshots/WindowsEditor",
        "Automation",
    ):
        absolute_dir = project_saved_dir if not relative_dir else f"{project_saved_dir}/{relative_dir}"
        absolute_dir = absolute_dir.replace("\\", "/")
        if absolute_dir not in candidate_dirs:
            candidate_dirs.append(absolute_dir)
    return candidate_dirs


def _collect_existing_screenshot_files(candidate_dirs: Sequence[str]) -> Dict[str, float]:
    discovered_files: Dict[str, float] = {}
    for candidate_dir in candidate_dirs:
        if not os.path.isdir(candidate_dir):
            continue

        if candidate_dir.replace("\\", "/").rstrip("/").endswith("/Screenshots") or candidate_dir.replace("\\", "/").rstrip("/").endswith("/Automation"):
            walker = os.walk(candidate_dir)
        else:
            walker = [(candidate_dir, [], os.listdir(candidate_dir))]

        for root_dir, _subdirs, file_names in walker:
            for file_name in file_names:
                if not str(file_name).lower().endswith(".png"):
                    continue
                absolute_path = os.path.join(root_dir, file_name).replace("\\", "/")
                try:
                    discovered_files[absolute_path] = float(os.path.getmtime(absolute_path))
                except Exception:
                    continue
    return discovered_files


def _find_new_unreal_screenshot_file(
    candidate_dirs: Sequence[str],
    existing_files: Dict[str, float],
    requested_filename: str,
    screenshot_start_time: float,
) -> Optional[str]:
    requested_filename_lower = str(requested_filename).lower()
    current_files = _collect_existing_screenshot_files(candidate_dirs)

    exact_matches = []
    newly_created_files = []
    for absolute_path, modified_time in current_files.items():
        basename_lower = os.path.basename(absolute_path).lower()
        if basename_lower == requested_filename_lower:
            exact_matches.append((modified_time, absolute_path))
            continue
        if absolute_path in existing_files:
            continue
        if modified_time + 1.0 < float(screenshot_start_time):
            continue
        newly_created_files.append((modified_time, absolute_path))

    if exact_matches:
        exact_matches.sort(key=lambda item: item[0], reverse=True)
        return exact_matches[0][1]

    if newly_created_files:
        newly_created_files.sort(key=lambda item: item[0], reverse=True)
        return newly_created_files[0][1]

    return None


def _resolve_enum_value(enum_type, candidate_names: Sequence[str]):
    for candidate_name in candidate_names:
        try:
            return getattr(enum_type, candidate_name)
        except Exception:
            continue
    return None


def _resolve_callable_attribute(obj, candidate_names: Sequence[str]):
    for candidate_name in candidate_names:
        try:
            candidate = getattr(obj, candidate_name)
        except Exception:
            candidate = None
        if callable(candidate):
            return candidate
    return None


def _resolve_camera_horizontal_fov_deg(camera_actor) -> float:
    default_fov_deg = 60.0
    if camera_actor is None:
        return default_fov_deg

    try:
        camera_component = camera_actor.get_cine_camera_component()
    except Exception:
        camera_component = None
    if camera_component is None:
        return default_fov_deg

    try:
        fov_deg = float(camera_component.get_editor_property("field_of_view"))
        if math.isfinite(fov_deg) and fov_deg > 1.0:
            return fov_deg
    except Exception:
        pass

    try:
        focal_length_mm = float(camera_component.get_editor_property("current_focal_length"))
        filmback = camera_component.get_editor_property("filmback")
        sensor_width_mm = float(getattr(filmback, "sensor_width", 0.0))
        if focal_length_mm > 0.0 and sensor_width_mm > 0.0:
            return math.degrees(2.0 * math.atan(sensor_width_mm / (2.0 * focal_length_mm)))
    except Exception:
        pass

    return default_fov_deg


def _capture_camera_screenshot_via_render_target(world, camera_actor, absolute_path: str) -> bool:
    if world is None or camera_actor is None:
        return False

    capture_actor = None
    render_target = None
    try:
        os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
        if os.path.exists(absolute_path):
            os.remove(absolute_path)

        render_target_format = _resolve_enum_value(
            unreal.TextureRenderTargetFormat,
            ("RTF_RGBA8_SRGB", "RTF_RGBA8", "RGBA8_SRGB", "RGBA8"),
        )
        if render_target_format is None:
            render_target_format = _resolve_enum_value(
                unreal.TextureRenderTargetFormat,
                ("RTF_RGBA16F", "RTF_RGBA16f", "RGBA16F", "RGBA16f"),
            )
        if render_target_format is None:
            raise RuntimeError("no compatible TextureRenderTargetFormat enum value was found")

        create_render_target = _resolve_callable_attribute(
            unreal.RenderingLibrary,
            ("create_render_target_2d", "create_render_target2d"),
        )
        if create_render_target is None:
            raise RuntimeError("RenderingLibrary.create_render_target_2d/create_render_target2d was unavailable")

        render_target = create_render_target(
            world,
            int(SCREENSHOT_RESOLUTION_X),
            int(SCREENSHOT_RESOLUTION_Y),
            render_target_format,
            unreal.LinearColor(0.0, 0.0, 0.0, 1.0),
            False,
            False,
        )
        if render_target is None:
            raise RuntimeError("create_render_target_2d returned None")

        capture_actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
            unreal.SceneCapture2D.static_class(),
            camera_actor.get_actor_location(),
            camera_actor.get_actor_rotation(),
        )
        if capture_actor is None:
            raise RuntimeError("spawn_actor_from_class(SceneCapture2D) returned None")

        capture_component = None
        try:
            capture_component = capture_actor.get_editor_property("capture_component2d")
        except Exception:
            capture_component = None
        if capture_component is None:
            try:
                capture_component = capture_actor.get_component_by_class(unreal.SceneCaptureComponent2D)
            except Exception:
                capture_component = None
        if capture_component is None:
            raise RuntimeError("SceneCapture2D capture component was unavailable")

        capture_source = _resolve_enum_value(
            unreal.SceneCaptureSource,
            ("SCS_FINAL_COLOR_LDR", "SCS_FinalColorLDR", "FINAL_COLOR_LDR"),
        )
        if capture_source is not None:
            try:
                capture_component.set_editor_property("capture_source", capture_source)
            except Exception:
                pass

        try:
            capture_component.set_editor_property("capture_every_frame", False)
            capture_component.set_editor_property("capture_on_movement", False)
        except Exception:
            pass

        try:
            capture_component.set_editor_property("texture_target", render_target)
            capture_component.set_editor_property("fov_angle", _resolve_camera_horizontal_fov_deg(camera_actor))
            capture_component.set_editor_property("post_process_blend_weight", 0.0)
        except Exception as exc:
            raise RuntimeError(f"failed to configure SceneCaptureComponent2D: {exc}") from exc

        try:
            render_target.update_resource_immediate(True)
        except Exception:
            pass

        try:
            capture_component.capture_scene()
        except Exception as exc:
            raise RuntimeError(f"capture_scene failed: {exc}") from exc

        try:
            render_target.update_resource_immediate(True)
        except Exception:
            pass

        export_dir = os.path.dirname(absolute_path).replace("\\", "/")
        export_filename = os.path.basename(absolute_path)
        export_render_target = _resolve_callable_attribute(
            unreal.RenderingLibrary,
            ("export_render_target",),
        )
        if export_render_target is None:
            raise RuntimeError("RenderingLibrary.export_render_target was unavailable")
        export_render_target(world, render_target, export_dir, export_filename)

        deadline = time.time() + min(float(SCREENSHOT_TIMEOUT_SECONDS), 8.0)
        while time.time() < deadline:
            if os.path.exists(absolute_path):
                return True
            try:
                unreal.EditorLevelLibrary.editor_invalidate_viewports()
            except Exception:
                pass
            time.sleep(0.05)
        return os.path.exists(absolute_path)
    except Exception as exc:
        unreal.log_warning(
            "[DatasetEngine] Render-target screenshot path failed; falling back to viewport capture | "
            f"target={absolute_path} | error={exc}"
        )
        return False
    finally:
        _destroy_actor(capture_actor)


def _capture_camera_screenshot_via_viewport(camera_actor, absolute_path: str) -> bool:
    if camera_actor is None:
        return False

    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    if os.path.exists(absolute_path):
        os.remove(absolute_path)

    candidate_dirs = _candidate_unreal_screenshot_dirs()
    existing_files = _collect_existing_screenshot_files(candidate_dirs)
    screenshot_start_time = time.time()
    requested_filename = f"legal_selection_capture_{int(screenshot_start_time * 1000.0)}.png"

    editor_subsystem = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    editor_subsystem.set_level_viewport_camera_info(
        camera_actor.get_actor_location(),
        camera_actor.get_actor_rotation(),
    )
    try:
        unreal.AutomationLibrary.finish_loading_before_screenshot()
    except Exception:
        pass

    task = unreal.AutomationLibrary.take_high_res_screenshot(
        int(SCREENSHOT_RESOLUTION_X),
        int(SCREENSHOT_RESOLUTION_Y),
        requested_filename,
        camera_actor,
    )

    deadline = time.time() + float(SCREENSHOT_TIMEOUT_SECONDS)
    while time.time() < deadline:
        if os.path.exists(absolute_path):
            return True

        discovered_screenshot = _find_new_unreal_screenshot_file(
            candidate_dirs,
            existing_files,
            requested_filename,
            screenshot_start_time,
        )
        if discovered_screenshot and os.path.isfile(discovered_screenshot):
            try:
                shutil.move(discovered_screenshot, absolute_path)
                return os.path.exists(absolute_path)
            except Exception:
                pass

        if task is not None:
            try:
                if task.is_task_done() and os.path.exists(absolute_path):
                    return True
            except Exception:
                pass
        try:
            unreal.EditorLevelLibrary.editor_invalidate_viewports()
        except Exception:
            pass
        time.sleep(0.05)

    unreal.log_warning(
        "[DatasetEngine] Screenshot capture timed out before a PNG could be relocated | "
        f"requested={requested_filename} | target={absolute_path} | search_dirs={candidate_dirs}"
    )
    return os.path.exists(absolute_path)


def _capture_camera_screenshot(world, camera_actor, absolute_path: str) -> bool:
    if _capture_camera_screenshot_via_render_target(world, camera_actor, absolute_path):
        return True
    return _capture_camera_screenshot_via_viewport(camera_actor, absolute_path)


def _build_preview_camera(
    world,
    character,
    scene_label: str,
    rng,
    preview_config,
    scene_builder_module,
    models_module,
):
    rig_cfg = preview_config.camera_rig
    if character.animation_asset is not None:
        scene_builder_module._apply_preview_animation_pose(
            character.skeletal_mesh_component,
            character.animation_asset,
            0.0,
        )
    focus_point = scene_builder_module._compute_focus_point(character.actor)
    sampling_center = scene_builder_module._compute_camera_sampling_center(character.actor, rig_cfg)
    subject_points, core_subject_points = scene_builder_module._collect_subject_projection_point_sets(
        character.actor,
        character.skeletal_mesh_component,
        rig_cfg,
    )
    intrinsics_candidates = scene_builder_module._iter_camera_intrinsics_candidates(rng, rig_cfg)

    for focal_length_mm, aperture_fstop, max_aperture_fstop in intrinsics_candidates:
        frame_candidates = scene_builder_module._sample_hemisphere_camera_candidates_for_frame(
            world,
            character,
            scene_label,
            0,
            sampling_center,
            focus_point,
            subject_points,
            core_subject_points,
            rng,
            rig_cfg,
            float(focal_length_mm),
            source_frame=0,
        )
        if not frame_candidates:
            continue

        selected_candidate = frame_candidates[0]
        camera_actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
            unreal.CineCameraActor.static_class(),
            selected_candidate.location,
            selected_candidate.rotation,
        )
        camera_actor.set_actor_label(f"{scene_label}_Cam_00")
        scene_builder_module._configure_cine_camera(
            camera_actor,
            rig_cfg,
            float(focal_length_mm),
            float(aperture_fstop),
        )

        preview_pose = models_module.CameraRigPose(
            frame=0,
            location=selected_candidate.location,
            rotation=selected_candidate.rotation,
            focus_point=focus_point,
        )
        preview_rig = models_module.SpawnedCameraRig(
            cameras=[camera_actor],
            camera_names=[camera_actor.get_actor_label()],
            adjacent_baselines_cm=[],
            cumulative_offsets_cm=[0.0],
            focal_length_mm=float(focal_length_mm),
            aperture_fstop=float(aperture_fstop),
            max_aperture_fstop=float(max_aperture_fstop),
            sensor_width_mm=float(rig_cfg.sensor_width_mm),
            sensor_height_mm=float(rig_cfg.sensor_height_mm),
            base_poses=[preview_pose],
            poses_by_camera={camera_actor.get_actor_label(): [preview_pose]},
            spawn_key="legal_selection",
            trajectory_key="preview",
            trajectory_source="legal_selection_preview",
        )
        scene_builder_module.orient_character_toward_initial_camera(
            character=character,
            camera_rig=preview_rig,
            config=preview_config,
        )
        refreshed_focus_point = scene_builder_module._compute_focus_point(character.actor)
        refreshed_rotation = unreal.MathLibrary.find_look_at_rotation(
            selected_candidate.location,
            refreshed_focus_point,
        )
        camera_actor.set_actor_location(selected_candidate.location, False, False)
        camera_actor.set_actor_rotation(refreshed_rotation, False)

        return {
            "camera_actor": camera_actor,
            "camera_pose": models_module.CameraRigPose(
                frame=0,
                location=selected_candidate.location,
                rotation=refreshed_rotation,
                focus_point=refreshed_focus_point,
            ),
            "focal_length_mm": float(focal_length_mm),
            "aperture_fstop": float(aperture_fstop),
            "max_aperture_fstop": float(max_aperture_fstop),
            "frontal_alignment": float(selected_candidate.frontal_alignment),
            "eye_level_score": float(selected_candidate.eye_level_score),
            "azimuth_deg": float(selected_candidate.azimuth_deg),
            "elevation_deg": float(selected_candidate.elevation_deg),
            "distance_cm": float(selected_candidate.distance_cm),
        }

    raise RuntimeError("No legal preview camera candidate was found for the validated spawn.")


def _manifest_paths_for_map(output_root: str, map_name: str):
    map_output_dir = os.path.join(output_root, map_name).replace("\\", "/")
    manifest_path = os.path.join(map_output_dir, "legal_selection_manifest.json").replace("\\", "/")
    approved_manifest_path = os.path.join(map_output_dir, "approved_spawn_points.json").replace("\\", "/")
    return map_output_dir, manifest_path, approved_manifest_path


def _update_global_index(output_root: str, map_name: str, map_path: str, manifest_path: str, approved_manifest_path: str):
    index_path = os.path.join(output_root, "legal_selection_index.json").replace("\\", "/")
    if os.path.isfile(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            payload = {}
    else:
        payload = {}

    maps = payload.get("maps", {})
    if not isinstance(maps, dict):
        maps = {}
    maps[map_name] = {
        "map_name": map_name,
        "map_path": map_path,
        "manifest_path": manifest_path,
        "approved_manifest_path": approved_manifest_path,
        "updated_at_utc": _timestamp_utc(),
    }
    payload["maps"] = maps
    payload["updated_at_utc"] = _timestamp_utc()
    _write_json(index_path, payload)


def build_legal_selection(
    target_map_path: Optional[str] = None,
    output_root: Optional[str] = None,
    grid_divisions_x: Optional[int] = None,
    grid_divisions_y: Optional[int] = None,
    max_rendered_selections: Optional[int] = None,
):
    _reload_dataset_engine_modules()
    asset_utils_module = importlib.import_module("ue_dataset_engine.asset_utils")
    config_module = importlib.import_module("ue_dataset_engine.config")
    scene_builder_module = importlib.import_module("ue_dataset_engine.scene_builder")
    models_module = importlib.import_module("ue_dataset_engine.models")

    map_path = asset_utils_module.normalize_asset_path(target_map_path or _resolve_target_map_path(asset_utils_module))
    map_name = asset_utils_module.resolved_map_name(map_path)
    normalized_output_root = str(output_root or OUTPUT_ROOT).replace("\\", "/")
    normalized_grid_divisions_x = max(1, int(grid_divisions_x or GRID_DIVISIONS_X))
    normalized_grid_divisions_y = max(1, int(grid_divisions_y or GRID_DIVISIONS_Y))
    normalized_max_rendered = max(0, int(MAX_RENDERED_SELECTIONS if max_rendered_selections is None else max_rendered_selections))

    base_config = _build_base_config(config_module, map_path)
    map_config = scene_builder_module.build_spawn_config_for_map(
        base_config,
        map_path=map_path,
        map_name=map_name,
        scene_index=1,
    )

    map_output_dir, manifest_path, approved_manifest_path = _manifest_paths_for_map(normalized_output_root, map_name)
    if bool(CLEAR_EXISTING_MAP_OUTPUT) and os.path.isdir(map_output_dir):
        shutil.rmtree(map_output_dir, ignore_errors=True)
    os.makedirs(map_output_dir, exist_ok=True)

    unreal.EditorLoadingAndSavingUtils.load_map(map_path)
    world = scene_builder_module.get_editor_world()

    character_sets = asset_utils_module.build_character_animation_sets(map_config)
    character_set = _select_preview_character_set(asset_utils_module, character_sets)
    preview_animation_asset = _resolve_preview_animation_asset(asset_utils_module, character_set)
    preview_pose_mode = "reference_pose" if preview_animation_asset is None else "fixed_animation_pose"
    try:
        preview_character_mesh_path = asset_utils_module.normalize_asset_path(character_set.skeletal_mesh.get_path_name())
    except Exception:
        preview_character_mesh_path = asset_utils_module.normalize_asset_path(character_set.skeletal_mesh_path)
    preview_animation_path = ""
    preview_animation_name = ""
    if preview_animation_asset is not None:
        try:
            preview_animation_path = asset_utils_module.normalize_asset_path(preview_animation_asset.get_path_name())
        except Exception:
            preview_animation_path = ""
        try:
            preview_animation_name = str(preview_animation_asset.get_name())
        except Exception:
            preview_animation_name = ""
    unreal.log(
        "[DatasetEngine] Legal selection preview character prepared | "
        f"map={map_name} | mesh={preview_character_mesh_path} | pose_mode={preview_pose_mode}"
        + (f" | animation={preview_animation_path}" if preview_animation_path else "")
    )

    probe_locations_cm, explicit_locations_cm, seed_locations = _collect_probe_locations(
        scene_builder_module,
        map_config,
        normalized_grid_divisions_x,
        normalized_grid_divisions_y,
    )

    rejection_counts: Dict[str, int] = {}
    legal_spawn_locations = []
    seen_legal_bins = set()
    for probe_location_cm in probe_locations_cm:
        legal_location, rejection_reason = _resolve_legal_spawn_location(
            world,
            probe_location_cm,
            scene_builder_module,
            map_config,
        )
        if legal_location is None:
            rejection_counts[rejection_reason] = rejection_counts.get(rejection_reason, 0) + 1
            continue

        location_key = (
            int(round(float(legal_location.x) / 35.0)),
            int(round(float(legal_location.y) / 35.0)),
            int(round(float(legal_location.z) / 20.0)),
        )
        if location_key in seen_legal_bins:
            rejection_counts["deduped_legal_spawn"] = rejection_counts.get("deduped_legal_spawn", 0) + 1
            continue
        seen_legal_bins.add(location_key)
        legal_spawn_locations.append(
            {
                "probe_location_cm": probe_location_cm,
                "resolved_spawn_location": legal_location,
            }
        )

    rendered_entries = []
    skipped_preview_entries = []
    for legal_index, legal_spawn_record in enumerate(legal_spawn_locations, start=1):
        if normalized_max_rendered > 0 and len(rendered_entries) >= normalized_max_rendered:
            break

        scene_label = f"{map_name}_LegalSelection_{legal_index:04d}"
        spawn_location = legal_spawn_record["resolved_spawn_location"]
        preview_config = _build_preview_spawn_config(map_config, spawn_location)
        local_rng = random.Random(int(RANDOM_SEED) + legal_index)
        character = None
        camera_actor = None

        try:
            character = _spawn_preview_reference_character(
                world=world,
                character_set=character_set,
                scene_label=scene_label,
                preview_config=preview_config,
                scene_builder_module=scene_builder_module,
                models_module=models_module,
                preview_animation_asset=preview_animation_asset,
            )
            preview_camera = _build_preview_camera(
                world=world,
                character=character,
                scene_label=scene_label,
                rng=local_rng,
                preview_config=preview_config,
                scene_builder_module=scene_builder_module,
                models_module=models_module,
            )
            camera_actor = preview_camera["camera_actor"]
            image_name = f"spawn_{len(rendered_entries) + 1:04d}.png"
            image_path = os.path.join(map_output_dir, image_name).replace("\\", "/")
            screenshot_ok = _capture_camera_screenshot(world, camera_actor, image_path)
            if not screenshot_ok:
                raise RuntimeError(f"Screenshot capture did not complete: {image_path}")

            rendered_entries.append(
                {
                    "selection_id": os.path.splitext(image_name)[0],
                    "image_name": image_name,
                    "image_path": image_path,
                    "map_name": map_name,
                    "map_path": map_path,
                    "probe_location_cm": {
                        "x": float(legal_spawn_record["probe_location_cm"][0]),
                        "y": float(legal_spawn_record["probe_location_cm"][1]),
                        "z": float(legal_spawn_record["probe_location_cm"][2]),
                    },
                    "resolved_spawn_location_cm": _vector_to_dict(spawn_location),
                    "character_mesh_path": preview_character_mesh_path,
                    "preview_pose_mode": preview_pose_mode,
                    "animation_path": preview_animation_path,
                    "animation_name": preview_animation_name,
                    "camera_location_cm": _vector_to_dict(preview_camera["camera_pose"].location),
                    "camera_rotation_deg": _rotator_to_dict(preview_camera["camera_pose"].rotation),
                    "camera_focus_point_cm": _vector_to_dict(preview_camera["camera_pose"].focus_point),
                    "focal_length_mm": float(preview_camera["focal_length_mm"]),
                    "aperture_fstop": float(preview_camera["aperture_fstop"]),
                    "max_aperture_fstop": float(preview_camera["max_aperture_fstop"]),
                    "camera_candidate": {
                        "azimuth_deg": float(preview_camera["azimuth_deg"]),
                        "elevation_deg": float(preview_camera["elevation_deg"]),
                        "distance_cm": float(preview_camera["distance_cm"]),
                        "frontal_alignment": float(preview_camera["frontal_alignment"]),
                        "eye_level_score": float(preview_camera["eye_level_score"]),
                    },
                    "image_exists": True,
                }
            )
        except Exception as exc:
            skipped_preview_entries.append(
                {
                    "selection_id": f"skipped_{legal_index:04d}",
                    "map_name": map_name,
                    "map_path": map_path,
                    "probe_location_cm": {
                        "x": float(legal_spawn_record["probe_location_cm"][0]),
                        "y": float(legal_spawn_record["probe_location_cm"][1]),
                        "z": float(legal_spawn_record["probe_location_cm"][2]),
                    },
                    "resolved_spawn_location_cm": _vector_to_dict(spawn_location),
                    "failure_reason": str(exc),
                }
            )
        finally:
            _destroy_actor(camera_actor)
            if character is not None:
                _destroy_actor(character.actor)

    manifest_payload = {
        "map_name": map_name,
        "map_path": map_path,
        "output_root": normalized_output_root,
        "map_output_dir": map_output_dir,
        "manifest_path": manifest_path,
        "approved_manifest_path": approved_manifest_path,
        "generated_at_utc": _timestamp_utc(),
        "random_seed": int(RANDOM_SEED),
        "preview_pose_mode": preview_pose_mode,
        "preview_character_mesh_path": preview_character_mesh_path,
        "preview_animation_path": preview_animation_path,
        "grid_divisions": {
            "x": int(normalized_grid_divisions_x),
            "y": int(normalized_grid_divisions_y),
        },
        "explicit_spawn_count": len(explicit_locations_cm),
        "seed_location_count": len(seed_locations),
        "candidate_probe_count": len(probe_locations_cm),
        "legal_spawn_count": len(legal_spawn_locations),
        "rendered_selection_count": len(rendered_entries),
        "skipped_preview_count": len(skipped_preview_entries),
        "rejection_counts": rejection_counts,
        "entries": rendered_entries,
        "skipped_preview_entries": skipped_preview_entries,
        "approved_spawn_locations_cm": [
            [
                float(entry["resolved_spawn_location_cm"]["x"]),
                float(entry["resolved_spawn_location_cm"]["y"]),
                float(entry["resolved_spawn_location_cm"]["z"]),
            ]
            for entry in rendered_entries
        ],
    }
    _write_json(manifest_path, manifest_payload)

    approved_payload = finalize_legal_selection(
        target_map_path=map_path,
        output_root=normalized_output_root,
        update_global_index=False,
    )
    _update_global_index(
        normalized_output_root,
        map_name,
        map_path,
        manifest_path,
        approved_manifest_path,
    )

    unreal.log(
        "[DatasetEngine] Legal selection build completed | "
        f"map={map_name} | candidate_probes={len(probe_locations_cm)} | "
        f"legal_spawns={len(legal_spawn_locations)} | rendered={len(rendered_entries)} | "
        f"skipped_preview={len(skipped_preview_entries)} | output={map_output_dir}"
    )
    return {
        "manifest": manifest_payload,
        "approved": approved_payload,
    }


def finalize_legal_selection(
    target_map_path: Optional[str] = None,
    output_root: Optional[str] = None,
    update_global_index: bool = True,
):
    _reload_dataset_engine_modules()
    asset_utils_module = importlib.import_module("ue_dataset_engine.asset_utils")

    map_path = asset_utils_module.normalize_asset_path(target_map_path or _resolve_target_map_path(asset_utils_module))
    map_name = asset_utils_module.resolved_map_name(map_path)
    normalized_output_root = str(output_root or OUTPUT_ROOT).replace("\\", "/")
    map_output_dir, manifest_path, approved_manifest_path = _manifest_paths_for_map(normalized_output_root, map_name)

    if not os.path.isfile(manifest_path):
        raise RuntimeError(f"[DatasetEngine] Legal selection manifest does not exist: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest_payload = json.load(handle)

    existing_removed_entries = list(manifest_payload.get("removed_entries", []) or [])
    removed_entries_by_id = {
        str(entry.get("selection_id", "")): entry
        for entry in existing_removed_entries
        if str(entry.get("selection_id", "")).strip()
    }
    approved_entries = []
    newly_removed_entries = []
    for entry in list(manifest_payload.get("entries", []) or []):
        image_path = str(entry.get("image_path", "")).replace("\\", "/")
        image_exists = bool(image_path and os.path.isfile(image_path))
        entry["image_exists"] = image_exists
        if image_exists:
            approved_entries.append(entry)
        else:
            newly_removed_entries.append(entry)

    for entry in newly_removed_entries:
        selection_id = str(entry.get("selection_id", "")).strip()
        if selection_id:
            removed_entries_by_id[selection_id] = entry

    removed_entries = list(removed_entries_by_id.values())

    approved_payload = {
        "map_name": map_name,
        "map_path": map_path,
        "map_output_dir": map_output_dir,
        "manifest_path": manifest_path,
        "approved_manifest_path": approved_manifest_path,
        "finalized_at_utc": _timestamp_utc(),
        "approved_selection_count": len(approved_entries),
        "removed_selection_count": len(removed_entries),
        "approved_spawn_locations_cm": [
            [
                float(entry["resolved_spawn_location_cm"]["x"]),
                float(entry["resolved_spawn_location_cm"]["y"]),
                float(entry["resolved_spawn_location_cm"]["z"]),
            ]
            for entry in approved_entries
        ],
        "approved_entries": approved_entries,
        "removed_entries": removed_entries,
    }
    _write_json(approved_manifest_path, approved_payload)

    manifest_payload["entries"] = approved_entries
    manifest_payload["removed_entries"] = removed_entries
    manifest_payload["approved_spawn_locations_cm"] = list(approved_payload["approved_spawn_locations_cm"])
    manifest_payload["approved_selection_count"] = len(approved_entries)
    manifest_payload["removed_selection_count"] = len(removed_entries)
    manifest_payload["finalized_at_utc"] = approved_payload["finalized_at_utc"]
    _write_json(manifest_path, manifest_payload)

    if update_global_index:
        _update_global_index(
            normalized_output_root,
            map_name,
            map_path,
            manifest_path,
            approved_manifest_path,
        )

    unreal.log(
        "[DatasetEngine] Legal selection finalized | "
        f"map={map_name} | approved={len(approved_entries)} | removed={len(removed_entries)} | "
        f"approved_manifest={approved_manifest_path}"
    )
    return approved_payload


def run_build_legal_selection():
    return build_legal_selection()


def run_finalize_legal_selection():
    return finalize_legal_selection()


if __name__ == "__main__":
    try:
        run_build_legal_selection()
    except Exception:
        unreal.log_error(traceback.format_exc())
        raise
