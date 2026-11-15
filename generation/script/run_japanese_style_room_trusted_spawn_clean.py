import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR_BASE = "./_workspace/OutputProduction_v4_japanese_style_room_trusted_spawn_clean"
DEFAULT_SCENES_PER_SPAWN_POINT = 15
DEFAULT_BASELINE_MODE = "gaussian"
DEFAULT_MAP_PATH = "/Game/JapaneseStyleRoom/Levels/Map_Day"
JAPANESE_STYLE_ROOM_SPAWN_LOCATIONS_CM = (
    (-165.697964, 37.075493, 0.000004),
    (-151.272219, -167.898931, 0.000002),
    (34.996625, -251.495674, -0.000006),
    (-155.751375, -659.978683, -23.4618),
    (-1392.840722, -2046.2155, -27.999995),
)


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return int(default)
    try:
        return int(str(raw_value).strip())
    except Exception:
        return int(default)


def _env_str(name: str, default: str) -> str:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return str(default)
    return str(raw_value).strip() or str(default)


def _default_output_dir_for_mode(baseline_mode: str) -> str:
    normalized_mode = str(baseline_mode or DEFAULT_BASELINE_MODE).strip().lower()
    if normalized_mode == "pairwise_uniform":
        suffix = "pairwise_uniform"
    elif normalized_mode == "uniform":
        suffix = "uniform"
    else:
        suffix = "gaussian"
    return f"{DEFAULT_OUTPUT_DIR_BASE}_{suffix}"


def _configure_environment(
    *,
    map_path: str,
    baseline_mode: str,
    output_dir: str,
    target_scene_count: int,
) -> None:
    os.environ["STEREO_USE_DISCOVERED_MAPS"] = "0"
    os.environ["STEREO_MAP_PATHS"] = map_path
    os.environ["STEREO_EXCLUDED_MAP_PATHS"] = ","
    os.environ["STEREO_EXCLUDED_MAP_PATH_PREFIXES"] = ","
    os.environ["STEREO_PREFERRED_FIRST_MAP"] = map_path

    os.environ["STEREO_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_MAP_GROUP_SCENE_QUOTA"] = str(int(target_scene_count))
    os.environ["STEREO_TOTAL_SCENE_LIMIT"] = str(int(target_scene_count))
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = baseline_mode
    os.environ["STEREO_RESUME_FROM_EXISTING_OUTPUT"] = "1"

    os.environ["STEREO_APPLY_SHADOW_STABILITY_CVARS"] = "1"
    os.environ["STEREO_DISABLE_DEPTH_OF_FIELD"] = "1"
    os.environ["STEREO_RENDER_ENGINE_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_RENDER_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_RENDER_USE_CAMERA_CUT_FOR_WARM_UP"] = "0"
    os.environ["STEREO_RENDER_RGB_DISABLE_MULTISAMPLE_EFFECTS"] = "1"
    os.environ["STEREO_RENDER_OVERRIDE_ANTI_ALIASING"] = "1"
    os.environ["STEREO_RENDER_ANTI_ALIASING_METHOD"] = "fxaa"
    os.environ["STEREO_RENDER_TEMPORAL_SAMPLE_COUNT"] = "1"
    os.environ["STEREO_RENDER_SPATIAL_SAMPLE_COUNT"] = "1"
    os.environ["STEREO_RENDER_APPLY_CLEAN_SNAPSHOT_CVARS"] = "1"

    os.environ["STEREO_USE_CANONICAL_FOOT_CONTACT_BOTTOM"] = "1"
    os.environ["STEREO_SKIP_MESH_BOUNDS_GROUND_ALIGNMENT_WITH_FOOT_CONTACTS"] = "1"
    os.environ["STEREO_REJECT_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT"] = "0"
    os.environ["STEREO_FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG"] = "0"
    os.environ["STEREO_CHARACTER_CAMERA_FACING_YAW_OFFSET_DEG"] = "0"
    os.environ["STEREO_ALIGN_CHARACTER_YAW_TO_INITIAL_CAMERA_FORWARD_AFTER_RIG"] = "1"
    os.environ["STEREO_CHARACTER_CAMERA_FORWARD_RELATIVE_YAW_OFFSET_DEG"] = "-90"
    os.environ["STEREO_FIXED_CHARACTER_YAW_OFFSET_AFTER_RIG_DEG"] = "-90"
    os.environ["STEREO_MAX_RENDER_RETRIES_PER_SCENE"] = "3"

    if baseline_mode == "pairwise_uniform":
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_CM", "10")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_CM", "200")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_BIN_SIZE_CM", "10")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM", "10")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM", "200")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_CANDIDATE_COUNT", "96")
        os.environ["STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH"] = _env_str(
            "STEREO_JAPANESE_STYLE_ROOM_TRUSTED_HISTOGRAM_PATH",
            os.path.join(
                output_dir,
                "_pairwise_uniform_baseline_histogram.json",
            ).replace("\\", "/"),
        )


def _apply_overrides(
    config,
    *,
    map_path: str,
    baseline_mode: str,
    scenes_per_spawn_point: int,
) -> object:
    target_scene_count = len(JAPANESE_STYLE_ROOM_SPAWN_LOCATIONS_CM) * int(scenes_per_spawn_point)

    config.map_candidates = [map_path]
    config.map_scene_quotas = [int(target_scene_count)]
    config.total_scene_limit = int(target_scene_count)
    config.scenes_per_map = int(target_scene_count)
    config.round_robin_maps = False
    config.preferred_first_map = map_path
    config.preferred_map_order = [map_path]

    config.camera_rig.baseline_distribution_mode = str(baseline_mode or "gaussian")
    config.camera_rig.enable_persistent_trajectory_key_registry = True
    config.camera_rig.persistent_trajectory_key_registry_scan_existing_outputs = True
    config.camera_rig.allow_live_camera_trajectory_generation = True
    config.camera_rig.render_multiple_trajectories_per_spawn = True
    config.camera_rig.max_consecutive_trajectory_renders_per_spawn = max(
        int(getattr(config.camera_rig, "max_consecutive_trajectory_renders_per_spawn", 10)),
        int(scenes_per_spawn_point),
    )
    config.camera_rig.global_camera_trajectory_library_sample_count = max(
        int(getattr(config.camera_rig, "global_camera_trajectory_library_sample_count", 8)),
        16,
    )

    config.spawn.fixed_spawn_locations_cm = tuple(JAPANESE_STYLE_ROOM_SPAWN_LOCATIONS_CM)
    config.spawn.cycle_fixed_spawn_locations_per_scene = True
    config.spawn.apply_spawn_point_registry_overrides = False
    config.spawn.respect_fixed_spawn_location_z = True
    config.spawn.trust_fixed_spawn_ground_height = True
    config.spawn.bypass_fixed_spawn_validation = True
    config.spawn.validate_grounded_reachable_spawn_location = False
    config.spawn.preferred_spawn_locations_cm = ()
    config.spawn.align_character_to_initial_camera_after_rig = False
    config.spawn.align_character_to_camera_trajectory_after_rig = False
    config.spawn.force_character_camera_facing_after_rig = False
    config.spawn.character_camera_facing_yaw_offset_deg = 0.0
    config.spawn.align_character_yaw_to_initial_camera_forward_after_rig = True
    config.spawn.character_camera_forward_relative_yaw_offset_deg = -90.0
    config.spawn.fixed_character_yaw_offset_after_rig_deg = -90.0

    # These five points are curated trusted spawns. Keep camera safety checks,
    # but do not let generic spawn validation reject the scene before render.
    config.spawn.validate_environment_overlap = False
    config.spawn.use_landmark_environment_overlap = False
    config.spawn.validate_ground_contact = False
    config.spawn.require_grounded_support_foot = False
    config.spawn.reject_initial_floor_trace_failure = False
    config.spawn.reject_actor_ground_snap_without_mesh_support = False

    config.render.disable_depth_of_field = True
    config.render.rgb_disable_multisample_effects = True
    config.render.override_anti_aliasing = True
    config.render.anti_aliasing_method = "fxaa"
    config.render.temporal_sample_count = 1
    config.render.spatial_sample_count = 1
    config.render.apply_clean_snapshot_cvars = True
    config.render.engine_warm_up_count = 0
    config.render.render_warm_up_count = 0
    config.render.use_camera_cut_for_warm_up = False

    return config


def run():
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_JAPANESE_STYLE_ROOM_TRUSTED_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    baseline_mode = _env_str(
        "STEREO_JAPANESE_STYLE_ROOM_TRUSTED_BASELINE_MODE",
        DEFAULT_BASELINE_MODE,
    ).lower()
    if baseline_mode not in {"gaussian", "uniform", "pairwise_uniform"}:
        baseline_mode = DEFAULT_BASELINE_MODE

    map_path = _env_str(
        "STEREO_JAPANESE_STYLE_ROOM_TRUSTED_MAP_PATH",
        DEFAULT_MAP_PATH,
    )
    output_dir = _env_str(
        "STEREO_JAPANESE_STYLE_ROOM_TRUSTED_OUTPUT_DIR",
        _default_output_dir_for_mode(baseline_mode),
    )
    target_scene_count = len(JAPANESE_STYLE_ROOM_SPAWN_LOCATIONS_CM) * scenes_per_spawn_point

    _configure_environment(
        map_path=map_path,
        baseline_mode=baseline_mode,
        output_dir=output_dir,
        target_scene_count=target_scene_count,
    )

    production_module = importlib.import_module("run_production_batch")
    production_module = importlib.reload(production_module)
    config = production_module.build_production_config()
    config = _apply_overrides(
        config,
        map_path=map_path,
        baseline_mode=baseline_mode,
        scenes_per_spawn_point=scenes_per_spawn_point,
    )

    engine_module = importlib.import_module("ue_dataset_engine.engine")
    log_message = (
        "[DatasetEngine] Starting JapaneseStyleRoom trusted spawn clean launcher | "
        f"spawn_points={len(JAPANESE_STYLE_ROOM_SPAWN_LOCATIONS_CM)} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"target_scenes={target_scene_count} | baseline_mode={baseline_mode} | "
        f"map={map_path} | output={output_dir} | "
        "motion_blur=off | aa_method=fxaa | temporal_samples=1 | "
        "spatial_samples=1 | rgb_disable_multisample=1"
    )
    if baseline_mode == "pairwise_uniform":
        log_message += (
            f" | histogram={os.environ.get('STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH', '')}"
        )
    unreal.log(log_message)
    return engine_module.start_engine(config)


if __name__ == "__main__":
    run()
