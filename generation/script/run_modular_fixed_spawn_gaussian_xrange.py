import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

MAP_PATH = "/Game/Modular_Scifi_Mechanic_Base/Map/Map"
FIXED_SPAWN_CM = (-1028.314701, 211.54717, 498.313882)
CAMERA_X_MIN_CM = -1368.761134
CAMERA_X_MAX_CM = -694.541128
DEFAULT_OUTPUT_DIR = "./_workspace/OutputProduction_v4_modular_fixed_gaussian_xrange"
DEFAULT_SCENE_LIMIT = 1000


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


def _configure_environment(scene_limit: int, output_dir: str) -> None:
    for key in (
        "STEREO_REPRO_SCENE377_OUTPUT_DIR",
        "STEREO_BETA_SPAWN_GRID_FALLBACK",
        "STEREO_BETA_AUTO_DROP_FLOATING_POSE",
        "STEREO_BETA_AUTO_LIFT_PENETRATING_POSE",
        "STEREO_BETA_ALLOW_SUPPORT_FOOT_PENETRATION_DEBUG",
    ):
        os.environ.pop(key, None)

    os.environ["STEREO_USE_DISCOVERED_MAPS"] = "0"
    os.environ["STEREO_MAP_PATHS"] = MAP_PATH
    os.environ["STEREO_EXCLUDED_MAP_PATHS"] = ","
    os.environ["STEREO_EXCLUDED_MAP_PATH_PREFIXES"] = ","
    os.environ["STEREO_PREFERRED_FIRST_MAP"] = MAP_PATH

    os.environ["STEREO_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_MAP_GROUP_SCENE_QUOTA"] = str(scene_limit)
    os.environ["STEREO_TOTAL_SCENE_LIMIT"] = str(scene_limit)
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = "gaussian"
    os.environ["STEREO_RESUME_FROM_EXISTING_OUTPUT"] = "1"

    os.environ["STEREO_APPLY_SHADOW_STABILITY_CVARS"] = "1"
    os.environ["STEREO_USE_CANONICAL_FOOT_CONTACT_BOTTOM"] = "1"
    os.environ["STEREO_SKIP_MESH_BOUNDS_GROUND_ALIGNMENT_WITH_FOOT_CONTACTS"] = "1"
    os.environ["STEREO_REJECT_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT"] = "0"

    os.environ["STEREO_RENDER_ENGINE_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_RENDER_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_MAX_RENDER_RETRIES_PER_SCENE"] = "3"


def _force_modular_fixed_spawn_config(config, scene_limit: int):
    config.map_candidates = [MAP_PATH]
    config.map_scene_quotas = [int(scene_limit)]
    config.total_scene_limit = int(scene_limit)
    config.scenes_per_map = int(scene_limit)
    config.round_robin_maps = False
    config.preferred_first_map = MAP_PATH
    config.preferred_map_order = [MAP_PATH]

    config.camera_rig.baseline_distribution_mode = "gaussian"
    config.camera_rig.camera_x_min_cm = min(CAMERA_X_MIN_CM, CAMERA_X_MAX_CM)
    config.camera_rig.camera_x_max_cm = max(CAMERA_X_MIN_CM, CAMERA_X_MAX_CM)
    config.camera_rig.render_multiple_trajectories_per_spawn = True
    config.camera_rig.max_consecutive_trajectory_renders_per_spawn = max(
        int(getattr(config.camera_rig, "max_consecutive_trajectory_renders_per_spawn", 10)),
        20,
    )
    config.camera_rig.trajectory_bank_max_entries_per_spawn = max(
        int(getattr(config.camera_rig, "trajectory_bank_max_entries_per_spawn", 20)),
        80,
    )
    config.camera_rig.trajectory_bank_reuse_limit_per_build = max(
        int(getattr(config.camera_rig, "trajectory_bank_reuse_limit_per_build", 20)),
        80,
    )
    config.camera_rig.global_camera_trajectory_library_sample_count = max(
        int(getattr(config.camera_rig, "global_camera_trajectory_library_sample_count", 8)),
        24,
    )

    config.spawn.fixed_spawn_locations_cm = (FIXED_SPAWN_CM,)
    config.spawn.cycle_fixed_spawn_locations_per_scene = False
    config.spawn.respect_fixed_spawn_location_z = True
    config.spawn.trust_fixed_spawn_ground_height = True
    config.spawn.bypass_fixed_spawn_validation = True
    config.spawn.validate_grounded_reachable_spawn_location = False
    config.spawn.preferred_spawn_locations_cm = ()

    # Trust this hand-picked placement. Camera pose validation remains active,
    # including the x-range gate above, while spawn/pose collision checks are relaxed.
    config.spawn.validate_environment_overlap = False
    config.spawn.use_landmark_environment_overlap = False
    config.spawn.validate_ground_contact = False
    config.spawn.require_grounded_support_foot = False
    config.spawn.reject_initial_floor_trace_failure = False
    config.spawn.reject_actor_ground_snap_without_mesh_support = False

    return config


def run():
    scene_limit = max(1, _env_int("STEREO_MODULAR_XRANGE_SCENE_LIMIT", DEFAULT_SCENE_LIMIT))
    output_dir = _env_str("STEREO_MODULAR_XRANGE_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    _configure_environment(scene_limit, output_dir)

    unreal.log(
        "[DatasetEngine] Starting Modular fixed-spawn Gaussian x-range run | "
        f"spawn_cm={FIXED_SPAWN_CM} | camera_x=[{CAMERA_X_MIN_CM}, {CAMERA_X_MAX_CM}] | "
        f"scene_limit={scene_limit} | output={output_dir}"
    )

    production_module = importlib.import_module("run_production_batch")
    production_module = importlib.reload(production_module)
    config = production_module.build_production_config()
    config = _force_modular_fixed_spawn_config(config, scene_limit)

    engine_module = importlib.import_module("ue_dataset_engine.engine")
    return engine_module.start_engine(config)


if __name__ == "__main__":
    run()
