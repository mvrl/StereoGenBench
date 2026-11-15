import importlib
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


from assetsville_trusted_spawn_points import ASSETSVILLE_ALL_TRUSTED_SPAWN_LOCATIONS_CM


@dataclass(frozen=True)
class TrustedSpawnStage:
    name: str
    map_path: str
    spawn_locations_cm: Tuple[Tuple[float, float, float], ...]
    target_scene_count: int
    baseline_mode: str = "gaussian"
    camera_x_min_cm: Optional[float] = None
    camera_x_max_cm: Optional[float] = None
    absolute_map_quota: Optional[int] = None


SCENES_PER_SPAWN_POINT = 100
DEFAULT_OUTPUT_DIR = "./_workspace/OutputProduction_v4_trusted_spawn_priority"

RESTAURANT_MAP = "/Game/RestaurantScene/Maps/Showcase"
GEUNJEONGJEON_MAP = "/Game/GeunjeongjeonComplex/Map/Demo_Geunjeongjeon"
GANGNYEONGIEON_MAP = "/Game/GangnyeongieonComplex/Maps/Demo_Gangnyeongjeon"
ASSETSVILLE_MAP = "/Game/AssetsvilleTown/Maps/Demonstration"

STAGES: Tuple[TrustedSpawnStage, ...] = (
    TrustedSpawnStage(
        name="RestaurantScene_fixed_spawn",
        map_path=RESTAURANT_MAP,
        spawn_locations_cm=((158.04132, 7.766667, 20.000016),),
        target_scene_count=SCENES_PER_SPAWN_POINT,
        baseline_mode="gaussian",
    ),
    TrustedSpawnStage(
        name="GeunjeongjeonComplex_fixed_spawns",
        map_path=GEUNJEONGJEON_MAP,
        spawn_locations_cm=(
            (94.531239, 4519.305365, 412.687696),
            (-504.645304, 4519.305365, 412.687697),
        ),
        target_scene_count=2 * SCENES_PER_SPAWN_POINT,
        baseline_mode="gaussian",
    ),
    TrustedSpawnStage(
        name="GangnyeongieonComplex_fixed_spawns",
        map_path=GANGNYEONGIEON_MAP,
        spawn_locations_cm=(
            (-11.218403, -6651.974201, 391.941254),
            (741.406326, -6651.974201, 391.941249),
            (-64.698894, -5278.049274, 297.609776),
            (1561.269851, -5108.896537, 170.000001),
        ),
        target_scene_count=4 * SCENES_PER_SPAWN_POINT,
        baseline_mode="gaussian",
    ),
    TrustedSpawnStage(
        name="AssetsvilleTown_fixed_spawns",
        map_path=ASSETSVILLE_MAP,
        spawn_locations_cm=ASSETSVILLE_ALL_TRUSTED_SPAWN_LOCATIONS_CM,
        target_scene_count=len(ASSETSVILLE_ALL_TRUSTED_SPAWN_LOCATIONS_CM) * SCENES_PER_SPAWN_POINT,
        baseline_mode="gaussian",
    ),
)

_PREVIOUS_STATE = globals().get("_STATE")

_STATE = {
    "stage_index": 0,
    "running": False,
    "tick_handle": None,
    "output_dir": DEFAULT_OUTPUT_DIR,
    "last_start_time": 0.0,
}


def _env_str(name: str, default: str) -> str:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return str(default)
    return str(raw_value).strip() or str(default)


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return int(default)
    try:
        return int(str(raw_value).strip())
    except Exception:
        return int(default)


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return bool(default)
    normalized_value = str(raw_value).strip().lower()
    if normalized_value in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized_value in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _clear_test_environment() -> None:
    for key in (
        "STEREO_REPRO_SCENE377_OUTPUT_DIR",
        "STEREO_BETA_SPAWN_GRID_FALLBACK",
        "STEREO_BETA_AUTO_DROP_FLOATING_POSE",
        "STEREO_BETA_AUTO_LIFT_PENETRATING_POSE",
        "STEREO_BETA_ALLOW_SUPPORT_FOOT_PENETRATION_DEBUG",
        "STEREO_CAMERA_X_MIN_CM",
        "STEREO_CAMERA_X_MAX_CM",
    ):
        os.environ.pop(key, None)


def _cumulative_total_before(stage_index: int) -> int:
    return sum(int(stage.target_scene_count) for stage in STAGES[:stage_index])


def _cumulative_total_through(stage_index: int) -> int:
    return sum(int(stage.target_scene_count) for stage in STAGES[: stage_index + 1])


def _cumulative_map_quota_through(stage_index: int) -> int:
    stage = STAGES[stage_index]
    if stage.absolute_map_quota is not None:
        return int(stage.absolute_map_quota)
    return sum(
        int(previous_stage.target_scene_count)
        for previous_stage in STAGES[: stage_index + 1]
        if previous_stage.map_path == stage.map_path
    )


def _configure_environment(stage: TrustedSpawnStage, cumulative_total: int, map_quota: int, output_dir: str) -> None:
    _clear_test_environment()

    os.environ["STEREO_USE_DISCOVERED_MAPS"] = "0"
    os.environ["STEREO_MAP_PATHS"] = stage.map_path
    os.environ["STEREO_EXCLUDED_MAP_PATHS"] = ","
    os.environ["STEREO_EXCLUDED_MAP_PATH_PREFIXES"] = ","
    os.environ["STEREO_PREFERRED_FIRST_MAP"] = stage.map_path

    os.environ["STEREO_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_MAP_GROUP_SCENE_QUOTA"] = str(int(map_quota))
    os.environ.pop("STEREO_TOTAL_SCENE_LIMIT", None)
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = str(stage.baseline_mode or "gaussian")
    os.environ["STEREO_RESUME_FROM_EXISTING_OUTPUT"] = "1"

    os.environ["STEREO_APPLY_SHADOW_STABILITY_CVARS"] = "1"
    os.environ["STEREO_DISABLE_DEPTH_OF_FIELD"] = "1"
    os.environ["STEREO_USE_CANONICAL_FOOT_CONTACT_BOTTOM"] = "1"
    os.environ["STEREO_SKIP_MESH_BOUNDS_GROUND_ALIGNMENT_WITH_FOOT_CONTACTS"] = "1"
    os.environ["STEREO_REJECT_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT"] = "0"
    os.environ["STEREO_FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG"] = "0"
    os.environ["STEREO_CHARACTER_CAMERA_FACING_YAW_OFFSET_DEG"] = "0"
    os.environ["STEREO_ALIGN_CHARACTER_YAW_TO_INITIAL_CAMERA_FORWARD_AFTER_RIG"] = "1"
    os.environ["STEREO_CHARACTER_CAMERA_FORWARD_RELATIVE_YAW_OFFSET_DEG"] = "-90"
    os.environ["STEREO_FIXED_CHARACTER_YAW_OFFSET_AFTER_RIG_DEG"] = "-90"

    os.environ["STEREO_RENDER_ENGINE_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_RENDER_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_MAX_RENDER_RETRIES_PER_SCENE"] = "3"


def _apply_stage_overrides(config, stage: TrustedSpawnStage, cumulative_total: int, map_quota: int):
    config.map_candidates = [stage.map_path]
    config.map_scene_quotas = [int(map_quota)]
    config.total_scene_limit = None
    config.scenes_per_map = int(map_quota)
    config.round_robin_maps = False
    config.preferred_first_map = stage.map_path
    config.preferred_map_order = [stage.map_path]

    config.camera_rig.baseline_distribution_mode = str(stage.baseline_mode or "gaussian")
    config.render.disable_depth_of_field = True
    config.camera_rig.enable_spawn_point_trajectory_bank = False
    config.camera_rig.enable_persistent_trajectory_key_registry = True
    config.camera_rig.persistent_trajectory_key_registry_scan_existing_outputs = True
    config.camera_rig.allow_live_camera_trajectory_generation = False
    config.camera_rig.render_multiple_trajectories_per_spawn = False
    config.camera_rig.max_consecutive_trajectory_renders_per_spawn = 1
    config.camera_rig.global_camera_trajectory_library_sample_count = max(
        int(getattr(config.camera_rig, "global_camera_trajectory_library_sample_count", 8)),
        24,
    )
    if stage.camera_x_min_cm is not None and stage.camera_x_max_cm is not None:
        config.camera_rig.camera_x_min_cm = min(float(stage.camera_x_min_cm), float(stage.camera_x_max_cm))
        config.camera_rig.camera_x_max_cm = max(float(stage.camera_x_min_cm), float(stage.camera_x_max_cm))
    else:
        config.camera_rig.camera_x_min_cm = None
        config.camera_rig.camera_x_max_cm = None

    config.spawn.fixed_spawn_locations_cm = tuple(stage.spawn_locations_cm)
    config.spawn.cycle_fixed_spawn_locations_per_scene = len(stage.spawn_locations_cm) > 1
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

    # These are hand-verified placements. Keep camera validation active, but do
    # not reject the scene because the generic spawn validator disagrees with it.
    config.spawn.validate_environment_overlap = False
    config.spawn.use_landmark_environment_overlap = False
    config.spawn.validate_ground_contact = False
    config.spawn.require_grounded_support_foot = False
    config.spawn.reject_initial_floor_trace_failure = False
    config.spawn.reject_actor_ground_snap_without_mesh_support = False

    return config


def _unregister_current_tick() -> None:
    tick_handle = _STATE.get("tick_handle")
    if tick_handle is None:
        return
    try:
        unreal.unregister_slate_post_tick_callback(tick_handle)
    except Exception:
        pass
    _STATE["tick_handle"] = None


def _start_random_autoround_after_priority() -> None:
    _unregister_current_tick()
    output_dir = str(_STATE["output_dir"])
    os.environ["STEREO_AUTOROUND_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_AUTOROUND_PREFERRED_FIRST_MAP"] = ""
    os.environ["STEREO_AUTOROUND_RANDOMIZE_MAP_ORDER"] = "1"
    os.environ.setdefault("STEREO_AUTOROUND_SCENE_QUOTA", str(SCENES_PER_SPAWN_POINT))
    os.environ.setdefault(
        "STEREO_AUTOROUND_EXCLUDED_MAP_PREFIXES",
        "/Game/Scene_UnfinishedBuilding,/Game/ParagonProps",
    )
    unreal.log(
        "[DatasetEngine] Trusted spawn priority stages finished. "
        "Continuing with random discovered-map safe autoround."
    )
    autoround_module = importlib.import_module("run_production_autoround_safe")
    autoround_module = importlib.reload(autoround_module)
    autoround_module.run()


def _start_stage() -> None:
    state = _STATE
    stage_index = int(state["stage_index"])
    if stage_index >= len(STAGES):
        if _env_bool("STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY", True):
            _start_random_autoround_after_priority()
        else:
            unreal.log("[DatasetEngine] Trusted spawn priority run finished.")
        return

    stage = STAGES[stage_index]
    output_dir = str(state["output_dir"])
    cumulative_total = _cumulative_total_through(stage_index)
    map_quota = _cumulative_map_quota_through(stage_index)
    already_targeted = _cumulative_total_before(stage_index)

    _configure_environment(stage, cumulative_total, map_quota, output_dir)

    camera_x_label = "none"
    if stage.camera_x_min_cm is not None and stage.camera_x_max_cm is not None:
        camera_x_label = f"[{min(stage.camera_x_min_cm, stage.camera_x_max_cm)}, {max(stage.camera_x_min_cm, stage.camera_x_max_cm)}]"
    unreal.log(
        "[DatasetEngine] Starting trusted spawn priority stage "
        f"{stage_index + 1}/{len(STAGES)} | name={stage.name} | map={stage.map_path} | "
        f"stage_target={stage.target_scene_count} | cumulative_total={cumulative_total} | "
        f"already_targeted={already_targeted} | map_quota={map_quota} | "
        f"spawn_points={len(stage.spawn_locations_cm)} | baseline={stage.baseline_mode} | "
        f"camera_x={camera_x_label} | output={output_dir}"
    )

    production_module = importlib.import_module("run_production_batch")
    production_module = importlib.reload(production_module)
    config = production_module.build_production_config()
    config = _apply_stage_overrides(config, stage, cumulative_total, map_quota)

    engine_module = importlib.import_module("ue_dataset_engine.engine")
    state["running"] = True
    state["last_start_time"] = time.time()
    engine_module.start_engine(config)


def _tick_auto_stage(_delta_seconds: float) -> None:
    state = _STATE
    if not state["running"]:
        return

    try:
        from ue_dataset_engine.engine import ACTIVE_ENGINE
    except Exception:
        ACTIVE_ENGINE = None

    if ACTIVE_ENGINE is not None:
        return

    completed_stage_index = int(state["stage_index"])
    elapsed_seconds = max(0.0, time.time() - float(state.get("last_start_time") or time.time()))
    unreal.log(
        "[DatasetEngine] Trusted spawn priority stage finished | "
        f"stage={completed_stage_index + 1}/{len(STAGES)} | elapsed_seconds={elapsed_seconds:.1f}"
    )
    state["running"] = False
    state["stage_index"] = completed_stage_index + 1
    _start_stage()


def _unregister_previous_tick() -> None:
    old_state = _PREVIOUS_STATE
    if not old_state:
        return
    tick_handle = old_state.get("tick_handle")
    if tick_handle is None:
        return
    try:
        unreal.unregister_slate_post_tick_callback(tick_handle)
    except Exception:
        pass
    old_state["tick_handle"] = None


def run(stages: Sequence[TrustedSpawnStage] = STAGES):
    if tuple(stages) != STAGES:
        raise ValueError("Custom stages are not supported by this launcher yet.")

    _unregister_previous_tick()
    _STATE["stage_index"] = max(0, _env_int("STEREO_TRUSTED_SPAWN_START_STAGE", 1) - 1)
    _STATE["running"] = False
    _STATE["output_dir"] = _env_str("STEREO_TRUSTED_SPAWN_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    _STATE["tick_handle"] = unreal.register_slate_post_tick_callback(_tick_auto_stage)

    total_scene_target = sum(int(stage.target_scene_count) for stage in STAGES)
    unreal.log(
        "[DatasetEngine] Trusted spawn priority launcher initialized | "
        f"stages={len(STAGES)} | total_scene_target={total_scene_target} | "
        f"scenes_per_spawn_point={SCENES_PER_SPAWN_POINT} | output={_STATE['output_dir']}"
    )
    _start_stage()


if __name__ == "__main__":
    run()
