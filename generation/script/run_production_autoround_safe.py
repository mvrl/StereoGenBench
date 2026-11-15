import importlib
import os
import time

import unreal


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


ROUND_SCENE_QUOTA = int(os.environ.get("STEREO_AUTOROUND_SCENE_QUOTA", "100") or "100")
START_ROUND = int(os.environ.get("STEREO_AUTOROUND_START_ROUND", "1") or "1")
MAX_ROUNDS_RAW = str(os.environ.get("STEREO_AUTOROUND_MAX_ROUNDS", "") or "").strip()
MAX_ROUNDS = int(MAX_ROUNDS_RAW) if MAX_ROUNDS_RAW else None
NEXT_ROUND_DELAY_SECONDS = float(os.environ.get("STEREO_AUTOROUND_NEXT_DELAY_SECONDS", "5.0") or "5.0")
RANDOMIZE_MAP_ORDER = _env_bool("STEREO_AUTOROUND_RANDOMIZE_MAP_ORDER", False)

OUTPUT_DIR = os.environ.get("STEREO_AUTOROUND_OUTPUT_DIR", "./_workspace/OutputProduction_v4")
EXCLUDED_MAP_PREFIXES = os.environ.get(
    "STEREO_AUTOROUND_EXCLUDED_MAP_PREFIXES",
    "/Game/Scene_UnfinishedBuilding,/Game/ParagonProps",
)
PREFERRED_FIRST_MAP = os.environ.get(
    "STEREO_AUTOROUND_PREFERRED_FIRST_MAP",
    "/Game/Car_Dealer/Maps/Demo",
)


_STATE = {
    "round": START_ROUND,
    "running": False,
    "engine": None,
    "pending_tick_handle": None,
    "pending_start_after": 0.0,
    "original_clear_active_engine": None,
}

_HOOK_FLAG = "_stereo_safe_autoround_hook"
_HOOK_ORIGINAL = "_stereo_safe_autoround_original"


def _set_env_for_round(round_number: int) -> None:
    cumulative_quota = max(1, int(round_number)) * max(1, int(ROUND_SCENE_QUOTA))

    for key in (
        "STEREO_REPRO_SCENE377_OUTPUT_DIR",
        "STEREO_MAP_PATHS",
        "STEREO_TOTAL_SCENE_LIMIT",
        "STEREO_BETA_SPAWN_GRID_FALLBACK",
        "STEREO_BETA_AUTO_DROP_FLOATING_POSE",
        "STEREO_BETA_AUTO_LIFT_PENETRATING_POSE",
        "STEREO_BETA_ALLOW_SUPPORT_FOOT_PENETRATION_DEBUG",
    ):
        os.environ.pop(key, None)

    os.environ["STEREO_USE_DISCOVERED_MAPS"] = "1"
    os.environ["STEREO_MAP_PATHS"] = ","
    os.environ["STEREO_EXCLUDED_MAP_PATHS"] = ","
    os.environ["STEREO_EXCLUDED_MAP_PATH_PREFIXES"] = str(EXCLUDED_MAP_PREFIXES or "")
    os.environ["STEREO_PREFERRED_FIRST_MAP"] = str(PREFERRED_FIRST_MAP or "")

    os.environ["STEREO_OUTPUT_DIR"] = str(OUTPUT_DIR)
    os.environ["STEREO_MAP_GROUP_SCENE_QUOTA"] = str(cumulative_quota)
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = "uniform"
    os.environ["STEREO_RESUME_FROM_EXISTING_OUTPUT"] = "1"

    os.environ["STEREO_APPLY_SHADOW_STABILITY_CVARS"] = "1"
    os.environ["STEREO_DISABLE_DEPTH_OF_FIELD"] = "1"
    os.environ["STEREO_USE_CANONICAL_FOOT_CONTACT_BOTTOM"] = "1"
    os.environ["STEREO_SKIP_MESH_BOUNDS_GROUND_ALIGNMENT_WITH_FOOT_CONTACTS"] = "1"
    os.environ["STEREO_BETA_SPAWN_GRID_FALLBACK"] = "1"
    os.environ["STEREO_BETA_AUTO_DROP_FLOATING_POSE"] = "1"
    os.environ["STEREO_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT_MIN_CM"] = "2.0"
    os.environ["STEREO_PREFER_GROUND_HIT_NEAREST_CANDIDATE_Z"] = "1"
    os.environ["STEREO_GROUND_HIT_ABOVE_CANDIDATE_TOLERANCE_CM"] = "150.0"
    os.environ["STEREO_FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG"] = "0"
    os.environ["STEREO_CHARACTER_CAMERA_FACING_YAW_OFFSET_DEG"] = "0"
    os.environ["STEREO_ALIGN_CHARACTER_YAW_TO_INITIAL_CAMERA_FORWARD_AFTER_RIG"] = "1"
    os.environ["STEREO_CHARACTER_CAMERA_FORWARD_RELATIVE_YAW_OFFSET_DEG"] = "-90"
    os.environ["STEREO_FIXED_CHARACTER_YAW_OFFSET_AFTER_RIG_DEG"] = "-90"

    os.environ["STEREO_RENDER_ENGINE_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_RENDER_WARM_UP_COUNT"] = "0"
    os.environ["STEREO_MAX_RENDER_RETRIES_PER_SCENE"] = "3"


def _cancel_pending_tick() -> None:
    handle = _STATE.get("pending_tick_handle")
    if handle is not None:
        try:
            unreal.unregister_slate_post_tick_callback(handle)
        except Exception:
            pass
    _STATE["pending_tick_handle"] = None


def _restore_clear_hook() -> None:
    engine_module = importlib.import_module("ue_dataset_engine.engine")
    current_clear = engine_module.AutonomousDatasetEngine._clear_active_engine
    original = (
        _STATE.get("original_clear_active_engine")
        or getattr(current_clear, _HOOK_ORIGINAL, None)
    )
    if original is not None:
        engine_module.AutonomousDatasetEngine._clear_active_engine = original
    _STATE["original_clear_active_engine"] = None


def stop() -> None:
    _cancel_pending_tick()
    _restore_clear_hook()
    _STATE["running"] = False
    _STATE["engine"] = None
    unreal.log("[DatasetEngine] Safe autoround stopped.")


def _install_clear_hook() -> None:
    engine_module = importlib.import_module("ue_dataset_engine.engine")
    current_clear = engine_module.AutonomousDatasetEngine._clear_active_engine

    if getattr(current_clear, _HOOK_FLAG, False):
        original_clear = getattr(current_clear, _HOOK_ORIGINAL, None)
        if original_clear is not None:
            engine_module.AutonomousDatasetEngine._clear_active_engine = original_clear
            current_clear = original_clear
        else:
            return

    _STATE["original_clear_active_engine"] = current_clear

    def _clear_active_engine_and_schedule_next(engine_self):
        tracked_engine = _STATE.get("engine")
        is_tracked_engine = tracked_engine is not None and engine_self is tracked_engine
        try:
            return current_clear(engine_self)
        finally:
            if not is_tracked_engine or not _STATE.get("running"):
                return
            _STATE["running"] = False
            _STATE["engine"] = None
            unreal.log("[DatasetEngine] Production round %d finished." % int(_STATE["round"]))
            _STATE["round"] = int(_STATE["round"]) + 1
            _schedule_next_round()

    setattr(_clear_active_engine_and_schedule_next, _HOOK_FLAG, True)
    setattr(_clear_active_engine_and_schedule_next, _HOOK_ORIGINAL, current_clear)
    engine_module.AutonomousDatasetEngine._clear_active_engine = _clear_active_engine_and_schedule_next


def _schedule_next_round() -> None:
    _cancel_pending_tick()

    if MAX_ROUNDS is not None and int(_STATE["round"]) > int(MAX_ROUNDS):
        unreal.log("[DatasetEngine] Safe autoround finished all requested rounds.")
        _restore_clear_hook()
        return

    _STATE["pending_start_after"] = time.time() + max(0.0, float(NEXT_ROUND_DELAY_SECONDS))

    def _delayed_start_tick(_delta_seconds):
        if time.time() < float(_STATE.get("pending_start_after") or 0.0):
            return
        _cancel_pending_tick()
        _start_round()

    _STATE["pending_tick_handle"] = unreal.register_slate_post_tick_callback(_delayed_start_tick)


def _start_round() -> None:
    if _STATE.get("running"):
        unreal.log_warning("[DatasetEngine] Safe autoround refused to start: a round is already running.")
        return

    round_number = int(_STATE["round"])
    _set_env_for_round(round_number)

    cumulative_quota = round_number * max(1, int(ROUND_SCENE_QUOTA))
    unreal.log(
        "[DatasetEngine] Starting safe production round %d | cumulative quota per map=%d | excluded=%s | preferred_first=%s | randomize_map_order=%s"
        % (
            round_number,
            cumulative_quota,
            str(EXCLUDED_MAP_PREFIXES or ""),
            str(PREFERRED_FIRST_MAP or ""),
            str(bool(RANDOMIZE_MAP_ORDER)),
        )
    )

    production_module = importlib.import_module("run_production_batch")
    production_module = importlib.reload(production_module)
    config = production_module.build_production_config()
    if RANDOMIZE_MAP_ORDER:
        config.preferred_first_map = ""
        config.preferred_map_order = []
        config.promote_current_editor_map = False

    # build_production_config reloads ue_dataset_engine modules, so install the completion hook after it.
    _install_clear_hook()
    engine_module = importlib.import_module("ue_dataset_engine.engine")
    engine = engine_module.AutonomousDatasetEngine(config)
    _STATE["engine"] = engine
    _STATE["running"] = True
    engine_module.ACTIVE_ENGINE = engine

    try:
        engine.start()
    except Exception:
        _STATE["running"] = False
        _STATE["engine"] = None
        _restore_clear_hook()
        raise


def run() -> None:
    _cancel_pending_tick()
    _start_round()


if __name__ == "__main__":
    run()
