import importlib
import os
import sys
from typing import Sequence

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_TARGET_SCENES = 7
DEFAULT_MODE_SEQUENCE = ("gaussian", "uniform", "pairwise_uniform")
SCENE_UNFINISHED_BUILDING_SPAWN_POINT_COUNT = 1

_PREVIOUS_STATE = globals().get("_STATE")
_STATE = {
    "mode_index": 0,
    "running": False,
    "tick_handle": None,
    "modes": DEFAULT_MODE_SEQUENCE,
    "current_mode": "",
    "target_scenes": DEFAULT_TARGET_SCENES,
}


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return int(default)
    try:
        return int(str(raw_value).strip())
    except Exception:
        return int(default)


def _trusted_priority_is_idle() -> bool:
    try:
        trusted_module = importlib.import_module("run_trusted_spawn_priority")
    except Exception:
        return False

    state = getattr(trusted_module, "_STATE", None)
    stages = getattr(trusted_module, "STAGES", ())
    if not isinstance(state, dict):
        return False
    if bool(state.get("running")):
        return False
    stage_index = int(state.get("stage_index", 0))
    return stage_index >= len(tuple(stages))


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


def _unregister_current_tick() -> None:
    tick_handle = _STATE.get("tick_handle")
    if tick_handle is None:
        return
    try:
        unreal.unregister_slate_post_tick_callback(tick_handle)
    except Exception:
        pass
    _STATE["tick_handle"] = None


def _mode_output_env_name(mode_name: str) -> str:
    return (
        f"STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_OUTPUT_DIR_"
        f"{str(mode_name).strip().upper()}"
    )


def _start_mode(mode_name: str) -> None:
    normalized_mode = str(mode_name or "").strip().lower()
    if normalized_mode not in {"gaussian", "uniform", "pairwise_uniform"}:
        raise ValueError(f"Unsupported Scene_UnfinishedBuilding baseline mode: {mode_name}")

    target_scenes = int(_STATE["target_scenes"])

    single_mode_module = importlib.import_module(
        "run_scene_unfinished_building_trusted_spawn"
    )
    single_mode_module = importlib.reload(single_mode_module)

    os.environ["STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_TARGET_SCENES"] = str(
        target_scenes
    )
    os.environ["STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_BASELINE_MODE"] = normalized_mode
    os.environ["STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_OUTPUT_DIR"] = os.environ.get(
        _mode_output_env_name(normalized_mode),
        single_mode_module._default_output_dir_for_mode(normalized_mode),
    )

    unreal.log(
        "[DatasetEngine] Starting Scene_UnfinishedBuilding G/U/P sequence entry | "
        f"mode={normalized_mode} | target_scenes={target_scenes} | "
        f"output={os.environ['STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_OUTPUT_DIR']}"
    )

    _STATE["current_mode"] = normalized_mode
    _STATE["running"] = True
    single_mode_module.run()


def _tick_mode_sequence(_delta_seconds: float) -> None:
    if not bool(_STATE.get("running")):
        return
    if not _trusted_priority_is_idle():
        return

    finished_mode = str(_STATE.get("current_mode") or "")
    unreal.log(
        "[DatasetEngine] Scene_UnfinishedBuilding trusted spawn mode finished | "
        f"mode={finished_mode}"
    )

    _STATE["running"] = False
    _STATE["mode_index"] = int(_STATE.get("mode_index", 0)) + 1
    _start_next_mode()


def _start_next_mode() -> None:
    modes: Sequence[str] = tuple(_STATE.get("modes") or ())
    mode_index = int(_STATE.get("mode_index", 0))
    if mode_index >= len(modes):
        unreal.log("[DatasetEngine] Scene_UnfinishedBuilding trusted spawn G/U/P run finished.")
        _unregister_current_tick()
        return
    _start_mode(str(modes[mode_index]))


def run():
    _unregister_previous_tick()
    _unregister_current_tick()

    target_scenes = max(
        1,
        _env_int(
            "STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_TARGET_SCENES",
            DEFAULT_TARGET_SCENES,
        ),
    )

    _STATE["target_scenes"] = int(target_scenes)
    _STATE["modes"] = DEFAULT_MODE_SEQUENCE
    _STATE["mode_index"] = 0
    _STATE["running"] = False
    _STATE["current_mode"] = ""
    _STATE["tick_handle"] = unreal.register_slate_post_tick_callback(
        _tick_mode_sequence
    )

    unreal.log(
        "[DatasetEngine] Scene_UnfinishedBuilding trusted spawn G/U/P launcher initialized | "
        f"modes={','.join(DEFAULT_MODE_SEQUENCE)} | "
        f"spawn_points={SCENE_UNFINISHED_BUILDING_SPAWN_POINT_COUNT} | "
        f"target_scenes_per_mode={target_scenes}"
    )
    _start_next_mode()


if __name__ == "__main__":
    run()
