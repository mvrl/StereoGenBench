import importlib
import os
import sys
from typing import Optional

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR_BASE = "./_workspace/OutputProduction_v4_eval_unseen_trusted_spawn"
DEFAULT_SCENES_PER_SPAWN_POINT = 30
DEFAULT_MODE_SEQUENCE = ("gaussian", "uniform")

_PREVIOUS_STATE = globals().get("_STATE")
_STATE = {
    "mode_index": 0,
    "running": False,
    "tick_handle": None,
    "modes": DEFAULT_MODE_SEQUENCE,
    "current_mode": "",
    "scenes_per_spawn_point": DEFAULT_SCENES_PER_SPAWN_POINT,
}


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


def _default_output_dir_for_mode(mode_name: str) -> str:
    normalized_mode = str(mode_name or "gaussian").strip().lower()
    return f"{DEFAULT_OUTPUT_DIR_BASE}_{normalized_mode}"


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


def _start_mode(mode_name: str) -> None:
    normalized_mode = str(mode_name or "").strip().lower()
    if normalized_mode not in {"gaussian", "uniform", "pairwise_uniform"}:
        raise ValueError(f"Unsupported mode for eval unseen trusted spawn sequence: {mode_name}")

    scenes_per_spawn_point = int(_STATE["scenes_per_spawn_point"])
    output_dir = _env_str(
        f"STEREO_EVAL_TRUSTED_OUTPUT_DIR_{normalized_mode.upper()}",
        _default_output_dir_for_mode(normalized_mode),
    )

    os.environ["STEREO_EVAL_TRUSTED_SCENES_PER_SPAWN_POINT"] = str(scenes_per_spawn_point)
    os.environ["STEREO_EVAL_TRUSTED_BASELINE_MODE"] = normalized_mode
    os.environ["STEREO_EVAL_TRUSTED_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_SPAWN_START_STAGE"] = "1"

    launcher_module = importlib.import_module("run_eval_unseen_map_trusted_spawn_priority")
    launcher_module = importlib.reload(launcher_module)

    unreal.log(
        "[DatasetEngine] Starting eval unseen trusted spawn mode sequence entry | "
        f"mode={normalized_mode} | output={output_dir} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point}"
    )

    _STATE["current_mode"] = normalized_mode
    _STATE["running"] = True
    launcher_module.run()


def _tick_mode_sequence(_delta_seconds: float) -> None:
    if not bool(_STATE.get("running")):
        return
    if not _trusted_priority_is_idle():
        return

    finished_mode = str(_STATE.get("current_mode") or "")
    unreal.log(
        "[DatasetEngine] Eval unseen trusted spawn mode finished | "
        f"mode={finished_mode}"
    )

    _STATE["running"] = False
    _STATE["mode_index"] = int(_STATE.get("mode_index", 0)) + 1
    _start_next_mode()


def _start_next_mode() -> None:
    modes = tuple(_STATE.get("modes") or ())
    mode_index = int(_STATE.get("mode_index", 0))
    if mode_index >= len(modes):
        unreal.log("[DatasetEngine] Eval unseen trusted spawn both-mode run finished.")
        _unregister_current_tick()
        return
    _start_mode(str(modes[mode_index]))


def run():
    _unregister_previous_tick()
    _unregister_current_tick()

    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_EVAL_TRUSTED_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    _STATE["scenes_per_spawn_point"] = int(scenes_per_spawn_point)
    _STATE["modes"] = DEFAULT_MODE_SEQUENCE
    _STATE["mode_index"] = 0
    _STATE["running"] = False
    _STATE["current_mode"] = ""
    _STATE["tick_handle"] = unreal.register_slate_post_tick_callback(_tick_mode_sequence)

    unreal.log(
        "[DatasetEngine] Eval unseen trusted spawn both-mode launcher initialized | "
        f"modes={','.join(DEFAULT_MODE_SEQUENCE)} | scenes_per_spawn_point={scenes_per_spawn_point}"
    )
    _start_next_mode()


if __name__ == "__main__":
    run()
