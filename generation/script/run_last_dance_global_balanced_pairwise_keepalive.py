import importlib
import os
import sys
import traceback

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)


_PREVIOUS_STATE = globals().get("_STATE")
_STATE = {
    "tick_handle": None,
    "released": False,
}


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


def _active_engine_running() -> bool:
    try:
        engine_module = importlib.import_module("ue_dataset_engine.engine")
        return getattr(engine_module, "ACTIVE_ENGINE", None) is not None
    except Exception:
        return False


def _trusted_priority_is_idle() -> bool:
    try:
        trusted_module = importlib.import_module("run_trusted_spawn_priority")
    except Exception:
        return False

    state = getattr(trusted_module, "_STATE", None)
    stages = tuple(getattr(trusted_module, "STAGES", ()) or ())
    if not isinstance(state, dict):
        return False
    if bool(state.get("running")):
        return False
    stage_index = int(state.get("stage_index", 0))
    return stage_index >= len(stages)


def _release_keepalive() -> None:
    if bool(_STATE.get("released")):
        return
    _STATE["released"] = True
    _unregister_current_tick()
    unreal.EditorPythonScriptingLibrary.set_keep_python_script_alive(False)
    unreal.log("[DatasetEngine] Released keepalive for last_dance global-balanced pairwise launcher.")


def _tick_release_when_done(_delta_seconds: float) -> None:
    if _active_engine_running():
        return
    if not _trusted_priority_is_idle():
        return
    _release_keepalive()


def run():
    unreal.EditorPythonScriptingLibrary.set_keep_python_script_alive(True)
    _unregister_previous_tick()
    _unregister_current_tick()
    _STATE["released"] = False

    launcher_module = importlib.import_module("run_safe_spawn_pairwise_uniform_global_balanced_priority")
    launcher_module = importlib.reload(launcher_module)

    _STATE["tick_handle"] = unreal.register_slate_post_tick_callback(_tick_release_when_done)

    try:
        result = launcher_module.run()
        if (not _active_engine_running()) and _trusted_priority_is_idle():
            _release_keepalive()
        return result
    except Exception:
        unreal.log_error(traceback.format_exc())
        _release_keepalive()
        raise


if __name__ == "__main__":
    run()

