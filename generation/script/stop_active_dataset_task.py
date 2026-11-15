import importlib
import os
import sys
import traceback

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def _unregister_tick_from_module(module) -> None:
    state = getattr(module, "_STATE", None)
    if not isinstance(state, dict):
        return
    tick_handle = state.get("tick_handle")
    if tick_handle is not None:
        try:
            unreal.unregister_slate_post_tick_callback(tick_handle)
        except Exception:
            pass
        state["tick_handle"] = None
    state["running"] = False
    stages = tuple(getattr(module, "STAGES", ()) or ())
    if "stage_index" in state:
        state["stage_index"] = len(stages)


def run():
    unreal.log("[DatasetEngine] Stop request received from stop_active_dataset_task.py")

    try:
        mrq_utils = importlib.import_module("ue_dataset_engine.mrq_utils")
        importlib.reload(mrq_utils)
    except Exception:
        mrq_utils = None

    try:
        engine_module = importlib.import_module("ue_dataset_engine.engine")
        importlib.reload(engine_module)
    except Exception:
        unreal.log_error(traceback.format_exc())
        return

    try:
        trusted_module = importlib.import_module("run_trusted_spawn_priority")
        importlib.reload(trusted_module)
        _unregister_tick_from_module(trusted_module)
    except Exception:
        pass

    active_engine = getattr(engine_module, "ACTIVE_ENGINE", None)
    if active_engine is not None:
        try:
            if mrq_utils is not None:
                mrq_utils.clear_mrq_queue()
        except Exception:
            unreal.log_warning("[DatasetEngine] clear_mrq_queue() raised during stop request.")

        try:
            active_engine._cleanup_scene_context()
        except Exception:
            unreal.log_warning("[DatasetEngine] _cleanup_scene_context() raised during stop request.")

        try:
            active_engine._clear_active_engine()
        except Exception:
            unreal.log_warning("[DatasetEngine] _clear_active_engine() raised during stop request.")

    try:
        unreal.EditorLevelLibrary.editor_end_play()
    except Exception:
        pass

    unreal.log("[DatasetEngine] Stop request finished.")


if __name__ == "__main__":
    run()
