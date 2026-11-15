import importlib
import os
import sys
import traceback

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)


def run_validation_batch_keepalive():
    unreal.EditorPythonScriptingLibrary.set_keep_python_script_alive(True)

    engine_module = importlib.import_module("ue_dataset_engine.engine")
    validation_module = importlib.import_module("run_production_batch_validation")
    importlib.reload(engine_module)
    importlib.reload(validation_module)

    original_clear_active_engine = engine_module.AutonomousDatasetEngine._clear_active_engine

    def _clear_active_engine_and_release(self):
        try:
            original_clear_active_engine(self)
        finally:
            unreal.EditorPythonScriptingLibrary.set_keep_python_script_alive(False)

    engine_module.AutonomousDatasetEngine._clear_active_engine = _clear_active_engine_and_release

    try:
        return validation_module.run_validation_batch()
    except Exception:
        unreal.log_error(traceback.format_exc())
        unreal.EditorPythonScriptingLibrary.set_keep_python_script_alive(False)
        raise


if __name__ == "__main__":
    run_validation_batch_keepalive()
