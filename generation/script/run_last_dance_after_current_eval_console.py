import importlib
import os
import sys
from pathlib import Path


SCRIPT_FILE = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_FILE.parents[1]
PROJECT_PYTHON_DIR = WORKSPACE_ROOT / "StereoDataset" / "Content" / "Python"

if str(PROJECT_PYTHON_DIR) in sys.path:
    sys.path.remove(str(PROJECT_PYTHON_DIR))
sys.path.insert(0, str(PROJECT_PYTHON_DIR))


def run():
    module = importlib.import_module("run_last_dance_after_current_eval")
    module = importlib.reload(module)
    return module.run()


if __name__ == "__main__":
    run()

