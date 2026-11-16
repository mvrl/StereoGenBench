"""The depth colour ramp of ``tools/preview_sheet.py``."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
pytest.importorskip("av")

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "preview_sheet.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("preview_sheet", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_depth_ramp_runs_from_blue_near_to_red_far():
    preview_sheet = _load_tool()
    near, middle, far = preview_sheet._jet(np.array([0.0, 0.5, 1.0]))

    assert near[2] > near[0] and near[1] == 0
    assert middle[1] == 255
    assert far[0] > far[2] and far[1] == 0
