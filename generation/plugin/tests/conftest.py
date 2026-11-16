import sys
from pathlib import Path
from unittest import mock

_GENERATION_ROOT = Path(__file__).resolve().parents[2]
for _path in (
    _GENERATION_ROOT / "plugin" / "StereoGenRig" / "Content" / "Python",
    _GENERATION_ROOT / "script",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# The engine package imports Unreal's embedded module on import. These tests
# exercise config mapping only, so a stand-in module is enough on the host.
sys.modules.setdefault("unreal", mock.MagicMock(name="unreal"))
