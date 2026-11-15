from pathlib import Path


_PACKAGE_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _PACKAGE_DIR.parents[3]
_EXTERNAL_PACKAGE_DIR = _WORKSPACE_ROOT / "script" / "ue_dataset_engine"

if _EXTERNAL_PACKAGE_DIR.is_dir():
    __path__.append(str(_EXTERNAL_PACKAGE_DIR))
else:
    raise ModuleNotFoundError(
        f"Could not find external ue_dataset_engine package at: {_EXTERNAL_PACKAGE_DIR}"
    )
