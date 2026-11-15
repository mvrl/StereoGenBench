import importlib.util
import sys
from pathlib import Path


def _load_external_module():
    project_python_file = Path(__file__).resolve()
    workspace_root = project_python_file.parents[3]
    external_script_dir = workspace_root / "script"
    external_script_path = (
        external_script_dir / "run_deepwaterstation_additional_trusted_spawns_uniform.py"
    )

    if str(external_script_dir) in sys.path:
        sys.path.remove(str(external_script_dir))
    sys.path.insert(0, str(external_script_dir))

    if not external_script_path.is_file():
        raise ModuleNotFoundError(
            "Could not find external DeepWaterStation additional trusted spawn script at: "
            f"{external_script_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "_external_run_deepwaterstation_additional_trusted_spawns_uniform",
        external_script_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(
            f"Could not load module spec for: {external_script_path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_EXTERNAL_MODULE = _load_external_module()

run = _EXTERNAL_MODULE.run
