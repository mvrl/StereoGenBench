import importlib.util
import sys
from pathlib import Path


def _load_external_module():
    project_python_file = Path(__file__).resolve()
    workspace_root = project_python_file.parents[3]
    external_script_dir = workspace_root / "script"
    external_script_path = workspace_root / "script" / "run_render_process_delete_batch.py"

    if str(external_script_dir) not in sys.path:
        sys.path.append(str(external_script_dir))

    if not external_script_path.is_file():
        raise ModuleNotFoundError(
            f"Could not find external batch script at: {external_script_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "_external_run_render_process_delete_batch",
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

build_render_process_delete_config = _EXTERNAL_MODULE.build_render_process_delete_config
run_render_process_delete_batch = _EXTERNAL_MODULE.run_render_process_delete_batch
