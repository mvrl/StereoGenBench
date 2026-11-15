import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_TARGET_SCENES = 7
DEFAULT_BASELINE_MODE = "uniform"
DEFAULT_IMPLEMENTATION_ROOT = "F:/Stereo_dataset/implementation"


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


def _output_dir_for_mode(implementation_root: str, baseline_mode: str) -> str:
    normalized_root = str(implementation_root or DEFAULT_IMPLEMENTATION_ROOT).rstrip("/\\")
    normalized_mode = str(baseline_mode or DEFAULT_BASELINE_MODE).strip().lower()
    mode_suffix = "u" if normalized_mode == "uniform" else "p"
    return f"{normalized_root}/sub_{mode_suffix}"


def _prepare_clean_output_environment(baseline_mode: str, output_dir: str) -> None:
    os.environ["STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_FALLBACK_OUTPUT_DIRS"] = output_dir
    os.environ["STEREO_PRIORITY_SCAN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_PRIORITY_SCAN_FALLBACK_OUTPUT_DIRS"] = output_dir
    os.environ["STEREO_OUTPUT_MIN_FREE_GB"] = _env_str("STEREO_IMPLEMENTATION_OUTPUT_MIN_FREE_GB", "1")
    os.environ["STEREO_RESUME_FROM_EXISTING_OUTPUT"] = "1"
    os.environ["STEREO_OUTPUT_SHORT_CAMERA_NAMES"] = "1"
    os.environ["STEREO_OUTPUT_SHORT_RENDER_FOLDERS"] = "1"
    if baseline_mode == "pairwise_uniform":
        os.environ["STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_HISTOGRAM_PATH"] = (
            os.path.join(output_dir, "_pairwise_uniform_baseline_histogram.json").replace("\\", "/")
        )
    else:
        os.environ.pop("STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_HISTOGRAM_PATH", None)


def run():
    target_scenes = max(
        1,
        _env_int("STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_TARGET_SCENES", DEFAULT_TARGET_SCENES),
    )
    baseline_mode = _env_str(
        "STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_BASELINE_MODE",
        DEFAULT_BASELINE_MODE,
    ).lower()
    if baseline_mode not in {"uniform", "pairwise_uniform"}:
        raise ValueError(
            "Scene_UnfinishedBuilding clean rerun only supports uniform or pairwise_uniform."
        )

    implementation_root = _env_str(
        "STEREO_IMPLEMENTATION_OUTPUT_ROOT",
        DEFAULT_IMPLEMENTATION_ROOT,
    )
    output_dir = _output_dir_for_mode(implementation_root, baseline_mode)

    _prepare_clean_output_environment(baseline_mode, output_dir)

    single_mode_module = importlib.import_module("run_scene_unfinished_building_trusted_spawn")
    single_mode_module = importlib.reload(single_mode_module)

    os.environ["STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_TARGET_SCENES"] = str(target_scenes)
    os.environ["STEREO_SCENE_UNFINISHED_BUILDING_TRUSTED_BASELINE_MODE"] = baseline_mode

    unreal.log(
        "[DatasetEngine] Starting Scene_UnfinishedBuilding clean rerun | "
        f"mode={baseline_mode} | target_scenes={target_scenes} | "
        f"implementation_root={implementation_root} | output={output_dir}"
    )
    return single_mode_module.run()


if __name__ == "__main__":
    run()
