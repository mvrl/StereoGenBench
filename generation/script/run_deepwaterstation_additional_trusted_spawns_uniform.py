import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR_BASE = "./_workspace/OutputProduction_v4_deepwaterstation_additional_trusted_spawns"
DEFAULT_SCENES_PER_SPAWN_POINT = 15
DEFAULT_BASELINE_MODE = "uniform"
DEFAULT_MAP_PATH = "/Game/DeepWaterStation/Maps/DemoMapScalabilityEpic"
DEEPWATERSTATION_ADDITIONAL_SPAWN_LOCATIONS_CM = (
    (10088.782341, 18367.650821, -1159.999995),
    (10109.391068, 16686.638322, -1160.000007),
    (9289.100949, 16517.497233, -298.923773),
)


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


def _default_output_dir_for_mode(baseline_mode: str) -> str:
    normalized_mode = str(baseline_mode or DEFAULT_BASELINE_MODE).strip().lower()
    if normalized_mode == "pairwise_uniform":
        suffix = "pairwise_uniform"
    elif normalized_mode == "gaussian":
        suffix = "gaussian"
    else:
        suffix = "uniform"
    return f"{DEFAULT_OUTPUT_DIR_BASE}_{suffix}"


def run():
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_DEEPWATERSTATION_ADDITIONAL_TRUSTED_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    baseline_mode = _env_str(
        "STEREO_DEEPWATERSTATION_ADDITIONAL_TRUSTED_BASELINE_MODE",
        DEFAULT_BASELINE_MODE,
    ).lower()
    if baseline_mode not in {"gaussian", "uniform", "pairwise_uniform"}:
        baseline_mode = DEFAULT_BASELINE_MODE

    output_dir = _env_str(
        "STEREO_DEEPWATERSTATION_ADDITIONAL_TRUSTED_OUTPUT_DIR",
        _default_output_dir_for_mode(baseline_mode),
    )
    map_path = _env_str(
        "STEREO_DEEPWATERSTATION_ADDITIONAL_TRUSTED_MAP_PATH",
        DEFAULT_MAP_PATH,
    )

    os.environ["STEREO_TRUSTED_SPAWN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY"] = "0"
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = baseline_mode

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)

    stage = trusted_module.TrustedSpawnStage(
        name="DeepWaterStation_additional_trusted_spawns",
        map_path=map_path,
        spawn_locations_cm=DEEPWATERSTATION_ADDITIONAL_SPAWN_LOCATIONS_CM,
        target_scene_count=(
            len(DEEPWATERSTATION_ADDITIONAL_SPAWN_LOCATIONS_CM) * scenes_per_spawn_point
        ),
        baseline_mode=baseline_mode,
    )

    trusted_module.STAGES = (stage,)
    trusted_module.SCENES_PER_SPAWN_POINT = scenes_per_spawn_point
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    unreal.log(
        "[DatasetEngine] Starting DeepWaterStation additional trusted spawn launcher | "
        f"spawn_points={len(DEEPWATERSTATION_ADDITIONAL_SPAWN_LOCATIONS_CM)} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"target_scenes={stage.target_scene_count} | baseline_mode={baseline_mode} | "
        f"map={map_path} | output={output_dir}"
    )
    return trusted_module.run(stages=trusted_module.STAGES)


if __name__ == "__main__":
    run()
