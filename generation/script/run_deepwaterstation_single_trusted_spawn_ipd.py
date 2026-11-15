import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/OutputProduction_v4_deepwaterstation_single_trusted_spawn_gaussian"
DEFAULT_TARGET_SCENE_COUNT = 5
DEFAULT_MAP_PATH = "/Game/DeepWaterStation/Maps/DemoMapScalabilityEpic"
DEEPWATERSTATION_SINGLE_SPAWN_LOCATION_CM = (
    (8962.202618, 17182.590623, -407.794366),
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


def run():
    target_scene_count = max(
        1,
        _env_int(
            "STEREO_DEEPWATERSTATION_SINGLE_TRUSTED_TARGET_SCENES",
            DEFAULT_TARGET_SCENE_COUNT,
        ),
    )
    output_dir = _env_str(
        "STEREO_DEEPWATERSTATION_SINGLE_TRUSTED_OUTPUT_DIR",
        DEFAULT_OUTPUT_DIR,
    )
    map_path = _env_str(
        "STEREO_DEEPWATERSTATION_SINGLE_TRUSTED_MAP_PATH",
        DEFAULT_MAP_PATH,
    )

    os.environ["STEREO_TRUSTED_SPAWN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY"] = "0"
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = "gaussian"

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)

    stage = trusted_module.TrustedSpawnStage(
        name="DeepWaterStation_single_trusted_spawn_ipd",
        map_path=map_path,
        spawn_locations_cm=DEEPWATERSTATION_SINGLE_SPAWN_LOCATION_CM,
        target_scene_count=int(target_scene_count),
        baseline_mode="gaussian",
    )

    trusted_module.STAGES = (stage,)
    trusted_module.SCENES_PER_SPAWN_POINT = int(target_scene_count)
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    unreal.log(
        "[DatasetEngine] Starting DeepWaterStation single trusted spawn IPD launcher | "
        f"spawn_points={len(DEEPWATERSTATION_SINGLE_SPAWN_LOCATION_CM)} | "
        f"target_scenes={target_scene_count} | baseline_mode=gaussian | "
        f"map={map_path} | output={output_dir}"
    )
    return trusted_module.run(stages=trusted_module.STAGES)


if __name__ == "__main__":
    run()
