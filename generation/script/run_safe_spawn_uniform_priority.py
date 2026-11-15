import importlib
import os
import sys

import unreal

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


from assetsville_trusted_spawn_points import ASSETSVILLE_ALL_TRUSTED_SPAWN_LOCATIONS_CM


DEFAULT_OUTPUT_DIR = "./_workspace/OutputProduction_v4_safe_spawn_uniform"
DEFAULT_SCENES_PER_SPAWN_POINT = 100

MODULAR_MAP = "/Game/Modular_Scifi_Mechanic_Base/Map/Map"
CAR_DEALER_MAP = "/Game/Car_Dealer/Maps/Demo"
RESTAURANT_MAP = "/Game/RestaurantScene/Maps/Showcase"
GEUNJEONGJEON_MAP = "/Game/GeunjeongjeonComplex/Map/Demo_Geunjeongjeon"
JESUHAB_MAP = "/Game/JesuhabComplex/Jesuhab/Map/Demo_Jesuhab"
GANGNYEONGIEON_MAP = "/Game/GangnyeongieonComplex/Maps/Demo_Gangnyeongjeon"
ASSETSVILLE_MAP = "/Game/AssetsvilleTown/Maps/Demonstration"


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


def _build_uniform_stages(stage_class, scenes_per_spawn_point: int):
    return (
        stage_class(
            name="Modular_Scifi_Mechanic_Base_spawn_A_uniform",
            map_path=MODULAR_MAP,
            spawn_locations_cm=((-4939.883619, -828.26714, 103.884757),),
            target_scene_count=1 * scenes_per_spawn_point,
            baseline_mode="uniform",
        ),
        stage_class(
            name="Modular_Scifi_Mechanic_Base_spawn_B_xrange_uniform",
            map_path=MODULAR_MAP,
            spawn_locations_cm=((-1028.314701, 211.54717, 498.313882),),
            target_scene_count=1 * scenes_per_spawn_point,
            baseline_mode="uniform",
            camera_x_min_cm=-1368.761134,
            camera_x_max_cm=-694.541128,
        ),
        stage_class(
            name="Car_Dealer_fixed_spawns_uniform",
            map_path=CAR_DEALER_MAP,
            spawn_locations_cm=(
                (376.638977, 1415.311258, 108.849658),
                (431.825925, 797.268358, 437.014186),
                (677.082529, 2369.450458, 108.849781),
                (875.350572, 3209.077717, 109.066487),
            ),
            target_scene_count=4 * scenes_per_spawn_point,
            baseline_mode="uniform",
        ),
        stage_class(
            name="RestaurantScene_fixed_spawn_uniform",
            map_path=RESTAURANT_MAP,
            spawn_locations_cm=((158.04132, 7.766667, 20.000016),),
            target_scene_count=1 * scenes_per_spawn_point,
            baseline_mode="uniform",
        ),
        stage_class(
            name="GeunjeongjeonComplex_fixed_spawns_uniform",
            map_path=GEUNJEONGJEON_MAP,
            spawn_locations_cm=(
                (94.531239, 4519.305365, 412.687696),
                (-504.645304, 4519.305365, 412.687697),
            ),
            target_scene_count=2 * scenes_per_spawn_point,
            baseline_mode="uniform",
        ),
        stage_class(
            name="JesuhabComplex_fixed_spawns_uniform",
            map_path=JESUHAB_MAP,
            spawn_locations_cm=(
                (-194.757605, 14605.63557, -564.000023),
                (-1906.62569, 7392.003089, -564.000003),
                (-315.338878, 7419.191235, -564.000007),
                (2099.714682, -5498.286221, -564.0),
                (-1969.263342, -5762.205384, -564.000005),
            ),
            target_scene_count=5 * scenes_per_spawn_point,
            baseline_mode="uniform",
        ),
        stage_class(
            name="GangnyeongieonComplex_fixed_spawns_uniform",
            map_path=GANGNYEONGIEON_MAP,
            spawn_locations_cm=(
                (-11.218403, -6651.974201, 391.941254),
                (741.406326, -6651.974201, 391.941249),
                (-64.698894, -5278.049274, 297.609776),
                (1561.269851, -5108.896537, 170.000001),
            ),
            target_scene_count=4 * scenes_per_spawn_point,
            baseline_mode="uniform",
        ),
        stage_class(
            name="AssetsvilleTown_fixed_spawns_uniform",
            map_path=ASSETSVILLE_MAP,
            spawn_locations_cm=ASSETSVILLE_ALL_TRUSTED_SPAWN_LOCATIONS_CM,
            target_scene_count=len(ASSETSVILLE_ALL_TRUSTED_SPAWN_LOCATIONS_CM) * scenes_per_spawn_point,
            baseline_mode="uniform",
        ),
    )


def run():
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_SAFE_UNIFORM_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    output_dir = _env_str("STEREO_SAFE_UNIFORM_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)

    os.environ["STEREO_TRUSTED_SPAWN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY"] = "0"

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)
    stages = _build_uniform_stages(
        trusted_module.TrustedSpawnStage,
        scenes_per_spawn_point,
    )

    trusted_module.STAGES = stages
    trusted_module.SCENES_PER_SPAWN_POINT = scenes_per_spawn_point
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    total_spawn_points = sum(len(stage.spawn_locations_cm) for stage in stages)
    total_scene_target = sum(int(stage.target_scene_count) for stage in stages)
    unreal.log(
        "[DatasetEngine] Starting safe-spawn uniform priority launcher | "
        f"stages={len(stages)} | spawn_points={total_spawn_points} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"total_scene_target={total_scene_target} | output={output_dir}"
    )
    return trusted_module.run(stages=stages)


if __name__ == "__main__":
    run()
