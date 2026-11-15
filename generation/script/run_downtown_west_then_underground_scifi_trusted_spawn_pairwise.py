import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_SCENES_PER_SPAWN_POINT = 15

DOWNTOWN_WEST_MAP = "/Game/Downtown_West/Maps/Demo_Environment"
DOWNTOWN_WEST_SPAWN_LOCATIONS_CM = (
    (-22393.272867, -270.919538, 2.577261),
    (-23057.76846, 2759.045223, -16.053299),
    (-18675.236701, -166.966364, 2.577251),
    (-15570.134033, -34.96441, 2.577255),
    (-6547.862872, -288.777109, 32.195703),
    (-1974.522067, -33.097661, 2.577261),
    (4814.240633, -117.740741, 2.577252),
    (8995.325579, -867.761, 2.577047),
)

UNDERGROUND_SCIFI_MAP = "/Game/UndergroundSciFi/Maps/UndergroundSciFi_Demo"
UNDERGROUND_SCIFI_SPAWN_LOCATIONS_CM = (
    (3848.925281, -747.848005, 99.99996),
    (2685.967827, -1222.935537, 99.999879),
)

STYLIZED_EGYPT_MAP = "/Game/Stylized_Egypt/Maps/Stylized_Egypt_Demo"
STYLIZED_EGYPT_SPAWN_LOCATIONS_CM = (
    (-2187.218343, 1060.592714, 100.000008),
    (-2172.034136, -2888.696552, 99.999347),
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
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    output_dir = _env_str(
        "STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_OUTPUT_DIR",
        DEFAULT_OUTPUT_DIR,
    )

    downtown_target = len(DOWNTOWN_WEST_SPAWN_LOCATIONS_CM) * int(scenes_per_spawn_point)
    underground_target = len(UNDERGROUND_SCIFI_SPAWN_LOCATIONS_CM) * int(scenes_per_spawn_point)
    stylized_target = len(STYLIZED_EGYPT_SPAWN_LOCATIONS_CM) * int(scenes_per_spawn_point)

    os.environ["STEREO_TRUSTED_SPAWN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY"] = "0"
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = "pairwise_uniform"
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_BIN_SIZE_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_CANDIDATE_COUNT", "96")
    os.environ["STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH"] = _env_str(
        "STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_HISTOGRAM_PATH",
        os.path.join(output_dir, "_pairwise_uniform_baseline_histogram.json").replace("\\", "/"),
    )

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)

    downtown_stage = trusted_module.TrustedSpawnStage(
        name="Downtown_West_trusted_spawn_pairwise_uniform",
        map_path=DOWNTOWN_WEST_MAP,
        spawn_locations_cm=DOWNTOWN_WEST_SPAWN_LOCATIONS_CM,
        target_scene_count=int(downtown_target),
        baseline_mode="pairwise_uniform",
    )
    underground_stage = trusted_module.TrustedSpawnStage(
        name="UndergroundSciFi_trusted_spawn_pairwise_uniform",
        map_path=UNDERGROUND_SCIFI_MAP,
        spawn_locations_cm=UNDERGROUND_SCIFI_SPAWN_LOCATIONS_CM,
        target_scene_count=int(underground_target),
        baseline_mode="pairwise_uniform",
    )
    stylized_stage = trusted_module.TrustedSpawnStage(
        name="Stylized_Egypt_trusted_spawn_pairwise_uniform",
        map_path=STYLIZED_EGYPT_MAP,
        spawn_locations_cm=STYLIZED_EGYPT_SPAWN_LOCATIONS_CM,
        target_scene_count=int(stylized_target),
        baseline_mode="pairwise_uniform",
    )

    trusted_module.STAGES = (downtown_stage, underground_stage, stylized_stage)
    trusted_module.SCENES_PER_SPAWN_POINT = int(scenes_per_spawn_point)
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    unreal.log(
        "[DatasetEngine] Starting Downtown_West -> UndergroundSciFi -> Stylized_Egypt trusted spawn pairwise launcher | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"downtown_target={downtown_target} | underground_target={underground_target} | "
        f"stylized_target={stylized_target} | "
        f"output={output_dir} | histogram={os.environ['STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH']}"
    )
    return trusted_module.run(stages=trusted_module.STAGES)


if __name__ == "__main__":
    run()
