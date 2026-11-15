import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_SCENES_PER_SPAWN_POINT = 15

OWD_YUCCA_PACK_MAP = "/Game/OWD_Yucca_Pack/Maps/Scene"
OWD_YUCCA_PACK_SPAWN_LOCATIONS_CM = (
    (-9135.508709, -959.677052, 89.903379),
    (-9135.508709, -367.105847, 89.903378),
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
            "STEREO_OWD_YUCCA_PACK_TRUSTED_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    output_dir = _env_str(
        "STEREO_OWD_YUCCA_PACK_TRUSTED_OUTPUT_DIR",
        DEFAULT_OUTPUT_DIR,
    )
    target_scene_count = len(OWD_YUCCA_PACK_SPAWN_LOCATIONS_CM) * int(scenes_per_spawn_point)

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
        "STEREO_OWD_YUCCA_PACK_TRUSTED_HISTOGRAM_PATH",
        os.path.join(output_dir, "_pairwise_uniform_baseline_histogram.json").replace("\\", "/"),
    )

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)

    stage = trusted_module.TrustedSpawnStage(
        name="OWD_Yucca_Pack_trusted_spawn_pairwise_uniform",
        map_path=OWD_YUCCA_PACK_MAP,
        spawn_locations_cm=OWD_YUCCA_PACK_SPAWN_LOCATIONS_CM,
        target_scene_count=int(target_scene_count),
        baseline_mode="pairwise_uniform",
    )

    trusted_module.STAGES = (stage,)
    trusted_module.SCENES_PER_SPAWN_POINT = int(scenes_per_spawn_point)
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    unreal.log(
        "[DatasetEngine] Starting OWD_Yucca_Pack trusted spawn pairwise launcher | "
        f"spawn_points={len(OWD_YUCCA_PACK_SPAWN_LOCATIONS_CM)} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"target_scenes={target_scene_count} | output={output_dir} | "
        f"histogram={os.environ['STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH']}"
    )
    return trusted_module.run(stages=trusted_module.STAGES)


if __name__ == "__main__":
    run()
