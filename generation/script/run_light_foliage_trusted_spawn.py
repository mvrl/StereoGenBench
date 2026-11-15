import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR_BASE = "./_workspace/OutputProduction_v4_light_foliage_trusted_spawn"
DEFAULT_SCENES_PER_SPAWN_POINT = 9
DEFAULT_BASELINE_MODE = "gaussian"
DEFAULT_MAP_PATH = "/Game/Light_Foliage/Maps/Showcase"
LIGHT_FOLIAGE_SPAWN_LOCATIONS_CM = (
    (196.269902, 199.655773, 138.503773),
    (-816.26519, -1090.383011, 111.89509),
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
    if normalized_mode == "uniform":
        suffix = "uniform"
    elif normalized_mode == "pairwise_uniform":
        suffix = "pairwise_uniform"
    else:
        suffix = "gaussian"
    return f"{DEFAULT_OUTPUT_DIR_BASE}_{suffix}"


def run():
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_LIGHT_FOLIAGE_TRUSTED_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    baseline_mode = _env_str(
        "STEREO_LIGHT_FOLIAGE_TRUSTED_BASELINE_MODE",
        DEFAULT_BASELINE_MODE,
    ).lower()
    if baseline_mode not in {"gaussian", "uniform", "pairwise_uniform"}:
        baseline_mode = DEFAULT_BASELINE_MODE

    output_dir = _env_str(
        "STEREO_LIGHT_FOLIAGE_TRUSTED_OUTPUT_DIR",
        _default_output_dir_for_mode(baseline_mode),
    )
    map_path = _env_str(
        "STEREO_LIGHT_FOLIAGE_TRUSTED_MAP_PATH",
        DEFAULT_MAP_PATH,
    )
    target_scene_count = len(LIGHT_FOLIAGE_SPAWN_LOCATIONS_CM) * int(scenes_per_spawn_point)

    os.environ["STEREO_TRUSTED_SPAWN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY"] = "0"
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = baseline_mode

    if baseline_mode == "pairwise_uniform":
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_CM", "10")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_CM", "200")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_BIN_SIZE_CM", "10")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM", "10")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM", "200")
        os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_CANDIDATE_COUNT", "96")
        os.environ["STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH"] = _env_str(
            "STEREO_LIGHT_FOLIAGE_TRUSTED_HISTOGRAM_PATH",
            os.path.join(output_dir, "_pairwise_uniform_baseline_histogram.json").replace("\\", "/"),
        )

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)

    stage = trusted_module.TrustedSpawnStage(
        name=f"Light_Foliage_trusted_spawn_{baseline_mode}",
        map_path=map_path,
        spawn_locations_cm=LIGHT_FOLIAGE_SPAWN_LOCATIONS_CM,
        target_scene_count=int(target_scene_count),
        baseline_mode=baseline_mode,
    )

    trusted_module.STAGES = (stage,)
    trusted_module.SCENES_PER_SPAWN_POINT = int(scenes_per_spawn_point)
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    log_message = (
        "[DatasetEngine] Starting Light_Foliage trusted spawn launcher | "
        f"spawn_points={len(LIGHT_FOLIAGE_SPAWN_LOCATIONS_CM)} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"target_scenes={target_scene_count} | baseline_mode={baseline_mode} | "
        f"map={map_path} | output={output_dir}"
    )
    if baseline_mode == "pairwise_uniform":
        log_message += (
            f" | histogram={os.environ.get('STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH', '')}"
        )
    unreal.log(log_message)
    return trusted_module.run(stages=trusted_module.STAGES)


if __name__ == "__main__":
    run()
