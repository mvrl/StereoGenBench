import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR_BASE = "./_workspace/OutputProduction_v4_eval_unseen_trusted_spawn"
DEFAULT_SCENES_PER_SPAWN_POINT = 30
DEFAULT_BASELINE_MODE = "gaussian"

DEEPWATERSTATION_DEFAULT_MAP = "/Game/DeepWaterStation/Maps/DemoMapScalabilityEpic"
STF_DEFAULT_MAP = "/Game/STF/Pack03-LandscapePro/Maps/TestMap"

DEEPWATERSTATION_TRUSTED_SPAWN_LOCATIONS_CM = (
    (10914.721367, 20658.733654, -948.1513),
)
STF_TRUSTED_SPAWN_LOCATIONS_CM = (
    (1504.274229, 1692.55669, 35.848106),
    (-9077.606853, 13429.839284, 99.972539),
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
            "STEREO_EVAL_TRUSTED_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    baseline_mode = _env_str("STEREO_EVAL_TRUSTED_BASELINE_MODE", DEFAULT_BASELINE_MODE).lower()
    if baseline_mode not in {"gaussian", "uniform", "pairwise_uniform"}:
        baseline_mode = DEFAULT_BASELINE_MODE
    output_dir = _env_str(
        "STEREO_EVAL_TRUSTED_OUTPUT_DIR",
        _default_output_dir_for_mode(baseline_mode),
    )

    deepwaterstation_map = _env_str(
        "STEREO_DEEPWATERSTATION_TRUSTED_MAP_PATH",
        DEEPWATERSTATION_DEFAULT_MAP,
    )
    stf_map = _env_str(
        "STEREO_STF_TRUSTED_MAP_PATH",
        STF_DEFAULT_MAP,
    )

    os.environ["STEREO_TRUSTED_SPAWN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY"] = "0"
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = baseline_mode

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)

    stages = (
        trusted_module.TrustedSpawnStage(
            name="DeepWaterStation_trusted_spawn_eval_unseen",
            map_path=deepwaterstation_map,
            spawn_locations_cm=DEEPWATERSTATION_TRUSTED_SPAWN_LOCATIONS_CM,
            target_scene_count=len(DEEPWATERSTATION_TRUSTED_SPAWN_LOCATIONS_CM) * scenes_per_spawn_point,
            baseline_mode=baseline_mode,
        ),
        trusted_module.TrustedSpawnStage(
            name="STF_trusted_spawns_eval_unseen",
            map_path=stf_map,
            spawn_locations_cm=STF_TRUSTED_SPAWN_LOCATIONS_CM,
            target_scene_count=len(STF_TRUSTED_SPAWN_LOCATIONS_CM) * scenes_per_spawn_point,
            baseline_mode=baseline_mode,
        ),
    )

    trusted_module.STAGES = stages
    trusted_module.SCENES_PER_SPAWN_POINT = scenes_per_spawn_point
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    total_spawn_points = sum(len(stage.spawn_locations_cm) for stage in stages)
    total_scene_target = sum(int(stage.target_scene_count) for stage in stages)
    unreal.log(
        "[DatasetEngine] Starting eval unseen-map trusted spawn launcher | "
        f"stages={len(stages)} | spawn_points={total_spawn_points} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | total_scene_target={total_scene_target} | "
        f"baseline_mode={baseline_mode} | output={output_dir}"
    )
    unreal.log(
        "[DatasetEngine] Eval unseen-map trusted spawn maps | "
        f"DeepWaterStation={deepwaterstation_map} | STF={stf_map}"
    )
    return trusted_module.run(stages=stages)


if __name__ == "__main__":
    run()
