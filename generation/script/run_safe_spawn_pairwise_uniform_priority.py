import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_SCENES_PER_SPAWN_POINT = 100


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


def _pairwise_stage_from_uniform_stage(stage_class, stage):
    return stage_class(
        name=str(stage.name).replace("_uniform", "_pairwise_uniform"),
        map_path=stage.map_path,
        spawn_locations_cm=stage.spawn_locations_cm,
        target_scene_count=stage.target_scene_count,
        baseline_mode="pairwise_uniform",
        camera_x_min_cm=stage.camera_x_min_cm,
        camera_x_max_cm=stage.camera_x_max_cm,
        absolute_map_quota=stage.absolute_map_quota,
    )


def run():
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_SAFE_PAIRWISE_UNIFORM_SCENES_PER_SPAWN_POINT",
            _env_int("STEREO_SAFE_UNIFORM_SCENES_PER_SPAWN_POINT", DEFAULT_SCENES_PER_SPAWN_POINT),
        ),
    )
    output_dir = _env_str("STEREO_SAFE_PAIRWISE_UNIFORM_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)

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
        "STEREO_SAFE_PAIRWISE_UNIFORM_HISTOGRAM_PATH",
        os.path.join(output_dir, "_pairwise_uniform_baseline_histogram.json").replace("\\", "/"),
    )

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)
    uniform_module = importlib.import_module("run_safe_spawn_uniform_priority")
    uniform_module = importlib.reload(uniform_module)

    uniform_stages = uniform_module._build_uniform_stages(  # pylint: disable=protected-access
        trusted_module.TrustedSpawnStage,
        scenes_per_spawn_point,
    )
    stages = tuple(
        _pairwise_stage_from_uniform_stage(trusted_module.TrustedSpawnStage, stage)
        for stage in uniform_stages
    )

    trusted_module.STAGES = stages
    trusted_module.SCENES_PER_SPAWN_POINT = scenes_per_spawn_point
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    total_spawn_points = sum(len(stage.spawn_locations_cm) for stage in stages)
    total_scene_target = sum(int(stage.target_scene_count) for stage in stages)
    unreal.log(
        "[DatasetEngine] Starting safe-spawn pairwise-uniform priority launcher | "
        f"stages={len(stages)} | spawn_points={total_spawn_points} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"total_scene_target={total_scene_target} | output={output_dir} | "
        f"histogram={os.environ['STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH']}"
    )
    return trusted_module.run(stages=stages)


if __name__ == "__main__":
    run()
