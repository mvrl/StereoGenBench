import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/proceduralntr_vol2_pairwise_priority"
DEFAULT_TARGET_SCENE_COUNT = 1000
DEFAULT_HISTOGRAM_PATH = "./_workspace/last_dance/_pairwise_uniform_baseline_histogram.json"

SNOW_MAP = "/Game/ProceduralNtr_vol2/maps/Demo_Scene"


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
        _env_int("STEREO_PROCEDURAL_NTR_TARGET_SCENES", DEFAULT_TARGET_SCENE_COUNT),
    )
    output_dir = _env_str("STEREO_PROCEDURAL_NTR_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    histogram_path = _env_str(
        "STEREO_PROCEDURAL_NTR_HISTOGRAM_PATH",
        DEFAULT_HISTOGRAM_PATH,
    )

    os.environ["STEREO_USE_DISCOVERED_MAPS"] = "0"
    os.environ["STEREO_MAP_PATHS"] = SNOW_MAP
    os.environ["STEREO_EXCLUDED_MAP_PATHS"] = ""
    os.environ["STEREO_EXCLUDED_MAP_PATH_PREFIXES"] = ""
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = "pairwise_uniform"
    os.environ["STEREO_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_RESUME_FROM_EXISTING_OUTPUT"] = "1"
    os.environ["STEREO_TOTAL_SCENE_LIMIT"] = str(target_scene_count)
    os.environ["STEREO_MAP_GROUP_SCENE_QUOTA"] = str(target_scene_count)
    os.environ["STEREO_PREFERRED_FIRST_MAP"] = SNOW_MAP
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_BIN_SIZE_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_CANDIDATE_COUNT", "96")
    os.environ["STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH"] = histogram_path
    os.environ.setdefault("STEREO_BETA_SPAWN_GRID_FALLBACK", "1")
    os.environ.setdefault("STEREO_BETA_AUTO_DROP_FLOATING_POSE", "1")

    batch_module = importlib.import_module("run_production_batch")
    batch_module = importlib.reload(batch_module)
    config = batch_module.build_production_config()

    config.map_candidates = [SNOW_MAP]
    config.map_scene_quotas = [int(target_scene_count)]
    config.total_scene_limit = int(target_scene_count)
    config.scenes_per_map = int(target_scene_count)
    config.preferred_first_map = SNOW_MAP
    config.preferred_map_order = [SNOW_MAP]
    config.promote_current_editor_map = False
    config.round_robin_maps = False
    config.render.base_output_dir = output_dir
    config.render.resume_scene_index_from_existing_output = True
    config.camera_rig.baseline_distribution_mode = "pairwise_uniform"
    config.camera_rig.pairwise_uniform_histogram_path = histogram_path
    config.spawn.fixed_spawn_locations_cm = ()
    config.spawn.preferred_spawn_locations_cm = ()
    config.spawn.apply_spawn_point_registry_overrides = False

    if not os.path.isfile(histogram_path):
        unreal.log_warning(
            "[DatasetEngine] Pairwise histogram file does not exist yet. "
            f"A new histogram will be started at: {histogram_path}"
        )

    unreal.log(
        "[DatasetEngine] Starting ProceduralNtr_vol2 Demo_Scene pairwise launcher | "
        f"target_scenes={target_scene_count} | output={output_dir} | "
        f"histogram={histogram_path} | random_spawn_registry_overrides=0"
    )

    from ue_dataset_engine.engine import start_engine

    return start_engine(config)


if __name__ == "__main__":
    run()
