import importlib
import os
import random
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_TARGET_SCENE_COUNT = 30
DEFAULT_SELECTED_MAP_COUNT = 5
DEFAULT_RANDOM_SEED = 20260505
DEFAULT_HISTOGRAM_PATH = "./_workspace/last_dance/_pairwise_uniform_baseline_histogram.json"

ROCKY_SAND_PACK_MAP_PATHS = tuple(
    f"/Game/ROCKY_SAND_PACK/maps/Volume{index:02d}"
    for index in range(1, 21)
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


def _select_map_paths(selected_map_count: int, random_seed: int):
    rng = random.Random(int(random_seed))
    selected_map_paths = list(ROCKY_SAND_PACK_MAP_PATHS)
    rng.shuffle(selected_map_paths)
    return selected_map_paths[: int(selected_map_count)]


def _distribute_scene_quotas(total_scene_count: int, map_count: int):
    if map_count <= 0:
        return []

    base_quota = int(total_scene_count) // int(map_count)
    remainder = int(total_scene_count) % int(map_count)
    quotas = []
    for map_index in range(map_count):
        quotas.append(base_quota + (1 if map_index < remainder else 0))
    return quotas


def run():
    target_scene_count = max(
        1,
        _env_int(
            "STEREO_ROCKY_SAND_PACK_PAIRWISE_TARGET_SCENES",
            DEFAULT_TARGET_SCENE_COUNT,
        ),
    )
    random_seed = _env_int(
        "STEREO_ROCKY_SAND_PACK_PAIRWISE_RANDOM_SEED",
        DEFAULT_RANDOM_SEED,
    )
    selected_map_count = max(
        1,
        min(
            len(ROCKY_SAND_PACK_MAP_PATHS),
            target_scene_count,
            _env_int(
                "STEREO_ROCKY_SAND_PACK_PAIRWISE_SELECTED_MAP_COUNT",
                DEFAULT_SELECTED_MAP_COUNT,
            ),
        ),
    )
    output_dir = _env_str(
        "STEREO_ROCKY_SAND_PACK_PAIRWISE_OUTPUT_DIR",
        DEFAULT_OUTPUT_DIR,
    )
    histogram_path = _env_str(
        "STEREO_ROCKY_SAND_PACK_PAIRWISE_HISTOGRAM_PATH",
        DEFAULT_HISTOGRAM_PATH,
    )

    selected_map_paths = _select_map_paths(selected_map_count, random_seed)
    scene_quotas = _distribute_scene_quotas(target_scene_count, len(selected_map_paths))
    per_map_cap = max(scene_quotas) if scene_quotas else int(target_scene_count)

    os.environ["STEREO_USE_DISCOVERED_MAPS"] = "0"
    os.environ["STEREO_MAP_PATHS"] = ",".join(selected_map_paths)
    os.environ["STEREO_EXCLUDED_MAP_PATHS"] = ","
    os.environ["STEREO_EXCLUDED_MAP_PATH_PREFIXES"] = ","
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = "pairwise_uniform"
    os.environ["STEREO_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_RESUME_FROM_EXISTING_OUTPUT"] = "1"
    os.environ["STEREO_TOTAL_SCENE_LIMIT"] = str(int(target_scene_count))
    os.environ["STEREO_MAP_GROUP_SCENE_QUOTA"] = str(int(per_map_cap))
    os.environ["STEREO_PREFERRED_FIRST_MAP"] = selected_map_paths[0]
    os.environ["STEREO_RANDOM_SEED"] = str(int(random_seed))
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_BIN_SIZE_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_CANDIDATE_COUNT", "96")
    os.environ["STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH"] = histogram_path
    os.environ.setdefault("STEREO_BETA_SPAWN_GRID_FALLBACK", "1")
    os.environ.setdefault("STEREO_BETA_AUTO_DROP_FLOATING_POSE", "1")

    production_module = importlib.import_module("run_production_batch")
    production_module = importlib.reload(production_module)
    config = production_module.build_production_config()

    config.map_candidates = list(selected_map_paths)
    config.map_scene_quotas = [int(quota) for quota in scene_quotas]
    config.total_scene_limit = int(target_scene_count)
    config.scenes_per_map = int(per_map_cap)
    config.round_robin_maps = True
    config.preferred_first_map = selected_map_paths[0]
    config.preferred_map_order = list(selected_map_paths)
    config.promote_current_editor_map = False
    config.render.base_output_dir = output_dir
    config.render.resume_scene_index_from_existing_output = True
    config.camera_rig.baseline_distribution_mode = "pairwise_uniform"
    config.camera_rig.pairwise_uniform_histogram_path = histogram_path
    config.spawn.fixed_spawn_locations_cm = ()
    config.spawn.preferred_spawn_locations_cm = ()
    config.spawn.apply_spawn_point_registry_overrides = False
    config.spawn.beta_ground_trace_grid_fallback_enabled = True
    config.spawn.beta_auto_drop_floating_pose_enabled = True

    unreal.log(
        "[DatasetEngine] Starting ROCKY_SAND_PACK pairwise random launcher | "
        f"target_scenes={target_scene_count} | selected_map_count={len(selected_map_paths)} | "
        f"random_seed={random_seed} | map_scene_quotas={scene_quotas} | "
        f"selected_maps={selected_map_paths} | output={output_dir} | histogram={histogram_path}"
    )

    engine_module = importlib.import_module("ue_dataset_engine.engine")
    return engine_module.start_engine(config)


if __name__ == "__main__":
    run()
