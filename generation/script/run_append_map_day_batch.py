import importlib
import importlib.util
import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)


def _load_local_batch_module():
    module_path = os.path.join(SCRIPT_DIR, "run_render_process_delete_batch.py")
    spec = importlib.util.spec_from_file_location("_local_run_render_process_delete_batch", module_path)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"Could not load batch module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAP_PATH = "/Game/JapaneseStyleRoom/Levels/Map_Day"
APPEND_SCENES = 25
RANDOM_SEED = None
OUTPUT_DIR = "./_workspace/OutputProduction_v3"
FALLBACK_OUTPUT_DIRS = [
    "./_workspace_alt/OutputProduction_v3",
    "./_workspace/OutputProduction_v3",
]
OUTPUT_MIN_FREE_GB = 10
HOST_PYTHON_EXECUTABLE = "python"
RGB_CRF = 18
CAMERA_COUNT = 6
MAX_SCENE_GENERATION_ATTEMPTS = 120
MAX_RENDER_RETRIES_PER_SCENE = 6
MAP_DAY_RECT_CORNER_A_CM = (-343.9, -310.9, 0.0)
MAP_DAY_RECT_CORNER_B_CM = (273.61, 171.8, 0.0)
MAP_DAY_FORBIDDEN_RECT_CM = (-50.70, -210.6, 178.75, 30.365)
MAP_DAY_FORBIDDEN_SPAWN_MARGIN_CM = 24.0
CONTINUE_WITH_PRODUCTION_AFTER_MAP_DAY = True


def _reload_dataset_engine_modules():
    module_names = (
        "ue_dataset_engine.models",
        "ue_dataset_engine.config",
        "ue_dataset_engine.asset_utils",
        "ue_dataset_engine.source_importer",
        "ue_dataset_engine.scene_builder",
        "ue_dataset_engine.sequence_builder",
        "ue_dataset_engine.mrq_utils",
        "ue_dataset_engine.postprocess_bridge",
        "ue_dataset_engine.engine",
    )

    for module_name in module_names:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
        else:
            importlib.import_module(module_name)


def _build_rectangular_spawn_grid(corner_a, corner_b, divisions_x: int, divisions_y: int):
    min_x = min(float(corner_a[0]), float(corner_b[0]))
    max_x = max(float(corner_a[0]), float(corner_b[0]))
    min_y = min(float(corner_a[1]), float(corner_b[1]))
    max_y = max(float(corner_a[1]), float(corner_b[1]))
    base_z = (float(corner_a[2]) + float(corner_b[2])) * 0.5

    step_count_x = max(1, int(divisions_x))
    step_count_y = max(1, int(divisions_y))
    grid_points = []
    for ix in range(step_count_x):
        alpha_x = 0.5 if step_count_x == 1 else float(ix) / float(step_count_x - 1)
        x = min_x + ((max_x - min_x) * alpha_x)
        for iy in range(step_count_y):
            alpha_y = 0.5 if step_count_y == 1 else float(iy) / float(step_count_y - 1)
            y = min_y + ((max_y - min_y) * alpha_y)
            grid_points.append((x, y, base_z))

    return tuple(grid_points)


def _build_map_day_seed_points():
    min_x = min(float(MAP_DAY_RECT_CORNER_A_CM[0]), float(MAP_DAY_RECT_CORNER_B_CM[0]))
    max_x = max(float(MAP_DAY_RECT_CORNER_A_CM[0]), float(MAP_DAY_RECT_CORNER_B_CM[0]))
    min_y = min(float(MAP_DAY_RECT_CORNER_A_CM[1]), float(MAP_DAY_RECT_CORNER_B_CM[1]))
    max_y = max(float(MAP_DAY_RECT_CORNER_A_CM[1]), float(MAP_DAY_RECT_CORNER_B_CM[1]))
    base_z = (float(MAP_DAY_RECT_CORNER_A_CM[2]) + float(MAP_DAY_RECT_CORNER_B_CM[2])) * 0.5
    span_x = max_x - min_x
    span_y = max_y - min_y
    inset_x = span_x * 0.22
    inset_y = span_y * 0.20
    left_inner_x = min_x + inset_x
    right_inner_x = max_x - inset_x
    center_left_x = min_x + (span_x * 0.35)
    upper_inner_y = max_y - inset_y
    lower_inner_y = min_y + inset_y
    upper_mid_y = min_y + (span_y * 0.68)
    lower_mid_y = min_y + (span_y * 0.32)
    forbidden_min_x = min(float(MAP_DAY_FORBIDDEN_RECT_CM[0]), float(MAP_DAY_FORBIDDEN_RECT_CM[2])) - float(MAP_DAY_FORBIDDEN_SPAWN_MARGIN_CM)
    forbidden_max_x = max(float(MAP_DAY_FORBIDDEN_RECT_CM[0]), float(MAP_DAY_FORBIDDEN_RECT_CM[2])) + float(MAP_DAY_FORBIDDEN_SPAWN_MARGIN_CM)
    forbidden_min_y = min(float(MAP_DAY_FORBIDDEN_RECT_CM[1]), float(MAP_DAY_FORBIDDEN_RECT_CM[3])) - float(MAP_DAY_FORBIDDEN_SPAWN_MARGIN_CM)
    forbidden_max_y = max(float(MAP_DAY_FORBIDDEN_RECT_CM[1]), float(MAP_DAY_FORBIDDEN_RECT_CM[3])) + float(MAP_DAY_FORBIDDEN_SPAWN_MARGIN_CM)

    def _is_forbidden(x_value: float, y_value: float) -> bool:
        return forbidden_min_x <= float(x_value) <= forbidden_max_x and forbidden_min_y <= float(y_value) <= forbidden_max_y

    candidate_points = (
        (left_inner_x, lower_inner_y, base_z),
        (left_inner_x, lower_mid_y, base_z),
        (left_inner_x, upper_mid_y, base_z),
        (left_inner_x, upper_inner_y, base_z),
        (center_left_x, lower_mid_y, base_z),
        (center_left_x, upper_mid_y, base_z),
        (center_left_x, upper_inner_y, base_z),
        (right_inner_x, upper_mid_y, base_z),
        (right_inner_x, upper_inner_y, base_z),
    )

    filtered_points = []
    for candidate_point in candidate_points:
        if _is_forbidden(candidate_point[0], candidate_point[1]):
            continue
        if candidate_point in filtered_points:
            continue
        filtered_points.append(candidate_point)
        if len(filtered_points) >= 5:
            break

    if len(filtered_points) < 5:
        raise RuntimeError("[DatasetEngine] Could not build 5 valid Map_Day seed points outside the forbidden table region.")

    return tuple(filtered_points[:5])


def _build_append_runtime_config():
    _reload_dataset_engine_modules()
    batch_module = _load_local_batch_module()
    config = batch_module.build_render_process_delete_config(
        map_paths=[MAP_PATH],
        total_scenes=max(1, int(APPEND_SCENES)),
        scenes_per_map=max(1, int(APPEND_SCENES)),
        random_seed=RANDOM_SEED,
        output_dir=OUTPUT_DIR,
        host_python_executable=HOST_PYTHON_EXECUTABLE,
        rgb_crf=RGB_CRF,
        camera_count=CAMERA_COUNT,
    )
    config.render.output_fallback_dirs = list(FALLBACK_OUTPUT_DIRS)
    config.render.output_min_free_bytes = int(OUTPUT_MIN_FREE_GB * (1024 ** 3))
    config.render.resume_scene_index_from_existing_output = True
    config.source_import.enabled = False
    config.render.overwrite_existing_output = False
    return config


def _scan_append_output_state(config, mrq_utils_module, asset_utils_module):
    map_name = asset_utils_module.resolved_map_name(MAP_PATH)
    existing_output_state = mrq_utils_module.scan_existing_output_state(
        config.render.base_output_dir,
        config,
        map_name_aliases_by_primary={
            map_name: asset_utils_module.map_name_aliases(MAP_PATH, map_name),
        },
    )
    existing_total_scene_count = int(existing_output_state["scene_count"])
    existing_map_scene_count = int(existing_output_state["scene_counts_by_map"].get(map_name, 0))
    return map_name, existing_total_scene_count, existing_map_scene_count


def build_append_map_day_config(target_map_scene_count=None, target_total_scene_count=None):
    if int(APPEND_SCENES) <= 0:
        raise RuntimeError("[DatasetEngine] APPEND_SCENES must be positive.")

    config = _build_append_runtime_config()
    mrq_utils_module = importlib.import_module("ue_dataset_engine.mrq_utils")
    asset_utils_module = importlib.import_module("ue_dataset_engine.asset_utils")

    map_name, existing_total_scene_count, existing_map_scene_count = _scan_append_output_state(
        config,
        mrq_utils_module,
        asset_utils_module,
    )

    if target_map_scene_count is None:
        target_map_scene_count = existing_map_scene_count + int(APPEND_SCENES)
    if target_total_scene_count is None:
        target_total_scene_count = existing_total_scene_count + int(APPEND_SCENES)

    target_map_scene_count = max(int(target_map_scene_count), existing_map_scene_count)
    target_total_scene_count = max(int(target_total_scene_count), existing_total_scene_count)

    config.map_candidates = [MAP_PATH]
    config.map_scene_quotas = [target_map_scene_count]
    config.scenes_per_map = target_map_scene_count
    config.total_scene_limit = target_total_scene_count
    config.round_robin_maps = False
    config.random_seed = RANDOM_SEED
    config.max_scene_generation_attempts = MAX_SCENE_GENERATION_ATTEMPTS
    config.max_render_retries_per_scene = MAX_RENDER_RETRIES_PER_SCENE
    config.preferred_first_map = MAP_PATH
    config.spawn.fixed_spawn_locations_cm = _build_map_day_seed_points()
    config.spawn.cycle_fixed_spawn_locations_per_scene = True
    config.spawn.respect_fixed_spawn_location_z = True
    config.spawn.trust_fixed_spawn_ground_height = True
    config.spawn.preferred_spawn_locations_cm = ()
    config.spawn.preferred_spawn_attempts_per_location = 1

    print(
        "[DatasetEngine] Append Map_Day batch configured | "
        f"existing_map_scene_count={existing_map_scene_count} | "
        f"append_scenes={APPEND_SCENES} | "
        f"target_map_scene_count={target_map_scene_count} | "
        f"existing_total_scene_count={existing_total_scene_count} | "
        f"target_total_scene_count={target_total_scene_count} | "
        f"fixed_spawn_count={len(config.spawn.fixed_spawn_locations_cm)} | "
        f"respect_fixed_spawn_z={config.spawn.respect_fixed_spawn_location_z} | "
        "spawn_pattern=5 seeds x 5 camera groups"
    )

    return config


def run_append_map_day_batch():
    probe_config = _build_append_runtime_config()
    mrq_utils_module = importlib.import_module("ue_dataset_engine.mrq_utils")
    asset_utils_module = importlib.import_module("ue_dataset_engine.asset_utils")
    _, initial_total_scene_count, initial_map_scene_count = _scan_append_output_state(
        probe_config,
        mrq_utils_module,
        asset_utils_module,
    )
    target_map_scene_count = initial_map_scene_count + int(APPEND_SCENES)
    target_total_scene_count = initial_total_scene_count + int(APPEND_SCENES)

    engine_module = importlib.import_module("ue_dataset_engine.engine")
    production_module = importlib.import_module("run_production_batch")
    original_clear_active_engine = engine_module.AutonomousDatasetEngine._clear_active_engine
    append_engine_holder = {"engine": None}
    follow_up_started = {"value": False}

    def _start_append_engine():
        append_config = build_append_map_day_config(
            target_map_scene_count=target_map_scene_count,
            target_total_scene_count=target_total_scene_count,
        )
        engine_module.ACTIVE_ENGINE = engine_module.AutonomousDatasetEngine(append_config)
        append_engine_holder["engine"] = engine_module.ACTIVE_ENGINE
        return engine_module.ACTIVE_ENGINE.start()

    def _clear_active_engine_and_continue():
        active_engine = getattr(engine_module, "ACTIVE_ENGINE", None)
        is_append_engine = active_engine is append_engine_holder["engine"]
        original_clear_active_engine()

        if not is_append_engine or follow_up_started["value"]:
            return

        _, current_total_scene_count, current_map_scene_count = _scan_append_output_state(
            probe_config,
            mrq_utils_module,
            asset_utils_module,
        )
        engine_module.AutonomousDatasetEngine._clear_active_engine = original_clear_active_engine
        if not CONTINUE_WITH_PRODUCTION_AFTER_MAP_DAY:
            return

        importlib.reload(production_module)
        follow_up_started["value"] = True
        appended_scene_count = max(0, int(current_map_scene_count) - int(initial_map_scene_count))

        production_config = production_module.build_production_config()
        production_config.preferred_first_map = None
        print(
            "[DatasetEngine] Map_Day append batch finished. "
            f"appended_scene_count={appended_scene_count} | "
            f"target_append_scenes={APPEND_SCENES} | "
            "Starting follow-up production batch for remaining maps."
        )
        engine_module.start_engine(production_config)

    engine_module.AutonomousDatasetEngine._clear_active_engine = staticmethod(_clear_active_engine_and_continue)
    return _start_append_engine()


if __name__ == "__main__":
    run_append_map_day_batch()
