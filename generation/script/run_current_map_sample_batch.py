import importlib
import importlib.util
import os
import sys

import unreal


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

TOTAL_SCENES = 4
SCENES_PER_MAP = TOTAL_SCENES
RANDOM_SEED = None
OUTPUT_DIR = "./_workspace/OutputSamples"
HOST_PYTHON_EXECUTABLE = "python"
RGB_CRF = 18
CAMERA_COUNT = 6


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


def _current_editor_map_path() -> str:
    editor_subsystem = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    editor_world = editor_subsystem.get_editor_world()
    if editor_world is None:
        raise RuntimeError("[DatasetEngine] No editor world is currently loaded.")

    map_path = str(editor_world.get_path_name())
    if "." in map_path:
        map_path = map_path.split(".", 1)[0]
    return map_path


def build_current_map_sample_config():
    _reload_dataset_engine_modules()
    batch_module = _load_local_batch_module()
    map_path = _current_editor_map_path()
    config = batch_module.build_render_process_delete_config(
        map_paths=[map_path],
        total_scenes=TOTAL_SCENES,
        scenes_per_map=SCENES_PER_MAP,
        random_seed=RANDOM_SEED,
        output_dir=OUTPUT_DIR,
        host_python_executable=HOST_PYTHON_EXECUTABLE,
        rgb_crf=RGB_CRF,
        camera_count=CAMERA_COUNT,
    )

    config.round_robin_maps = False
    config.source_import.enabled = False
    config.render.resume_scene_index_from_existing_output = True
    config.render.overwrite_existing_output = False

    # Lighter MRQ settings for quick sample generation while keeping the output structure intact.
    config.render.engine_warm_up_count = 16
    config.render.render_warm_up_count = 8
    config.render.cinematic_quality_settings = False
    config.render.disable_hlods = False
    config.render.use_lod_zero = False
    config.render.use_high_quality_shadows = False
    config.render.flush_grass_streaming = False
    config.render.flush_streaming_managers = False
    config.render.override_view_distance_scale = False
    config.render.override_virtual_texture_feedback_factor = False
    config.render.texture_streaming_method = ""
    config.max_scene_generation_attempts = 80
    config.max_render_retries_per_scene = 4
    config.spawn.max_character_setup_attempts = 16
    config.spawn.nav_search_radius_cm = 5000.0
    config.spawn.seed_bbox_grid_divisions = 7
    config.spawn.max_initial_ground_alignment_cm = 260.0
    config.spawn.max_ground_penetration_cm = 4.0
    config.spawn.max_ground_hover_cm = 8.0
    config.spawn.max_support_foot_penetration_cm = 4.0
    config.spawn.max_support_foot_hover_cm = 6.0
    config.camera_rig.max_rig_generation_attempts = 40
    config.camera_rig.subject_framing_margin_ratio = 0.03
    config.camera_rig.subject_framing_bottom_margin_ratio = 0.0
    config.camera_rig.max_translation_per_frame_cm = 16.0
    config.camera_rig.max_yaw_delta_per_frame_deg = 3.5
    config.camera_rig.max_pitch_delta_per_frame_deg = 2.0

    return config


def run_current_map_sample_batch():
    config = build_current_map_sample_config()
    engine_module = importlib.import_module("ue_dataset_engine.engine")
    return engine_module.start_engine(config)


if __name__ == "__main__":
    run_current_map_sample_batch()
