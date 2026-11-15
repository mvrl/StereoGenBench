import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

from ue_dataset_engine.config import build_default_config
from ue_dataset_engine.engine import start_engine


TARGET_MAP_PATH = "/Game/UndergroundSciFi/Maps/UndergroundSciFi_Demo"
TARGET_MESH_PATH = "/Game/DatasetImported/Characters/Ch13_nonPBR/SK_Ch13_nonPBR"
TARGET_ANIMATION_PATH = "/Game/DatasetImported/Animations/AN_Golf_Bad_Shot"
TARGET_SPAWN_LOCATION_CM = (600.0, 0.0, 100.09772218763828)
OUTPUT_DIR = "./_workspace/OutputDemoFacing"


def build_demo_config():
    config = build_default_config()
    config.map_candidates = [TARGET_MAP_PATH]
    config.preferred_first_map = TARGET_MAP_PATH
    config.preferred_map_order = [TARGET_MAP_PATH]
    config.total_scene_limit = 1
    config.scenes_per_map = 1
    config.round_robin_maps = False
    config.random_seed = 76

    config.character_mesh_candidates = [TARGET_MESH_PATH]
    config.animation_candidates = [TARGET_ANIMATION_PATH]
    config.spawn.animation_name_allowlist_substrings = ("golf_bad_shot",)
    config.spawn.animation_name_blocklist_substrings = ()
    config.spawn.fixed_spawn_locations_cm = ()
    config.spawn.preferred_spawn_locations_cm = (TARGET_SPAWN_LOCATION_CM,)
    config.spawn.preferred_spawn_jitter_radius_cm = 60.0
    config.spawn.preferred_spawn_attempts_per_location = 16
    config.spawn.preferred_spawn_max_ground_delta_cm = 30.0
    config.spawn.respect_fixed_spawn_location_z = False
    config.spawn.trust_fixed_spawn_ground_height = False
    config.spawn.align_character_to_initial_camera_after_rig = True

    config.camera_rig.focal_length_mm = 44.9
    config.camera_rig.focal_length_min_mm = 44.9
    config.camera_rig.focal_length_max_mm = 44.9
    config.camera_rig.enable_spawn_point_trajectory_bank = False
    config.camera_rig.trajectory_bank_reuse_limit_per_build = 0

    config.render.base_output_dir = OUTPUT_DIR
    config.render.resume_scene_index_from_existing_output = False
    config.render.overwrite_existing_output = True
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

    config.max_scene_generation_attempts = 16
    config.max_render_retries_per_scene = 1
    config.source_import.enabled = False
    return config


def run_demo():
    return start_engine(build_demo_config())


if __name__ == "__main__":
    run_demo()
