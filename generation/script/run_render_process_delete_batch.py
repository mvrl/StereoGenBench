import math
import os
import sys
from pathlib import Path


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

from ue_dataset_engine.config import (
    DEFAULT_MAP_CANDIDATES,
    build_default_config,
    is_auto_excluded_map_name,
    is_auto_excluded_map_path,
)
from ue_dataset_engine.engine import start_engine

DEFAULT_EXCLUDED_MAP_NAMES = {
    "Showroom",
}
DEFAULT_INCLUDED_MAP_KEYWORDS = (
    "demo",
    "demonstration",
)
DEFAULT_INCLUDED_MAP_PATHS = set(DEFAULT_MAP_CANDIDATES)


def build_render_process_delete_config(
    map_paths=None,
    total_scenes=100,
    scenes_per_map=20,
    random_seed=None,
    output_dir="./_workspace/Output",
    host_python_executable="python",
    rgb_crf=18,
    camera_count=6,
):
    config = build_default_config()
    if map_paths:
        config.map_candidates = list(map_paths)
    else:
        config.map_candidates = discover_project_map_paths()

    map_count = max(1, len(config.map_candidates))
    per_map_cap = max(1, int(scenes_per_map))
    scene_quotas = distribute_scene_quotas(
        map_count=map_count,
        total_scenes=int(total_scenes),
        max_scenes_per_map=per_map_cap,
    )
    config.total_scene_limit = int(sum(scene_quotas))
    config.scenes_per_map = per_map_cap
    config.map_scene_quotas = scene_quotas
    config.round_robin_maps = False
    config.random_seed = random_seed

    config.camera_rig.camera_count = int(camera_count)

    config.render.base_output_dir = output_dir
    config.render.scene_folder_zero_pad = 3
    config.render.write_rgb_png = True
    config.render.engine_warm_up_count = 64
    config.render.render_warm_up_count = 32
    config.render.use_camera_cut_for_warm_up = True
    config.render.override_view_distance_scale = True
    config.render.view_distance_scale = 4
    config.render.override_virtual_texture_feedback_factor = True
    config.render.virtual_texture_feedback_factor = 16

    config.postprocess.enabled = True
    config.postprocess.enable_render_postprocess_pipeline = True
    config.postprocess.enable_cross_scene_postprocess_pipeline = True
    config.postprocess.max_background_scene_postprocesses = 1
    config.postprocess.keep_rendered_source_sequences_until_scene_finalize = True
    config.postprocess.host_python_executable = host_python_executable
    config.postprocess.rgb_crf = rgb_crf
    config.postprocess.depth_archive_format = "ffv1_mkv"
    config.postprocess.depth_roundtrip_validation_mode = "sample"
    config.postprocess.depth_roundtrip_validation_sample_count = 3
    config.postprocess.stereo_camera_indices = (0, 1)
    config.spawn.ground_contact_clearance_cm = -2.0
    config.skip_scene_on_max_render_retries = True

    return config


def run_render_process_delete_batch(
    map_paths=None,
    total_scenes=100,
    scenes_per_map=20,
    random_seed=None,
    output_dir="./_workspace/Output",
    host_python_executable="python",
    rgb_crf=18,
    camera_count=6,
):
    config = build_render_process_delete_config(
        map_paths=map_paths,
        total_scenes=total_scenes,
        scenes_per_map=scenes_per_map,
        random_seed=random_seed,
        output_dir=output_dir,
        host_python_executable=host_python_executable,
        rgb_crf=rgb_crf,
        camera_count=camera_count,
    )
    return start_engine(config)


def discover_project_map_paths():
    project_content_root = Path(SCRIPT_DIR).parent / "StereoDataset" / "Content"
    if not project_content_root.is_dir():
        raise RuntimeError(f"Project Content directory does not exist: {project_content_root}")

    map_paths = []
    for umap_path in sorted(project_content_root.rglob("*.umap")):
        if umap_path.stem in DEFAULT_EXCLUDED_MAP_NAMES:
            continue
        if is_auto_excluded_map_name(umap_path.stem):
            continue
        relative_path = umap_path.relative_to(project_content_root).with_suffix("")
        map_path = "/Game/" + str(relative_path).replace("\\", "/")
        if is_auto_excluded_map_path(map_path):
            continue
        if map_path not in DEFAULT_INCLUDED_MAP_PATHS and not _is_demo_map_name(umap_path.stem):
            continue
        map_paths.append(map_path)

    if not map_paths:
        raise RuntimeError(f"No .umap files were found under: {project_content_root}")
    return map_paths


def _is_demo_map_name(map_stem: str) -> bool:
    normalized_name = str(map_stem).lower()
    return any(keyword in normalized_name for keyword in DEFAULT_INCLUDED_MAP_KEYWORDS)


def distribute_scene_quotas(map_count: int, total_scenes: int, max_scenes_per_map: int):
    if map_count <= 0:
        return []

    per_map_cap = max(1, int(max_scenes_per_map))
    requested_total = max(0, int(total_scenes))
    maximum_total = map_count * per_map_cap
    clamped_total = min(requested_total, maximum_total)

    full_rounds = min(per_map_cap, clamped_total // map_count)
    quotas = [full_rounds for _ in range(map_count)]
    remaining = clamped_total - (full_rounds * map_count)

    for map_index in range(map_count):
        if remaining <= 0:
            break
        if quotas[map_index] < per_map_cap:
            quotas[map_index] += 1
            remaining -= 1

    return quotas


if __name__ == "__main__":
    run_render_process_delete_batch()
