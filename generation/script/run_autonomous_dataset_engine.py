import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

from ue_dataset_engine.config import build_default_config
from ue_dataset_engine.engine import start_engine
from ue_dataset_engine.source_importer import ensure_local_source_assets


def run(config=None):
    return start_engine(config)


def import_local_assets(config=None):
    return ensure_local_source_assets(config or build_default_config())


def build_demo_config(
    map_paths=None,
    scenes_per_map=2,
    random_seed=7,
    output_dir="./_workspace/OutputDemo",
):
    config = build_default_config()
    if map_paths:
        config.map_candidates = list(map_paths)
    config.scenes_per_map = scenes_per_map
    config.random_seed = random_seed
    config.render.base_output_dir = output_dir
    config.max_render_retries_per_scene = 1
    config.max_scene_generation_attempts = 24
    config.delete_temporary_assets_after_render = False
    return config


def run_demo(
    map_paths=None,
    scenes_per_map=2,
    random_seed=7,
    output_dir="./_workspace/OutputDemo",
):
    config = build_demo_config(
        map_paths=map_paths,
        scenes_per_map=scenes_per_map,
        random_seed=random_seed,
        output_dir=output_dir,
    )
    return run(config)


if __name__ == "__main__":
    run_demo()
