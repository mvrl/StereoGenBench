import importlib
import json
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)


def _reload_modules():
    module_names = (
        "ue_dataset_engine.models",
        "ue_dataset_engine.config",
        "ue_dataset_engine.asset_utils",
        "ue_dataset_engine.source_importer",
        "ue_dataset_engine.engine",
        "run_production_batch",
    )
    for module_name in module_names:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
        else:
            importlib.import_module(module_name)


def main():
    _reload_modules()
    run_production_batch = importlib.import_module("run_production_batch")
    source_importer = importlib.import_module("ue_dataset_engine.source_importer")
    asset_utils = importlib.import_module("ue_dataset_engine.asset_utils")
    scene_builder = importlib.import_module("ue_dataset_engine.scene_builder")

    config = run_production_batch.build_production_config()
    imported_source_assets = source_importer.ensure_local_source_assets(config)

    def _extend_unique(values, additions):
        seen = set(values)
        for item in additions:
            if item not in seen:
                values.append(item)
                seen.add(item)

    _extend_unique(config.character_mesh_candidates, imported_source_assets.character_mesh_paths)
    _extend_unique(config.animation_candidates, imported_source_assets.animation_paths)

    character_sets = asset_utils.build_character_animation_sets(config)
    all_animation_paths = []
    seen_animation_paths = set()
    for character_set in character_sets:
        for animation_path in character_set.animation_paths:
            if animation_path in seen_animation_paths:
                continue
            seen_animation_paths.add(animation_path)
            all_animation_paths.append(animation_path)

    filtered_animation_assets = []
    if character_sets:
        filtered_animation_assets = scene_builder._filter_animation_candidates_for_config(
            character_sets[0].animation_assets,
            config,
        )

    payload = {
        "character_set_count": len(character_sets),
        "unique_animation_count": len(all_animation_paths),
        "animations_per_character_set": (
            len(character_sets[0].animation_paths) if character_sets else 0
        ),
        "filtered_animation_count": len(filtered_animation_assets),
        "filtered_animation_paths": [
            asset_utils.normalize_asset_path(animation_asset.get_path_name())
            for animation_asset in filtered_animation_assets
        ],
        "animation_paths": all_animation_paths,
        "source_import_enabled": bool(config.source_import.enabled),
        "imported_animation_count": len(imported_source_assets.animation_paths),
    }

    print(json.dumps(payload, indent=2))
    unreal.log("[DatasetEngine] Animation pool inspection complete.")


if __name__ == "__main__":
    main()
