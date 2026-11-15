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
    payload = {
        "character_set_count": len(character_sets),
        "character_mesh_paths": [character_set.skeletal_mesh_path for character_set in character_sets],
        "skeleton_paths": sorted({character_set.skeleton_path for character_set in character_sets}),
        "source_import_enabled": bool(config.source_import.enabled),
        "imported_character_mesh_count": len(imported_source_assets.character_mesh_paths),
    }

    print(json.dumps(payload, indent=2))
    unreal.log("[DatasetEngine] Character pool inspection complete.")


if __name__ == "__main__":
    main()
