import importlib
import json
import os
import re
import sys
from pathlib import Path

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

MANIFEST_PATH = os.path.join(SCRIPT_DIR, "import_new_actions_manifest_20260330.json")
PROJECT_ANIMATION_ROOT = "/Game/DatasetImported/Animations"
PROJECT_ANIMATION_CONTENT_DIR = Path(r"./StereoDataset/Content/DatasetImported/Animations")
SOURCE_ACTIONS_DIR = Path(r"./external_assets/actions")


def _reload_dataset_engine_modules():
    module_names = (
        "ue_dataset_engine.models",
        "ue_dataset_engine.config",
        "ue_dataset_engine.asset_utils",
        "ue_dataset_engine.source_importer",
    )

    for module_name in module_names:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
        else:
            importlib.import_module(module_name)


def _sanitize_identifier(raw_value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", raw_value).strip("_")


def _discover_new_action_candidates():
    imported_asset_names = {
        path.stem
        for path in PROJECT_ANIMATION_CONTENT_DIR.glob("*.uasset")
    }

    records = []
    for source_path in sorted(SOURCE_ACTIONS_DIR.glob("*.fbx")):
        asset_name = f"AN_{_sanitize_identifier(source_path.stem)}"
        if asset_name in imported_asset_names:
            continue
        records.append(
            {
                "source_fbx": str(source_path),
                "asset_name": asset_name,
                "asset_path": f"{PROJECT_ANIMATION_ROOT}/{asset_name}",
            }
        )
    return records


def main():
    _reload_dataset_engine_modules()

    config_module = importlib.import_module("ue_dataset_engine.config")
    source_importer_module = importlib.import_module("ue_dataset_engine.source_importer")

    new_action_candidates = _discover_new_action_candidates()

    config = config_module.build_default_config()
    config.source_import.enabled = True
    config.source_import.replace_existing_assets = False

    result = source_importer_module.ensure_local_source_assets(config)

    imported_now = []
    still_missing = []
    for record in new_action_candidates:
        if unreal.EditorAssetLibrary.does_asset_exist(record["asset_path"]):
            imported_now.append(record)
        else:
            still_missing.append(record)

    payload = {
        "source_actions_dir": str(SOURCE_ACTIONS_DIR),
        "new_action_candidate_count": len(new_action_candidates),
        "new_action_candidates": new_action_candidates,
        "imported_now_count": len(imported_now),
        "imported_now": imported_now,
        "still_missing_count": len(still_missing),
        "still_missing": still_missing,
        "source_import_result": {
            "character_mesh_paths": list(result.character_mesh_paths),
            "animation_paths": list(result.animation_paths),
            "shared_skeleton_path": str(result.shared_skeleton_path),
        },
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    unreal.log(
        "[DatasetEngine] Imported new action manifest written to "
        f"{MANIFEST_PATH} | imported_now={len(imported_now)} | still_missing={len(still_missing)}"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
