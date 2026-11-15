import importlib
import json
import os
import sys
from datetime import datetime, timezone

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

WHITELIST_OUTPUT_PATH = os.path.join(SCRIPT_DIR, "ue_dataset_engine", "loop_animation_whitelist.json")
SCAN_SPAWN_LOCATION = unreal.Vector(0.0, 0.0, 500.0)
SCAN_SPAWN_ROTATION = unreal.Rotator(0.0, 0.0, 0.0)


def _reload_dataset_engine_modules():
    module_names = (
        "ue_dataset_engine.models",
        "ue_dataset_engine.config",
        "ue_dataset_engine.asset_utils",
        "ue_dataset_engine.scene_builder",
    )

    for module_name in module_names:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
        else:
            importlib.import_module(module_name)


def _spawn_scan_actor(world, scene_builder_module, skeletal_mesh):
    actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
        unreal.SkeletalMeshActor,
        SCAN_SPAWN_LOCATION,
        SCAN_SPAWN_ROTATION,
    )
    mesh_component = scene_builder_module._resolve_skeletal_mesh_component(actor)
    if mesh_component is None:
        raise RuntimeError("[DatasetEngine] Failed to resolve skeletal mesh component for loop whitelist scan actor.")
    scene_builder_module._configure_spawned_mesh_component(mesh_component, skeletal_mesh)
    try:
        actor.set_actor_rotation(unreal.Rotator(0.0, 0.0, 0.0), False)
    except Exception:
        pass
    return actor, mesh_component


def _destroy_actor(actor):
    if actor is None:
        return
    try:
        unreal.EditorLevelLibrary.destroy_actor(actor)
    except Exception:
        pass


def build_animation_loop_whitelist():
    _reload_dataset_engine_modules()
    config_module = importlib.import_module("ue_dataset_engine.config")
    asset_utils_module = importlib.import_module("ue_dataset_engine.asset_utils")
    scene_builder_module = importlib.import_module("ue_dataset_engine.scene_builder")

    config = config_module.build_default_config()
    config.spawn.allow_looping_seamless_animations = True
    config.spawn.require_loop_whitelist_membership = False
    config.spawn.loop_animation_whitelist_paths = ()

    world = scene_builder_module.get_editor_world()
    character_sets = asset_utils_module.build_character_animation_sets(config)

    whitelist_paths = []
    whitelist_records = []
    seen_paths = set()
    blocked_loop_name_tokens = tuple(
        str(token).strip().lower()
        for token in getattr(config.spawn, "loop_animation_name_blocklist_substrings", ()) or ()
        if str(token).strip()
    )

    for character_set in character_sets:
        actor = None
        try:
            actor, mesh_component = _spawn_scan_actor(world, scene_builder_module, character_set.skeletal_mesh)
            for animation_asset in character_set.animation_assets:
                animation_path = asset_utils_module.normalize_asset_path(animation_asset.get_path_name())
                animation_name = asset_utils_module.asset_leaf_name(animation_path)
                normalized_animation_name = animation_name.lower()
                if blocked_loop_name_tokens and any(
                    token in normalized_animation_name for token in blocked_loop_name_tokens
                ):
                    continue
                animation_length_seconds = scene_builder_module._get_animation_play_length_seconds(animation_asset, config)
                is_loopable = scene_builder_module._is_animation_loop_seamless(
                    actor=actor,
                    mesh_component=mesh_component,
                    animation_asset=animation_asset,
                    animation_play_length_seconds=animation_length_seconds,
                    config=config,
                )
                if not is_loopable or animation_path in seen_paths:
                    continue
                seen_paths.add(animation_path)
                whitelist_paths.append(animation_path)
                whitelist_records.append(
                    {
                        "animation_path": animation_path,
                        "animation_name": animation_name,
                        "skeletal_mesh_path": character_set.skeletal_mesh_path,
                        "animation_play_length_seconds": animation_length_seconds,
                    }
                )
        finally:
            _destroy_actor(actor)

    whitelist_paths.sort()
    whitelist_records.sort(key=lambda item: item["animation_path"])

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "animation_count": len(whitelist_paths),
        "animation_paths": whitelist_paths,
        "records": whitelist_records,
    }

    os.makedirs(os.path.dirname(WHITELIST_OUTPUT_PATH), exist_ok=True)
    with open(WHITELIST_OUTPUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    unreal.log(
        "[DatasetEngine] Loop whitelist scan completed | "
        f"animation_count={len(whitelist_paths)} | output={WHITELIST_OUTPUT_PATH}"
    )
    for animation_path in whitelist_paths:
        unreal.log(f"[DatasetEngine] Loop whitelist animation: {animation_path}")

    return payload


def run_build_animation_loop_whitelist():
    return build_animation_loop_whitelist()


if __name__ == "__main__":
    run_build_animation_loop_whitelist()
