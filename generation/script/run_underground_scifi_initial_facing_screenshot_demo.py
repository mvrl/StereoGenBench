import importlib
import json
import os
import random
import sys
import time
import traceback

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


TARGET_MAP_PATH = "/Game/UndergroundSciFi/Maps/UndergroundSciFi_Demo"
TARGET_MESH_PATH = "/Game/DatasetImported/Characters/Ch13_nonPBR/SK_Ch13_nonPBR"
TARGET_ANIMATION_PATH = "/Game/DatasetImported/Animations/AN_Golf_Bad_Shot"
TARGET_SPAWN_LOCATION_CM = (600.0, 0.0, 100.09772218763828)
REFERENCE_CAMERA_LOCATION_CM = (928.4254660501038, 3.3041319847106934, 324.09577209096994)
REFERENCE_CAMERA_ROTATION_DEG = (-14.910921712168884, 180.0, 3.587889331792129e-07)
REFERENCE_CAMERA_FOCUS_POINT_CM = (600.0001220703125, 3.3041319847106934, 236.64150478532537)
REFERENCE_CAMERA_APERTURE_FSTOP = 8.0
REFERENCE_CAMERA_SENSOR_WIDTH_MM = 23.76
REFERENCE_CAMERA_SENSOR_HEIGHT_MM = 23.76
OUTPUT_DIR = "./_workspace/debug_initial_facing"
BEFORE_PATH = os.path.join(OUTPUT_DIR, "underground_scifi_before.png")
AFTER_PATH = os.path.join(OUTPUT_DIR, "underground_scifi_after.png")
METADATA_PATH = os.path.join(OUTPUT_DIR, "underground_scifi_result.json")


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


def _build_base_config():
    config_module = importlib.import_module("ue_dataset_engine.config")
    config = config_module.build_default_config()
    config.map_candidates = [TARGET_MAP_PATH]
    config.preferred_first_map = TARGET_MAP_PATH
    config.preferred_map_order = [TARGET_MAP_PATH]
    config.random_seed = 76
    config.total_scene_limit = 1
    config.scenes_per_map = 1
    config.round_robin_maps = False

    config.character_mesh_candidates = [TARGET_MESH_PATH]
    config.animation_candidates = [TARGET_ANIMATION_PATH]
    config.spawn.animation_name_allowlist_substrings = ("golf_bad_shot",)
    config.spawn.animation_name_blocklist_substrings = ()
    config.spawn.fixed_spawn_locations_cm = ()
    config.spawn.preferred_spawn_locations_cm = (TARGET_SPAWN_LOCATION_CM,)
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
    config.source_import.enabled = False
    return config


def _destroy_actor(actor):
    if actor is None:
        return
    try:
        unreal.EditorLevelLibrary.destroy_actor(actor)
    except Exception:
        pass


def _capture_camera_screenshot(camera_actor, absolute_path: str) -> bool:
    if camera_actor is None:
        return False

    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    if os.path.exists(absolute_path):
        os.remove(absolute_path)

    editor_subsystem = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    editor_subsystem.set_level_viewport_camera_info(
        camera_actor.get_actor_location(),
        camera_actor.get_actor_rotation(),
    )
    try:
        unreal.AutomationLibrary.finish_loading_before_screenshot()
    except Exception:
        pass

    task = unreal.AutomationLibrary.take_high_res_screenshot(
        1280,
        1280,
        absolute_path,
        camera_actor,
    )

    deadline = time.time() + 45.0
    while time.time() < deadline:
        if os.path.exists(absolute_path):
            return True
        if task is not None:
            try:
                if task.is_task_done() and os.path.exists(absolute_path):
                    return True
            except Exception:
                pass
        time.sleep(0.25)
    return os.path.exists(absolute_path)


def _build_probe_scene(scene_builder_module, asset_utils_module, models_module, config, spawn_jitter_radius_cm: float):
    map_name = asset_utils_module.resolved_map_name(TARGET_MAP_PATH)
    unreal.EditorLoadingAndSavingUtils.load_map(TARGET_MAP_PATH)
    world = scene_builder_module.get_editor_world()
    rng = random.Random(config.random_seed)
    character_set = asset_utils_module.build_character_animation_sets(config)[0]

    map_config = scene_builder_module.build_spawn_config_for_map(
        config,
        map_path=TARGET_MAP_PATH,
        map_name=map_name,
        scene_index=1,
    )
    map_config.spawn.preferred_spawn_jitter_radius_cm = float(spawn_jitter_radius_cm)

    character = scene_builder_module.spawn_character(
        world=world,
        character_set=character_set,
        scene_label="UndergroundSciFi_FacingProbe",
        rng=rng,
        config=map_config,
    )

    camera_location = unreal.Vector(*REFERENCE_CAMERA_LOCATION_CM)
    camera_rotation = unreal.Rotator(
        REFERENCE_CAMERA_ROTATION_DEG[0],
        REFERENCE_CAMERA_ROTATION_DEG[1],
        REFERENCE_CAMERA_ROTATION_DEG[2],
    )
    camera_actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
        unreal.CineCameraActor.static_class(),
        camera_location,
        camera_rotation,
    )
    camera_actor.set_actor_label("UndergroundSciFi_FixedProbe_Cam_00")
    scene_builder_module._configure_cine_camera(
        camera_actor,
        map_config.camera_rig,
        float(config.camera_rig.focal_length_mm),
        float(REFERENCE_CAMERA_APERTURE_FSTOP),
    )

    camera_name = camera_actor.get_actor_label()
    reference_focus_point = unreal.Vector(*REFERENCE_CAMERA_FOCUS_POINT_CM)
    reference_pose = models_module.CameraRigPose(
        frame=0,
        location=camera_location,
        rotation=camera_rotation,
        focus_point=reference_focus_point,
    )
    camera_rig = models_module.SpawnedCameraRig(
        cameras=[camera_actor],
        camera_names=[camera_name],
        adjacent_baselines_cm=[],
        cumulative_offsets_cm=[0.0],
        focal_length_mm=float(config.camera_rig.focal_length_mm),
        aperture_fstop=float(REFERENCE_CAMERA_APERTURE_FSTOP),
        max_aperture_fstop=float(REFERENCE_CAMERA_APERTURE_FSTOP),
        sensor_width_mm=float(REFERENCE_CAMERA_SENSOR_WIDTH_MM),
        sensor_height_mm=float(REFERENCE_CAMERA_SENSOR_HEIGHT_MM),
        base_poses=[reference_pose],
        poses_by_camera={camera_name: [reference_pose]},
        spawn_key="spawn_xp00012_yp00000_zp00002_yawp00000",
        trajectory_key="trajectory_01",
        trajectory_source="fixed_probe",
    )

    return map_config, character, camera_rig


def run_screenshot_demo():
    _reload_dataset_engine_modules()
    asset_utils_module = importlib.import_module("ue_dataset_engine.asset_utils")
    models_module = importlib.import_module("ue_dataset_engine.models")
    scene_builder_module = importlib.import_module("ue_dataset_engine.scene_builder")

    config = _build_base_config()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    last_error = None
    for spawn_jitter_radius_cm in (0.0, 60.0):
        character = None
        camera_rig = None
        should_cleanup = True
        try:
            map_config, character, camera_rig = _build_probe_scene(
                scene_builder_module,
                asset_utils_module,
                models_module,
                config,
                spawn_jitter_radius_cm=spawn_jitter_radius_cm,
            )
            if not camera_rig.cameras:
                raise RuntimeError("No cameras were spawned for the screenshot probe.")

            left_camera_actor = camera_rig.cameras[0]
            before_rotation = character.actor.get_actor_rotation()
            before_alignment = scene_builder_module._camera_frontal_alignment_score(
                character.actor,
                scene_builder_module._compute_focus_point(character.actor),
                scene_builder_module._resolve_initial_camera_reference_location(camera_rig, map_config),
                mesh_component=character.skeletal_mesh_component,
            )

            scene_builder_module.orient_character_toward_initial_camera(
                character=character,
                camera_rig=camera_rig,
                config=map_config,
            )

            after_rotation = character.actor.get_actor_rotation()
            after_alignment = scene_builder_module._camera_frontal_alignment_score(
                character.actor,
                scene_builder_module._compute_focus_point(character.actor),
                scene_builder_module._resolve_initial_camera_reference_location(camera_rig, map_config),
                mesh_component=character.skeletal_mesh_component,
            )
            after_ok = _capture_camera_screenshot(left_camera_actor, AFTER_PATH)

            result = {
                "map_path": TARGET_MAP_PATH,
                "mesh_path": TARGET_MESH_PATH,
                "animation_path": TARGET_ANIMATION_PATH,
                "preferred_spawn_location_cm": {
                    "x": TARGET_SPAWN_LOCATION_CM[0],
                    "y": TARGET_SPAWN_LOCATION_CM[1],
                    "z": TARGET_SPAWN_LOCATION_CM[2],
                },
                "spawn_jitter_radius_cm": spawn_jitter_radius_cm,
                "resolved_spawn_key": getattr(camera_rig, "spawn_key", ""),
                "resolved_trajectory_key": getattr(camera_rig, "trajectory_key", ""),
                "camera_name": getattr(left_camera_actor, "get_actor_label", lambda: "Cam_00")(),
                "before_rotation_deg": {
                    "pitch": float(before_rotation.pitch),
                    "yaw": float(before_rotation.yaw),
                    "roll": float(before_rotation.roll),
                },
                "after_rotation_deg": {
                    "pitch": float(after_rotation.pitch),
                    "yaw": float(after_rotation.yaw),
                    "roll": float(after_rotation.roll),
                },
                "before_alignment": float(before_alignment),
                "after_alignment": float(after_alignment),
                "before_screenshot_path": BEFORE_PATH,
                "after_screenshot_path": AFTER_PATH,
                "before_screenshot_exists": False,
                "after_screenshot_exists": bool(after_ok),
            }
            with open(METADATA_PATH, "w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2)

            unreal.log(
                "[DatasetEngine] Facing screenshot demo completed | "
                f"after_ok={after_ok} | result={METADATA_PATH}"
            )
            should_cleanup = False
            return result
        except Exception as exc:
            last_error = exc
            unreal.log_warning(
                "[DatasetEngine] Facing screenshot demo retry failed | "
                f"spawn_jitter_radius_cm={spawn_jitter_radius_cm} | error={exc}"
            )
            unreal.log_warning(traceback.format_exc())
        finally:
            if should_cleanup:
                if camera_rig is not None:
                    for camera_actor in getattr(camera_rig, "cameras", ()) or ():
                        _destroy_actor(camera_actor)
                if character is not None and getattr(character, "actor", None) is not None:
                    _destroy_actor(character.actor)

    raise RuntimeError(f"Facing screenshot demo failed after retries: {last_error}")


if __name__ == "__main__":
    run_screenshot_demo()
