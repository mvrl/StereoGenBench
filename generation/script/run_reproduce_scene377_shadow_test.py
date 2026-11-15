import json
import os
import sys
from pathlib import Path


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

import unreal

from run_render_process_delete_batch import build_render_process_delete_config
from ue_dataset_engine import scene_builder
from ue_dataset_engine.engine import start_engine
from ue_dataset_engine.models import CameraRigPose, SpawnedCameraRig
from ue_dataset_engine import mrq_utils

if not hasattr(scene_builder, "_scene377_shadow_repro_original_build_camera_rig"):
    scene_builder._scene377_shadow_repro_original_build_camera_rig = scene_builder.build_camera_rig
if not hasattr(scene_builder, "_scene377_shadow_repro_original_get_safe_location"):
    scene_builder._scene377_shadow_repro_original_get_safe_location = scene_builder.get_safe_location
if not hasattr(mrq_utils, "_scene377_shadow_repro_original_scan_existing_output_state"):
    mrq_utils._scene377_shadow_repro_original_scan_existing_output_state = mrq_utils.scan_existing_output_state


SOURCE_SCENE_DIR = Path(
    r"F:\StereoDataset\OutputProduction_v4\Modular_Scifi_Mechanic_Base"
    r"\spawn_xm00014_yp00017_zp00019_yawp00000"
    r"\global_train_f24_aperture5_scene1125_cam09"
    r"\scene_377"
)
SOURCE_RAW_POSE_JSON = SOURCE_SCENE_DIR / "raw_pose_data.json"
SOURCE_TRAJECTORY_JSON = SOURCE_SCENE_DIR / "trajectory.json"
SOURCE_BASELINE_JSON = SOURCE_SCENE_DIR / "baseline.json"

OUTPUT_DIR = os.environ.get(
    "STEREO_REPRO_SCENE377_OUTPUT_DIR",
    "./_workspace/OutputProduction_v4_scene377_shadow_repro_rotfix",
)

MAP_PATH = "/Game/Modular_Scifi_Mechanic_Base/Map/Map"
CHARACTER_MESH_PATH = "/Game/DatasetImported/Characters/Ch33_nonPBR/SK_Ch33_nonPBR"
ANIMATION_PATH = "/Game/DatasetImported/Animations/AN_Dig_And_Plant_Seeds"
SPAWN_LOCATION_CM = (-690.0, 830.0, 949.0)
REPRO_SCENE_INDEX = 377
REPRO_MAP_NAME = "Modular_Scifi_Mechanic_Base"


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return bool(default)
    normalized_value = str(raw_value).strip().lower()
    if normalized_value in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized_value in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return int(default)
    try:
        return int(str(raw_value).strip())
    except Exception:
        return int(default)


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _vector_from_payload(payload: dict) -> object:
    return unreal.Vector(
        float(payload.get("x", 0.0)),
        float(payload.get("y", 0.0)),
        float(payload.get("z", 0.0)),
    )


def _rotator_from_payload(payload: dict) -> object:
    # Unreal's Python Rotator positional argument order is easy to misread
    # across versions.  Use explicit names so replayed JSON keeps the exact
    # roll/pitch/yaw fields from the original scene.
    pitch = float(payload.get("pitch", 0.0))
    yaw = float(payload.get("yaw", 0.0))
    roll = float(payload.get("roll", 0.0))
    try:
        return unreal.Rotator(pitch=pitch, yaw=yaw, roll=roll)
    except Exception:
        rotator = unreal.Rotator()
        rotator.pitch = pitch
        rotator.yaw = yaw
        rotator.roll = roll
        return rotator


def _ordered_camera_records(raw_pose_payload: dict, trajectory_payload: dict):
    cameras_payload = raw_pose_payload.get("cameras") or {}
    if cameras_payload:
        records = []
        for camera_name, camera_payload in cameras_payload.items():
            camera_index = int(camera_payload.get("camera_index", len(records)))
            frames = list(camera_payload.get("frames") or [])
            records.append((camera_index, camera_name, frames))
        return sorted(records, key=lambda item: item[0])

    camera_order = trajectory_payload.get("camera_order") or []
    frame_entries = trajectory_payload.get("frames") or []
    records_by_index = {}
    for order_entry in camera_order:
        camera_index = int(order_entry.get("camera_index", len(records_by_index)))
        records_by_index[camera_index] = (str(order_entry.get("camera_name", "")), [])

    for frame_entry in frame_entries:
        frame_number = int(frame_entry.get("frame", 0))
        for camera_pose in frame_entry.get("camera_poses") or []:
            camera_index = int(camera_pose.get("camera_index", 0))
            camera_name, frames = records_by_index.setdefault(
                camera_index,
                (str(camera_pose.get("camera_name", f"Camera_{camera_index:02d}")), []),
            )
            frames.append(
                {
                    "frame": frame_number,
                    "location_cm": camera_pose.get("translation_cm") or {},
                    "rotation_deg": camera_pose.get("rotation_deg") or {},
                    "focus_point_cm": {},
                }
            )
            records_by_index[camera_index] = (camera_name, frames)

    return [
        (camera_index, camera_name, frames)
        for camera_index, (camera_name, frames) in sorted(records_by_index.items())
    ]


def _pose_from_frame(frame_payload: dict, fallback_focus_point) -> CameraRigPose:
    location = _vector_from_payload(frame_payload.get("location_cm") or {})
    rotation = _rotator_from_payload(frame_payload.get("rotation_deg") or {})
    focus_payload = frame_payload.get("focus_point_cm") or {}
    focus_point = _vector_from_payload(focus_payload) if focus_payload else fallback_focus_point
    return CameraRigPose(
        frame=int(frame_payload.get("frame", 0)),
        location=location,
        rotation=rotation,
        focus_point=focus_point,
    )


def _make_replayed_camera_rig_builder(raw_pose_payload: dict, trajectory_payload: dict, baseline_payload: dict):
    ordered_records = _ordered_camera_records(raw_pose_payload, trajectory_payload)
    adjacent_baselines_cm = [
        float(value)
        for value in (
            baseline_payload.get("adjacent_baselines_cm")
            or raw_pose_payload.get("adjacent_baselines_cm")
            or []
        )
    ]
    cumulative_offsets_cm = [
        float(value)
        for value in (
            raw_pose_payload.get("cumulative_offsets_cm")
            or [0.0]
        )
    ]
    intrinsics = baseline_payload.get("camera_intrinsics") or raw_pose_payload.get("camera_intrinsics") or {}
    focal_length_mm = float(intrinsics.get("focal_length_mm", 72.0))
    aperture_fstop = float(intrinsics.get("aperture_fstop", 8.0))
    max_aperture_fstop = float(intrinsics.get("max_aperture_fstop", 1.3))
    sensor_width_mm = float(intrinsics.get("sensor_width_mm", 23.76))
    sensor_height_mm = float(intrinsics.get("sensor_height_mm", 23.76))
    original_spawn_key = str(raw_pose_payload.get("spawn_key") or "spawn_xm00014_yp00017_zp00019_yawp00000")
    original_trajectory_key = str(
        raw_pose_payload.get("trajectory_key")
        or trajectory_payload.get("trajectory_key")
        or "global::train/f24_aperture5/scene1125::cam09"
    )

    def _build_replayed_camera_rig(
        world,
        character,
        scene_label,
        rng,
        config,
        excluded_trajectory_keys=None,
        existing_trajectory_pose_sets=None,
        prefer_live_generation=False,
        map_path="",
        map_name="",
    ) -> SpawnedCameraRig:
        rig_cfg = config.camera_rig
        fallback_focus_point = scene_builder._compute_focus_point(character.actor)
        cameras = []
        camera_names = []
        poses_by_camera = {}
        base_poses = []

        try:
            for camera_index, _source_camera_name, frames in ordered_records[: int(rig_cfg.camera_count)]:
                camera_name = str(_source_camera_name or "").strip() or f"{scene_label}_Cam_{int(camera_index):02d}"
                camera_poses = [
                    _pose_from_frame(frame_payload, fallback_focus_point)
                    for frame_payload in frames
                ]
                if not camera_poses:
                    raise RuntimeError(f"No replay poses found for camera index {camera_index}")

                camera_actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
                    unreal.CineCameraActor.static_class(),
                    camera_poses[0].location,
                    camera_poses[0].rotation,
                )
                camera_actor.set_actor_label(camera_name)
                scene_builder._configure_cine_camera(
                    camera_actor,
                    rig_cfg,
                    focal_length_mm,
                    aperture_fstop,
                )
                cameras.append(camera_actor)
                camera_names.append(camera_name)
                poses_by_camera[camera_name] = camera_poses
                if int(camera_index) == 0:
                    base_poses = list(camera_poses)
        except Exception:
            for camera_actor in cameras:
                try:
                    unreal.EditorLevelLibrary.destroy_actor(camera_actor)
                except Exception:
                    pass
            raise

        if not base_poses and poses_by_camera:
            base_poses = list(next(iter(poses_by_camera.values())))

        return SpawnedCameraRig(
            cameras=cameras,
            camera_names=camera_names,
            adjacent_baselines_cm=adjacent_baselines_cm,
            cumulative_offsets_cm=cumulative_offsets_cm,
            focal_length_mm=focal_length_mm,
            aperture_fstop=aperture_fstop,
            max_aperture_fstop=max_aperture_fstop,
            sensor_width_mm=sensor_width_mm,
            sensor_height_mm=sensor_height_mm,
            base_poses=base_poses,
            poses_by_camera=poses_by_camera,
            trajectory_comparison_poses=scene_builder._trajectory_comparison_poses_from_camera_poses(base_poses),
            spawn_key=original_spawn_key,
            trajectory_key=original_trajectory_key,
            trajectory_source="replay_scene_377",
        )

    return _build_replayed_camera_rig, sensor_width_mm, sensor_height_mm


def _scene377_shadow_repro_build_camera_rig(*args, **kwargs):
    config = kwargs.get("config")
    if config is None and len(args) >= 5:
        config = args[4]

    if bool(getattr(config, "_scene377_shadow_repro_enabled", False)):
        replay_builder = getattr(scene_builder, "_scene377_shadow_repro_builder", None)
        if replay_builder is None:
            raise RuntimeError("Scene 377 shadow repro builder was not installed.")
        return replay_builder(*args, **kwargs)

    original_builder = scene_builder._scene377_shadow_repro_original_build_camera_rig
    return original_builder(*args, **kwargs)


_scene377_shadow_repro_build_camera_rig._scene377_shadow_repro_wrapper = True


def _scene377_shadow_repro_get_safe_location(*args, **kwargs):
    config = kwargs.get("config")
    if config is None and len(args) >= 3:
        config = args[2]

    if bool(getattr(config, "_scene377_shadow_repro_enabled", False)):
        return unreal.Vector(
            float(SPAWN_LOCATION_CM[0]),
            float(SPAWN_LOCATION_CM[1]),
            float(SPAWN_LOCATION_CM[2]),
        )

    original_get_safe_location = scene_builder._scene377_shadow_repro_original_get_safe_location
    return original_get_safe_location(*args, **kwargs)


_scene377_shadow_repro_get_safe_location._scene377_shadow_repro_wrapper = True


def _scene377_shadow_repro_scan_existing_output_state(*args, **kwargs):
    config = None
    if len(args) >= 2:
        config = args[1]
    if config is None:
        config = kwargs.get("config")

    if bool(getattr(config, "_scene377_shadow_repro_enabled", False)):
        return {
            "candidate_roots": [str(args[0]) if args else OUTPUT_DIR],
            "max_scene_index": REPRO_SCENE_INDEX - 1,
            "next_scene_index": REPRO_SCENE_INDEX,
            "scene_count": 0,
            "scene_counts_by_map": {REPRO_MAP_NAME: 0},
        }

    original_scan = mrq_utils._scene377_shadow_repro_original_scan_existing_output_state
    return original_scan(*args, **kwargs)


_scene377_shadow_repro_scan_existing_output_state._scene377_shadow_repro_wrapper = True


def _install_scene377_replay_builder(replay_builder) -> None:
    scene_builder._scene377_shadow_repro_builder = replay_builder
    if not bool(getattr(scene_builder.build_camera_rig, "_scene377_shadow_repro_wrapper", False)):
        scene_builder.build_camera_rig = _scene377_shadow_repro_build_camera_rig
    if not bool(getattr(scene_builder.get_safe_location, "_scene377_shadow_repro_wrapper", False)):
        scene_builder.get_safe_location = _scene377_shadow_repro_get_safe_location
    if not bool(getattr(mrq_utils.scan_existing_output_state, "_scene377_shadow_repro_wrapper", False)):
        mrq_utils.scan_existing_output_state = _scene377_shadow_repro_scan_existing_output_state


def build_config():
    raw_pose_payload = _load_json(SOURCE_RAW_POSE_JSON)
    trajectory_payload = _load_json(SOURCE_TRAJECTORY_JSON)
    baseline_payload = _load_json(SOURCE_BASELINE_JSON)
    replay_builder, sensor_width_mm, sensor_height_mm = _make_replayed_camera_rig_builder(
        raw_pose_payload,
        trajectory_payload,
        baseline_payload,
    )

    _install_scene377_replay_builder(replay_builder)
    _log_first_replayed_pose(raw_pose_payload)

    config = build_render_process_delete_config(
        map_paths=[MAP_PATH],
        total_scenes=1,
        scenes_per_map=1,
        random_seed=377,
        output_dir=OUTPUT_DIR,
        host_python_executable=os.environ.get("STEREO_HOST_PYTHON_EXECUTABLE", "python"),
        rgb_crf=int(os.environ.get("STEREO_RGB_CRF", "18")),
        camera_count=6,
    )
    config._scene377_shadow_repro_enabled = True

    config.total_scene_limit = 1
    config.scenes_per_map = 1
    config.map_scene_quotas = [1]
    config.round_robin_maps = False
    config.max_scene_generation_attempts = 1
    config.max_render_retries_per_scene = 1
    config.skip_scene_on_max_render_retries = True
    config.source_import.enabled = False
    config.render.resume_scene_index_from_existing_output = False
    config.render.overwrite_existing_output = True
    config.render.apply_shadow_stability_cvars = _env_bool("STEREO_APPLY_SHADOW_STABILITY_CVARS", True)
    config.render.engine_warm_up_count = max(0, _env_int("STEREO_RENDER_ENGINE_WARM_UP_COUNT", 0))
    config.render.render_warm_up_count = max(0, _env_int("STEREO_RENDER_WARM_UP_COUNT", 0))
    config.render.use_camera_cut_for_warm_up = _env_bool("STEREO_RENDER_USE_CAMERA_CUT_FOR_WARM_UP", False)

    config.character_mesh_candidates = [CHARACTER_MESH_PATH]
    config.character_mesh_excluded_paths = []
    config.animation_candidates = [ANIMATION_PATH]
    config.character_discovery_roots = []
    config.animation_discovery_roots = []

    config.camera_rig.camera_count = 6
    config.camera_rig.sensor_width_mm = sensor_width_mm
    config.camera_rig.sensor_height_mm = sensor_height_mm
    config.camera_rig.render_multiple_trajectories_per_spawn = False

    config.spawn.fixed_spawn_locations_cm = (SPAWN_LOCATION_CM,)
    config.spawn.cycle_fixed_spawn_locations_per_scene = False
    config.spawn.respect_fixed_spawn_location_z = True
    config.spawn.trust_fixed_spawn_ground_height = True
    config.spawn.reject_actor_ground_snap_without_mesh_support = False
    config.spawn.max_spawn_attempts = 1
    config.spawn.max_character_setup_attempts = 1
    config.spawn.hard_lock_character_actor_and_mesh_rotation_zero = True
    config.spawn.auto_correct_mesh_component_rotation = False
    config.spawn.align_character_to_initial_camera_after_rig = False
    config.spawn.align_character_to_camera_trajectory_after_rig = False
    config.spawn.validate_grounded_reachable_spawn_location = False
    config.spawn.character_ground_offset_cm = 0.0
    # This repro intentionally replays an already-produced scene exactly.  Do
    # not let current production spawn validators reject the old fixed Z before
    # we can compare the shadow output.
    config.spawn.validate_ground_contact = False
    config.spawn.reject_initial_floor_trace_failure = False
    config.spawn.ground_contact_clearance_cm = -1.0
    config.spawn.max_ground_hover_cm = 2.0
    config.spawn.max_support_foot_hover_cm = 2.0
    config.spawn.use_canonical_foot_contact_bottom = True
    config.spawn.skip_mesh_bounds_ground_alignment_when_foot_contacts_available = True
    config.spawn.animation_name_allowlist_substrings = ("an_dig_and_plant_seeds",)
    config.spawn.animation_name_blocklist_substrings = ()

    return config


def _log_first_replayed_pose(raw_pose_payload: dict) -> None:
    try:
        cameras_payload = raw_pose_payload.get("cameras") or {}
        first_camera_name = next(iter(cameras_payload.keys()))
        first_frame = list(cameras_payload[first_camera_name].get("frames") or [])[0]
        source_rotation = first_frame.get("rotation_deg") or {}
        parsed_rotation = _rotator_from_payload(source_rotation)
        unreal.log(
            "[DatasetEngine] Scene 377 replay first camera pose | "
            f"camera={first_camera_name} | "
            f"source_rot=(roll={float(source_rotation.get('roll', 0.0)):.6f}, "
            f"pitch={float(source_rotation.get('pitch', 0.0)):.6f}, "
            f"yaw={float(source_rotation.get('yaw', 0.0)):.6f}) | "
            f"parsed_rot=(roll={float(parsed_rotation.roll):.6f}, "
            f"pitch={float(parsed_rotation.pitch):.6f}, "
            f"yaw={float(parsed_rotation.yaw):.6f})"
        )
    except Exception as exc:
        unreal.log_warning(f"[DatasetEngine] Failed to log scene 377 replay first pose: {exc}")


def run_scene377_shadow_repro():
    config = build_config()
    unreal.log(
        "[DatasetEngine] Running scene_377 shadow repro | "
        f"output={OUTPUT_DIR} | "
        f"shadow_stability_cvars={config.render.apply_shadow_stability_cvars} | "
        f"engine_warm_up={config.render.engine_warm_up_count} | "
        f"render_warm_up={config.render.render_warm_up_count}"
    )
    return start_engine(config)


def run():
    return run_scene377_shadow_repro()


if __name__ == "__main__":
    run_scene377_shadow_repro()
