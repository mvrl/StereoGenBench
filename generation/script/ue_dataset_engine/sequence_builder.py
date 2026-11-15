import math
from typing import Dict, List, Optional

import unreal

from ue_dataset_engine.asset_utils import asset_leaf_name, ensure_asset_directory, normalize_asset_path, sanitize_identifier
from ue_dataset_engine.config import EngineConfig
from ue_dataset_engine.models import BuiltSequenceSet, CameraRigPose, SpawnedCameraRig, SpawnedCharacter


def animate_sequence(
    map_path: str,
    map_name: str,
    scene_index: int,
    scene_label: str,
    character: SpawnedCharacter,
    camera_rig: SpawnedCameraRig,
    config: EngineConfig,
    attempt_suffix: Optional[str] = None,
) -> BuiltSequenceSet:
    package_path = f"{config.sequence_package_root}/{sanitize_identifier(map_name)}"
    ensure_asset_directory(package_path)

    base_asset_name = f"LS_{sanitize_identifier(map_name)}_scene_{scene_index:03d}"
    if attempt_suffix:
        base_asset_name = f"{base_asset_name}_{sanitize_identifier(attempt_suffix)}"
    base_asset_name, base_sequence_path = _prepare_transient_sequence_asset_name(
        asset_name=base_asset_name,
        package_path=package_path,
    )

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    try:
        sequence = asset_tools.create_asset(
            base_asset_name,
            package_path,
            unreal.LevelSequence,
            unreal.LevelSequenceFactoryNew(),
        )
        _configure_sequence_timing(sequence, config)
        _bind_character_animation(sequence, character, config)
        _bind_camera_rig(sequence, camera_rig, config)
        _set_camera_cut_to_binding(sequence, camera_rig.camera_names[0], config)
        unreal.EditorAssetLibrary.save_asset(base_sequence_path, only_if_is_dirty=False)

        camera_sequence_paths = _duplicate_sequences_per_camera(sequence, camera_rig.camera_names, config)
        temporary_assets = [base_sequence_path] + list(camera_sequence_paths.values())

        return BuiltSequenceSet(
            base_sequence=sequence,
            base_sequence_path=base_sequence_path,
            camera_sequence_paths=camera_sequence_paths,
            temporary_asset_paths=temporary_assets,
        )
    except Exception:
        _try_delete_asset(base_sequence_path)
        raise


def _prepare_transient_sequence_asset_name(asset_name: str, package_path: str):
    preferred_asset_path = f"{package_path}/{asset_name}"
    _delete_asset_if_exists(preferred_asset_path)
    if not unreal.EditorAssetLibrary.does_asset_exist(preferred_asset_path):
        return asset_name, preferred_asset_path

    for candidate_index in range(1, 100):
        candidate_asset_name = f"{asset_name}_auto_{candidate_index:02d}"
        candidate_asset_path = f"{package_path}/{candidate_asset_name}"
        _delete_asset_if_exists(candidate_asset_path)
        if not unreal.EditorAssetLibrary.does_asset_exist(candidate_asset_path):
            unreal.log_warning(
                "[DatasetEngine] Could not reuse transient sequence asset name after delete, "
                f"falling back to unique name: {candidate_asset_path}"
            )
            return candidate_asset_name, candidate_asset_path

    raise RuntimeError(
        "[DatasetEngine] Failed to reserve a unique transient LevelSequence asset path under "
        f"{package_path} for base name {asset_name}."
    )


def _configure_sequence_timing(sequence, config: EngineConfig) -> None:
    frame_rate = unreal.FrameRate(config.sequence.fps, 1)

    try:
        unreal.MovieSceneSequenceExtensions.set_display_rate(sequence, frame_rate)
        unreal.MovieSceneSequenceExtensions.set_playback_start(sequence, config.sequence.start_frame)
        unreal.MovieSceneSequenceExtensions.set_playback_end(
            sequence,
            config.sequence.section_end_frame_exclusive,
        )
        return
    except Exception:
        pass

    movie_scene = sequence.get_movie_scene()
    try:
        movie_scene.set_editor_property("display_rate", frame_rate)
    except Exception:
        pass

    try:
        movie_scene.set_playback_range(config.sequence.start_frame, config.sequence.frame_count)
        return
    except Exception:
        pass

    try:
        movie_scene.set_editor_property("playback_range", (config.sequence.start_frame, config.sequence.frame_count))
        return
    except Exception as exc:
        raise RuntimeError(f"[DatasetEngine] Failed to configure sequence timing: {exc}") from exc


def _bind_character_animation(sequence, character: SpawnedCharacter, config: EngineConfig) -> None:
    character_binding = sequence.add_possessable(character.actor)

    # Lock the character's world transform throughout the sequence so
    # that PIE physics simulation cannot move the actor during MRQ
    # warm-up frames.  SkeletalMeshActor defaults to collision profile
    # "PhysicsActor" which re-enables simulation during PIE regardless
    # of editor-time overrides.
    _lock_actor_transform(character_binding, character.actor, config)

    mesh_binding = sequence.add_possessable(character.skeletal_mesh_component)
    mesh_binding.set_parent(character_binding)
    if _should_lock_mesh_relative_transform(character.actor, character.skeletal_mesh_component):
        _lock_mesh_relative_transform(mesh_binding, character.skeletal_mesh_component, config)

    animation_track = mesh_binding.add_track(unreal.MovieSceneSkeletalAnimationTrack)
    animation_section = animation_track.add_section()
    animation_section_end_frame_exclusive = _animation_section_end_frame_exclusive(character, config)
    animation_section.set_range(config.sequence.start_frame, animation_section_end_frame_exclusive)
    # KEEP_STATE lets short clips either remain on their terminal pose after a one-shot playback
    # or preserve the fallback pose when we intentionally stop an animation section early.
    _set_keep_state_on_section(animation_section)

    params = unreal.MovieSceneSkeletalAnimationParams(animation=character.animation_asset)
    # Keep Sequencer on the same evaluation path we used during spawn-time pose
    # validation. For SkeletalMeshActor characters we explicitly validate the
    # clip through ANIMATION_SINGLE_NODE + override_animation_data(); forcing
    # Sequencer custom mode here can evaluate the same asset through a different
    # animation pipeline and produce a mismatched initial pose.
    params.set_editor_property(
        "force_custom_mode",
        _should_force_custom_mode(character.skeletal_mesh_component),
    )
    _safe_set_editor_property(params, "play_rate", _animation_play_rate(character, config))
    animation_section.set_editor_property("params", params)


def _lock_actor_transform(binding, actor, config: EngineConfig) -> None:
    """Add a constant transform track that pins the actor at its current position."""
    actor_location = actor.get_actor_location()
    actor_rotation = actor.get_actor_rotation()

    transform_track = binding.add_track(unreal.MovieScene3DTransformTrack)
    transform_section = transform_track.add_section()
    transform_section.set_range(config.sequence.start_frame, config.sequence.section_end_frame_exclusive)
    _set_scale_defaults(transform_section)

    channels = list(transform_section.get_all_channels())
    for frame_value in (config.sequence.start_frame, config.sequence.section_end_frame_exclusive - 1):
        frame_number = unreal.FrameNumber(value=frame_value)
        values = (
            actor_location.x,
            actor_location.y,
            actor_location.z,
            actor_rotation.roll,
            actor_rotation.pitch,
            actor_rotation.yaw,
        )
        for channel_index, value in enumerate(values):
            key = channels[channel_index].add_key(frame_number, float(value))
            key.set_interpolation_mode(unreal.RichCurveInterpMode.RCIM_LINEAR)
            try:
                key.set_tangent_mode(unreal.RichCurveTangentMode.RCTM_AUTO)
            except Exception:
                pass


def _should_lock_mesh_relative_transform(actor, component) -> bool:
    if actor is None or component is None:
        return False
    return _get_root_component(actor) != component


def _lock_mesh_relative_transform(binding, component, config: EngineConfig) -> None:
    relative_location = _get_component_relative_location(component)
    relative_rotation = _get_component_relative_rotation(component)
    relative_scale = _get_component_relative_scale(component)
    if relative_location is None or relative_rotation is None:
        return

    transform_track = binding.add_track(unreal.MovieScene3DTransformTrack)
    transform_section = transform_track.add_section()
    transform_section.set_range(config.sequence.start_frame, config.sequence.section_end_frame_exclusive)

    channels = list(transform_section.get_all_channels())
    scale_values = (
        float(relative_scale.x),
        float(relative_scale.y),
        float(relative_scale.z),
    ) if relative_scale is not None else (1.0, 1.0, 1.0)

    for frame_value in (config.sequence.start_frame, config.sequence.section_end_frame_exclusive - 1):
        frame_number = unreal.FrameNumber(value=frame_value)
        values = (
            float(relative_location.x),
            float(relative_location.y),
            float(relative_location.z),
            float(relative_rotation.roll),
            float(relative_rotation.pitch),
            float(relative_rotation.yaw),
            scale_values[0],
            scale_values[1],
            scale_values[2],
        )
        for channel_index, value in enumerate(values):
            key = channels[channel_index].add_key(frame_number, value)
            key.set_interpolation_mode(unreal.RichCurveInterpMode.RCIM_LINEAR)
            try:
                key.set_tangent_mode(unreal.RichCurveTangentMode.RCTM_AUTO)
            except Exception:
                pass


def _get_root_component(actor):
    if actor is None:
        return None
    try:
        return actor.get_root_component()
    except Exception:
        pass
    try:
        return actor.get_editor_property("root_component")
    except Exception:
        return None


def _get_component_relative_location(component):
    if component is None:
        return None
    try:
        return component.get_relative_location()
    except Exception:
        pass
    try:
        return component.get_editor_property("relative_location")
    except Exception:
        return None


def _get_component_relative_rotation(component):
    if component is None:
        return None
    try:
        return component.get_relative_rotation()
    except Exception:
        pass
    try:
        return component.get_editor_property("relative_rotation")
    except Exception:
        return None


def _get_component_relative_scale(component):
    if component is None:
        return None
    try:
        return component.get_relative_scale3d()
    except Exception:
        pass
    try:
        return component.get_editor_property("relative_scale3d")
    except Exception:
        return None


def _should_force_custom_mode(mesh_component) -> bool:
    if mesh_component is None:
        return False

    try:
        animation_mode = mesh_component.get_editor_property("animation_mode")
    except Exception:
        animation_mode = None

    try:
        return animation_mode != unreal.AnimationMode.ANIMATION_SINGLE_NODE
    except Exception:
        return False


def _animation_section_end_frame_exclusive(character: SpawnedCharacter, config: EngineConfig) -> int:
    if getattr(character, "animation_playback_mode", "fit") == "loop":
        return config.sequence.section_end_frame_exclusive

    if _should_fit_animation_to_sequence(character, config):
        return min(
            config.sequence.section_end_frame_exclusive,
            max(
                config.sequence.start_frame + 1,
                int(getattr(character, "animation_section_end_frame_exclusive", config.sequence.section_end_frame_exclusive)),
            ),
        )

    animation_duration_frames = max(
        1,
        int(math.ceil(character.animation_play_length_seconds * config.sequence.fps)),
    )
    return min(
        config.sequence.section_end_frame_exclusive,
        config.sequence.start_frame + animation_duration_frames,
        max(
            config.sequence.start_frame + 1,
            int(getattr(character, "animation_section_end_frame_exclusive", config.sequence.section_end_frame_exclusive)),
        ),
    )


def _animation_play_rate(character: SpawnedCharacter, config: EngineConfig) -> float:
    if getattr(character, "animation_playback_mode", "fit") in ("loop", "once_hold"):
        return 1.0

    if not _should_fit_animation_to_sequence(character, config):
        return 1.0

    sequence_duration_seconds = _sequence_visible_duration_seconds(config)
    if sequence_duration_seconds <= 0.0:
        return 1.0

    return max(character.animation_play_length_seconds / sequence_duration_seconds, 1e-4)


def _should_fit_animation_to_sequence(character: SpawnedCharacter, config: EngineConfig) -> bool:
    if getattr(character, "animation_playback_mode", "fit") != "fit":
        return False

    if not getattr(config.sequence, "fit_animation_to_sequence", False):
        return False

    animation_duration_seconds = max(0.0, float(character.animation_play_length_seconds))
    sequence_duration_seconds = _sequence_visible_duration_seconds(config)
    if animation_duration_seconds <= 0.0 or sequence_duration_seconds <= 0.0:
        return False

    return abs(animation_duration_seconds - sequence_duration_seconds) > 1e-4


def _sequence_visible_duration_seconds(config: EngineConfig) -> float:
    fps = max(1.0, float(config.sequence.fps))
    visible_frame_span = max(1, int(config.sequence.frame_count) - 1)
    return float(visible_frame_span) / fps


def _set_keep_state_on_section(section) -> None:
    try:
        section.set_completion_mode(unreal.MovieSceneCompletionMode.KEEP_STATE)
        return
    except Exception:
        pass

    try:
        section.set_editor_property("completion_mode", unreal.MovieSceneCompletionMode.KEEP_STATE)
    except Exception:
        pass


def _safe_set_editor_property(target, property_name: str, value) -> None:
    if target is None:
        return
    try:
        target.set_editor_property(property_name, value)
    except Exception:
        pass


def _bind_camera_rig(sequence, camera_rig: SpawnedCameraRig, config: EngineConfig) -> None:
    for camera_actor, camera_name in zip(camera_rig.cameras, camera_rig.camera_names):
        camera_binding = sequence.add_possessable(camera_actor)
        transform_track = camera_binding.add_track(unreal.MovieScene3DTransformTrack)
        transform_section = transform_track.add_section()
        transform_section.set_range(config.sequence.start_frame, config.sequence.section_end_frame_exclusive)
        _set_scale_defaults(transform_section)

        for pose in camera_rig.poses_by_camera[camera_name]:
            _add_transform_key(transform_section, pose)


def _set_scale_defaults(transform_section) -> None:
    channels = list(transform_section.get_all_channels())
    for scale_channel in channels[6:9]:
        try:
            scale_channel.set_default(1.0)
        except Exception:
            pass


def _add_transform_key(transform_section, pose: CameraRigPose) -> None:
    channels = list(transform_section.get_all_channels())
    frame_number = unreal.FrameNumber(value=pose.frame)
    values = (
        pose.location.x,
        pose.location.y,
        pose.location.z,
        pose.rotation.roll,
        pose.rotation.pitch,
        pose.rotation.yaw,
    )

    for channel_index, value in enumerate(values):
        key = channels[channel_index].add_key(frame_number, value)
        key.set_interpolation_mode(unreal.RichCurveInterpMode.RCIM_CUBIC)
        try:
            key.set_tangent_mode(unreal.RichCurveTangentMode.RCTM_AUTO)
        except Exception:
            pass


def _duplicate_sequences_per_camera(sequence, camera_names: List[str], config: EngineConfig) -> Dict[str, str]:
    camera_sequence_paths: Dict[str, str] = {}
    base_sequence_path = normalize_asset_path(sequence.get_path_name())
    base_package_dir = base_sequence_path.rsplit("/", 1)[0]
    base_sequence_name = asset_leaf_name(base_sequence_path)

    try:
        for camera_name in camera_names:
            duplicate_asset_name = f"{base_sequence_name}_{sanitize_identifier(camera_name)}"
            duplicate_sequence_path = f"{base_package_dir}/{duplicate_asset_name}"
            _delete_asset_if_exists(duplicate_sequence_path)

            duplicated_asset = unreal.EditorAssetLibrary.duplicate_asset(base_sequence_path, duplicate_sequence_path)
            if duplicated_asset is None:
                raise RuntimeError(f"[DatasetEngine] Failed to duplicate sequence for camera {camera_name}")

            duplicated_sequence = unreal.LevelSequence.cast(duplicated_asset)
            _set_camera_cut_to_binding(duplicated_sequence, camera_name, config)
            unreal.EditorAssetLibrary.save_asset(duplicate_sequence_path, only_if_is_dirty=False)
            camera_sequence_paths[camera_name] = duplicate_sequence_path
    except Exception:
        for duplicate_sequence_path in camera_sequence_paths.values():
            _delete_asset_if_exists(duplicate_sequence_path)
        raise

    return camera_sequence_paths


def _set_camera_cut_to_binding(sequence, camera_name: str, config: EngineConfig) -> None:
    binding = _find_binding_by_name(sequence, camera_name)
    if binding is None:
        raise RuntimeError(f"[DatasetEngine] Could not find camera binding named {camera_name}")

    tracks = sequence.find_tracks_by_type(unreal.MovieSceneCameraCutTrack)
    cut_track = tracks[0] if tracks else sequence.add_track(unreal.MovieSceneCameraCutTrack)

    for section in list(cut_track.get_sections()):
        cut_track.remove_section(section)

    cut_section = cut_track.add_section()
    cut_section.set_range(config.sequence.start_frame, config.sequence.section_end_frame_exclusive)
    cut_section.set_camera_binding_id(sequence.get_binding_id(binding))


def _find_binding_by_name(sequence, binding_name: str):
    for binding in sequence.get_bindings():
        try:
            if binding.get_name() == binding_name:
                return binding
        except Exception:
            pass
        try:
            if unreal.MovieSceneBindingExtensions.get_name(binding) == binding_name:
                return binding
        except Exception:
            pass
    return None


def _delete_asset_if_exists(asset_path: str) -> None:
    _try_delete_asset(asset_path)


def _try_delete_asset(asset_path: str) -> None:
    if not unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        return
    try:
        unreal.EditorAssetLibrary.delete_asset(asset_path)
    except Exception as exc:
        unreal.log_warning(f"[DatasetEngine] Could not delete temporary asset {asset_path}: {exc}")
