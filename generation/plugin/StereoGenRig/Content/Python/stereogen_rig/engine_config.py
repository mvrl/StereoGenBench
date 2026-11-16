"""Map a validated user config onto the engine's ``EngineConfig``."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Mapping, Tuple

from ue_dataset_engine.config import EngineConfig

from .user_config import ConfigError, UserConfig


# The release dataset uses 81 frames at 15 fps. Clip-length and per-frame
# thresholds are tuned for that clip and rescale with other settings.
REFERENCE_FRAME_INTERVALS = 80
REFERENCE_FPS = 15

_ADVANCED_TARGETS = ("sequence", "camera_rig", "spawn", "render", "source_import", "postprocess")


def build_engine_config(user: UserConfig) -> EngineConfig:
    config = EngineConfig()
    _apply_release_profile(config, user.baseline_mode)
    _apply_assets(config, user)
    _apply_cameras(config, user)
    _apply_sequence(config, user)
    _apply_run(config, user)
    _apply_advanced(config, user.advanced)
    return config


def build_map_engine_config(user: UserConfig, map_index: int) -> EngineConfig:
    """Engine config for one of the user's maps.

    Maps are rendered one at a time, so each gets its own engine run with a
    seed derived from the user's seed.
    """
    config = build_engine_config(user)
    config.map_candidates = [user.maps[map_index]]
    if user.seed is not None:
        config.random_seed = user.seed + map_index
    return config


def _apply_release_profile(config: EngineConfig, baseline_mode: str) -> None:
    """Production settings of ``script/run_production_batch.py``."""
    config.max_scene_generation_attempts = 120
    config.max_render_retries_per_scene = 6
    config.skip_scene_on_max_render_retries = True

    render = config.render
    render.overwrite_existing_output = False
    render.resume_scene_index_from_existing_output = True
    render.output_min_free_bytes = 10 * 1024**3
    render.engine_warm_up_count = 0
    render.render_warm_up_count = 0
    render.use_camera_cut_for_warm_up = False
    render.override_view_distance_scale = True
    render.view_distance_scale = 4
    render.override_virtual_texture_feedback_factor = True
    render.virtual_texture_feedback_factor = 16
    render.apply_shadow_stability_cvars = True
    render.disable_depth_of_field = True

    postprocess = config.postprocess
    postprocess.enabled = True
    postprocess.enable_render_postprocess_pipeline = True
    postprocess.enable_cross_scene_postprocess_pipeline = True
    postprocess.max_background_scene_postprocesses = 1
    postprocess.keep_rendered_source_sequences_until_scene_finalize = True
    postprocess.depth_archive_format = "ffv1_mkv"
    postprocess.depth_roundtrip_validation_mode = "sample"
    postprocess.depth_roundtrip_validation_sample_count = 3
    postprocess.stereo_camera_indices = (0, 1)

    spawn = config.spawn
    spawn.allow_looping_seamless_animations = True
    spawn.require_loop_whitelist_membership = False
    spawn.hard_lock_character_actor_and_mesh_rotation_zero = True
    spawn.auto_correct_mesh_component_rotation = False
    spawn.align_character_to_initial_camera_after_rig = False
    spawn.align_character_to_camera_trajectory_after_rig = False
    spawn.force_character_camera_facing_after_rig = False
    spawn.validate_grounded_reachable_spawn_location = False
    spawn.validate_ground_contact = True
    spawn.ground_contact_clearance_cm = -1.0
    spawn.max_ground_hover_cm = 2.0
    spawn.max_support_foot_hover_cm = 2.0
    spawn.central_spawn_area_ratio = 0.70

    rig = config.camera_rig
    rig.enable_spawn_point_trajectory_bank = True
    rig.enable_global_camera_trajectory_library = False
    rig.global_camera_trajectory_library_path = ""
    rig.max_spawn_batch_scene_build_attempts = 4
    if baseline_mode in ("uniform", "pairwise_uniform"):
        config.max_scene_generation_attempts = 48
        rig.enable_multicamera_anchor_precheck = True
        rig.require_subject_framing_for_keyframe_candidates = True
        rig.validate_dense_subject_framing = True
        rig.adjust_candidate_distance_for_framing = True
        rig.subject_safe_framing_include_feet = True
        rig.subject_safe_framing_include_bounds = True
        rig.subject_horizontal_screen_bias_ratio = 0.18
        rig.prefer_farther_candidate_distance_for_framing = True
        rig.subject_framing_distance_padding_ratio = 0.12
        rig.max_pose_attempts_per_key = 12
        rig.hemisphere_azimuth_sample_count = 36
        rig.hemisphere_distance_sample_count = 5
        rig.sphere_elevation_sample_count = 9
        rig.hemisphere_max_candidates_per_keyframe = 72
        rig.preserve_all_legal_camera_candidates = False
        rig.trajectory_candidate_branch_factor = 6
        rig.trajectory_variant_count = 12
        rig.trajectory_search_beam_width = 96


def _apply_assets(config: EngineConfig, user: UserConfig) -> None:
    config.map_candidates = list(user.maps)
    config.preferred_map_order = []
    # Each entry may name one asset or a folder; the engine loads asset paths
    # directly and searches folders, keeping what has the expected type.
    config.character_mesh_candidates = list(user.characters)
    config.character_discovery_roots = list(user.characters)
    config.character_mesh_excluded_paths = []
    config.animation_candidates = list(user.animations)
    config.animation_discovery_roots = list(user.animations)

    config.source_import.enabled = False


def _apply_cameras(config: EngineConfig, user: UserConfig) -> None:
    rig = config.camera_rig
    rig.camera_count = user.camera_count
    rig.baseline_distribution_mode = user.baseline_mode
    low_cm, high_cm = user.baseline_range_cm
    if user.baseline_mode == "gaussian":
        rig.baseline_mean_cm = user.baseline_mean_cm
        rig.baseline_std_cm = user.baseline_std_cm
        rig.baseline_min_cm = low_cm
        rig.baseline_max_cm = high_cm
    elif user.baseline_mode == "uniform":
        rig.baseline_uniform_min_cm = low_cm
        rig.baseline_uniform_max_cm = high_cm
    else:
        rig.pairwise_uniform_min_cm = low_cm
        rig.pairwise_uniform_max_cm = high_cm
        rig.pairwise_uniform_min_adjacent_gap_cm = low_cm
        rig.pairwise_uniform_max_total_span_cm = high_cm
        rig.pairwise_uniform_histogram_path = str(
            Path(user.output_dir) / "_pairwise_uniform_baseline_histogram.json"
        ).replace("\\", "/")

    focal_min_mm, focal_max_mm = user.focal_length_range_mm
    rig.focal_length_min_mm = focal_min_mm
    rig.focal_length_max_mm = focal_max_mm
    rig.focal_length_mm = min(max(rig.focal_length_mm, focal_min_mm), focal_max_mm)

    width_px, height_px = user.resolution
    rig.sensor_width_mm = user.sensor_width_mm
    rig.sensor_height_mm = user.sensor_width_mm * height_px / width_px
    config.render.output_resolution_x = width_px
    config.render.output_resolution_y = height_px


def _apply_sequence(config: EngineConfig, user: UserConfig) -> None:
    intervals = user.frame_count - 1
    clip_scale = (intervals / user.fps) / (REFERENCE_FRAME_INTERVALS / REFERENCE_FPS)
    frame_scale = intervals / REFERENCE_FRAME_INTERVALS
    step_scale = REFERENCE_FPS / user.fps

    sequence = config.sequence
    sequence.fps = user.fps
    sequence.start_frame = 0
    sequence.end_frame = intervals
    sequence.key_frames = _evenly_spaced_frames(intervals, 5)

    rig = config.camera_rig
    rig.edge_window_frame_span = _scaled_frames(rig.edge_window_frame_span, frame_scale)
    rig.min_trajectory_path_length_cm *= clip_scale
    rig.min_trajectory_orientation_delta_deg *= clip_scale
    rig.max_translation_per_frame_cm *= step_scale
    rig.max_yaw_delta_per_frame_deg *= step_scale
    rig.max_pitch_delta_per_frame_deg *= step_scale

    spawn = config.spawn
    spawn.max_animation_anchor_step_per_frame_cm *= step_scale
    spawn.max_animation_bounds_step_per_frame_cm *= step_scale
    spawn.max_animation_vertical_step_per_frame_cm *= step_scale
    spawn.max_consecutive_airborne_frames = _scaled_frames(
        spawn.max_consecutive_airborne_frames, 1.0 / step_scale
    )

    render = config.render
    render.depth_validation_sample_frames = _evenly_spaced_frames(intervals, 3)
    render.rgb_brightness_sample_frames = sequence.key_frames
    render.depth_edge_occlusion_window_frame_span = _scaled_frames(
        render.depth_edge_occlusion_window_frame_span, frame_scale
    )
    render.rgb_edge_occlusion_window_frame_span = _scaled_frames(
        render.rgb_edge_occlusion_window_frame_span, frame_scale
    )


def _apply_run(config: EngineConfig, user: UserConfig) -> None:
    config.scenes_per_map = user.scenes_per_map
    config.total_scene_limit = user.requested_scene_count
    config.map_scene_quotas = None
    config.random_seed = user.seed

    config.render.base_output_dir = user.output_dir
    config.render.output_fallback_dirs = []
    config.camera_rig.trajectory_bank_registry_dir = str(
        Path(user.state_dir) / "trajectory_bank"
    ).replace("\\", "/")

    config.postprocess.host_python_executable = user.host_python
    config.postprocess.ffmpeg_executable = user.ffmpeg
    config.postprocess.ffprobe_executable = user.ffprobe


def _apply_advanced(config: EngineConfig, advanced: Mapping[str, Mapping[str, Any]]) -> None:
    for section_name, overrides in advanced.items():
        if section_name == "engine":
            target, reserved = config, _ADVANCED_TARGETS
        else:
            target, reserved = getattr(config, section_name), ()
        field_types = {item.name: item for item in dataclasses.fields(target)}
        for name, value in overrides.items():
            if name not in field_types or name in reserved:
                raise ConfigError(
                    f"[advanced.{section_name}] has no setting named {name!r}."
                )
            setattr(target, name, _coerce_like(getattr(target, name), value))


def _coerce_like(current: Any, value: Any) -> Any:
    """Convert TOML/JSON lists to tuples where the engine field is a tuple."""
    if isinstance(current, tuple):
        return _to_tuple(value)
    return value


def _to_tuple(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_to_tuple(item) for item in value)
    return value


def _evenly_spaced_frames(last_frame: int, count: int) -> Tuple[int, ...]:
    frames = sorted({round(last_frame * index / (count - 1)) for index in range(count)})
    return tuple(frames)


def _scaled_frames(reference_frames: int, scale: float) -> int:
    return max(1, round(reference_frames * scale))
