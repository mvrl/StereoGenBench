from dataclasses import dataclass, field
import json
import os
from typing import List, Optional, Tuple


def _default_trajectory_bank_registry_dir() -> str:
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )
    return os.path.join(repo_root, "trajectory_bank_registry").replace("\\", "/")


def _default_global_camera_trajectory_library_path() -> str:
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )
    return os.path.join(repo_root, "all_camera_trajectories_camera_major.json").replace("\\", "/")


def _project_content_root() -> str:
    configured_root = os.environ.get("STEREO_PROJECT_CONTENT_ROOT", "").strip()
    if configured_root:
        return os.path.abspath(configured_root)

    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )
    nested_content_root = os.path.join(repo_root, "StereoDataset", "Content")
    if os.path.isdir(nested_content_root):
        return nested_content_root
    return os.path.join(repo_root, "Content")


@dataclass
class SequenceConfig:
    fps: int = 15
    start_frame: int = 0
    end_frame: int = 80
    key_frames: Tuple[int, ...] = (0, 20, 40, 60, 80)
    fit_animation_to_sequence: bool = True

    @property
    def frame_count(self) -> int:
        return (self.end_frame - self.start_frame) + 1

    @property
    def section_end_frame_exclusive(self) -> int:
        return self.end_frame + 1


@dataclass
class CameraRigConfig:
    camera_count: int = 6
    baseline_distribution_mode: str = "gaussian"
    baseline_mean_cm: float = 6.38
    baseline_std_cm: float = 0.5
    baseline_min_cm: float = 4.5
    baseline_max_cm: float = 8.5
    baseline_uniform_min_cm: float = 1.0
    baseline_uniform_max_cm: float = 150.0
    pairwise_uniform_min_cm: float = 10.0
    pairwise_uniform_max_cm: float = 200.0
    pairwise_uniform_bin_size_cm: float = 10.0
    pairwise_uniform_min_adjacent_gap_cm: float = 10.0
    pairwise_uniform_max_total_span_cm: float = 200.0
    pairwise_uniform_candidate_count: int = 96
    pairwise_uniform_histogram_path: str = ""
    focal_length_mm: float = 24.0
    aperture_fstop: float = 5.0
    sensor_width_mm: float = 23.76
    sensor_height_mm: float = 23.76
    focal_length_min_mm: float = 18.0
    focal_length_max_mm: float = 85.0
    aperture_fstop_max: float = 22.0
    use_standard_aperture_fstops: bool = True
    max_aperture_by_focal_length: Tuple[Tuple[float, float], ...] = (
        (18.0, 2.8),
        (24.0, 2.0),
        (35.0, 1.8),
        (50.0, 1.4),
        (85.0, 1.2),
    )
    standard_aperture_fstops: Tuple[float, ...] = (
        1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.8,
        3.2, 3.5, 4.0, 4.5, 5.0, 5.6, 6.3, 7.1, 8.0, 9.0,
        10.0, 11.0, 13.0, 14.0, 16.0, 18.0, 20.0, 22.0,
    )
    scale_orbit_distance_with_focal_length: bool = True
    validate_subject_framing: bool = True
    validate_dense_camera_trajectory: bool = False
    validate_dense_camera_safety: bool = True
    validate_dense_camera_motion: bool = False
    validate_dense_subject_visibility: bool = True
    validate_dense_subject_framing: bool = False
    enable_multicamera_anchor_precheck: bool = False
    require_subject_framing_for_keyframe_candidates: bool = False
    subject_framing_margin_ratio: float = 0.08
    subject_framing_bottom_margin_ratio: float = 0.02
    subject_horizontal_screen_bias_ratio: float = 0.0
    subject_framing_use_actor_bounds: bool = False
    subject_safe_framing_landmarks: Tuple[str, ...] = ("head", "chest", "pelvis")
    subject_safe_framing_include_feet: bool = False
    subject_safe_framing_include_bounds: bool = False
    prefer_farther_candidate_distance_for_framing: bool = False
    subject_framing_distance_padding_ratio: float = 0.0
    min_subject_projected_width_ratio: float = 0.05
    min_subject_projected_height_ratio: float = 0.18
    min_visible_subject_points: int = 3
    min_visible_subject_point_ratio: float = 0.35
    subject_visibility_trace_radius_cm: float = 2.5
    fixed_azimuth_deg: Optional[float] = None
    preferred_base_azimuth_candidates_deg: Tuple[float, ...] = ()
    preferred_base_azimuth_jitter_deg: float = 0.0
    orbit_distance_min_cm: float = 100.0
    orbit_distance_max_cm: float = 500.0
    orbit_elevation_min_deg: float = -85.0
    orbit_elevation_max_deg: float = 85.0
    orbit_height_min_cm: float = 20.0
    orbit_height_max_cm: float = 140.0
    camera_x_min_cm: Optional[float] = None
    camera_x_max_cm: Optional[float] = None
    low_spawn_reference_z_cm: float = 0.0
    low_spawn_height_tolerance_cm: float = 0.0
    low_spawn_absolute_camera_z_max_cm: float = 0.0
    inward_facing_region_xy_polygon_cm: Tuple[Tuple[float, float], ...] = ()
    inward_facing_min_alignment: float = 0.0
    use_character_bounds_center_for_camera_sampling: bool = True
    adjust_candidate_distance_for_framing: bool = False
    dense_interpolation_mode: str = "orbit_cubic"
    dense_interpolation_tension: float = 0.62
    dense_orbit_curve_blend: float = 0.72
    dense_arc_length_reparameterize: bool = True
    dense_arc_length_oversample_factor: int = 6
    azimuth_step_min_deg: float = 6.0
    azimuth_step_max_deg: float = 28.0
    distance_jitter_cm: float = 36.0
    height_jitter_cm: float = 22.0
    focus_xy_jitter_cm: float = 8.0
    focus_z_jitter_cm: float = 6.0
    motion_pattern_strength: float = 0.55
    motion_distance_wave_cm: float = 48.0
    motion_height_wave_cm: float = 30.0
    motion_focus_tangent_wave_cm: float = 18.0
    motion_focus_radial_wave_cm: float = 10.0
    motion_azimuth_step_variation_ratio: float = 0.22
    large_motion_preference: float = 0.50
    frontal_view_preference_weight: float = 0.82
    eye_level_view_preference_weight: float = 0.28
    eye_level_preferred_elevation_deg: float = 8.0
    eye_level_soft_limit_deg: float = 34.0
    min_subject_distance_cm: float = 150.0
    collision_radius_cm: float = 18.0
    camera_los_trace_radius_cm: float = 2.0
    camera_shell_probe_offset_cm: float = 14.0
    camera_shell_trace_radius_cm: float = 10.0
    camera_forward_clearance_cm: float = 24.0
    enable_spawn_point_trajectory_bank: bool = True
    trajectory_bank_registry_dir: str = field(default_factory=_default_trajectory_bank_registry_dir)
    trajectory_bank_max_entries_per_spawn: int = 20
    trajectory_bank_reuse_limit_per_build: int = 20
    enable_persistent_trajectory_key_registry: bool = False
    persistent_trajectory_key_registry_dir: str = ""
    persistent_trajectory_key_registry_scan_existing_outputs: bool = True
    enable_global_camera_trajectory_library: bool = True
    global_camera_trajectory_library_path: str = field(default_factory=_default_global_camera_trajectory_library_path)
    global_camera_trajectory_library_sample_count: int = 8
    allow_live_camera_trajectory_generation: bool = True
    render_multiple_trajectories_per_spawn: bool = True
    max_consecutive_trajectory_renders_per_spawn: int = 10
    max_spawn_batch_scene_build_attempts: int = 4
    prefer_live_generation_for_additional_spawn_trajectories: bool = True
    enable_spawn_batch_trajectory_diversity_filter: bool = True
    trajectory_bank_reuse_max_focal_length_delta_mm: float = 24.0
    spawn_batch_max_mean_similar_keyframe_translation_cm: float = 24.0
    spawn_batch_max_similar_keyframe_translation_cm: float = 48.0
    spawn_batch_max_mean_similar_keyframe_yaw_delta_deg: float = 5.0
    spawn_batch_max_mean_similar_keyframe_pitch_delta_deg: float = 4.0
    trajectory_bank_spawn_position_quantization_cm: float = 50.0
    trajectory_bank_spawn_yaw_quantization_deg: float = 15.0
    edge_window_frame_span: int = 40
    repair_edge_windows_with_inner_anchor: bool = True
    repair_edge_windows_validate_subject_visibility: bool = True
    repair_edge_windows_validate_image_proxy: bool = True
    edge_window_image_proxy_trace_radius_cm: float = 1.5
    edge_window_image_proxy_max_hit_distance_cm: float = 220.0
    edge_window_image_proxy_subject_distance_ratio: float = 0.85
    edge_window_image_proxy_center_fraction: float = 0.36
    edge_window_image_proxy_min_blocked_rays: int = 4
    edge_window_image_proxy_require_center_hit: bool = True
    max_pose_attempts_per_key: int = 24
    max_rig_generation_attempts: int = 25
    hemisphere_azimuth_sample_count: int = 72
    hemisphere_distance_sample_count: int = 9
    sphere_elevation_sample_count: int = 17
    hemisphere_height_sample_count: int = 4
    hemisphere_max_candidates_per_keyframe: int = 0
    preserve_all_legal_camera_candidates: bool = True
    trajectory_start_min_separation_cm: float = 48.0
    trajectory_candidate_branch_factor: int = 8
    trajectory_variant_count: int = 25
    trajectory_search_beam_width: int = 192
    trajectory_motion_preference_quantile: float = 0.66
    trajectory_direction_consistency_weight: float = 0.82
    trajectory_motion_magnitude_weight: float = 0.07
    trajectory_lateral_motion_weight: float = 1.0
    trajectory_depth_motion_weight: float = 1.0
    trajectory_vertical_motion_weight: float = 1.0
    trajectory_multi_axis_preference_weight: float = 0.18
    trajectory_motion_balance_weight: float = 0.14
    trajectory_lateral_quantile_bias: float = 0.10
    trajectory_lateral_presence_reward_weight: float = 0.26
    trajectory_orbit_mix_reward_weight: float = 0.14
    trajectory_selection_family_diversity_weight: float = 0.34
    trajectory_selection_lateral_novelty_weight: float = 0.18
    trajectory_selection_azimuth_family_novelty_weight: float = 0.10
    min_motion_direction_alignment: float = 0.12
    max_trajectory_hemisphere_angle_deg: float = 52.0
    max_start_end_rotation_delta_deg: float = 62.0
    min_keyframe_translation_cm: float = 0.0
    min_trajectory_path_length_cm: float = 155.0
    min_trajectory_orientation_delta_deg: float = 16.0
    max_similar_keyframe_translation_cm: float = 28.0
    max_similar_keyframe_yaw_delta_deg: float = 6.0
    max_similar_keyframe_pitch_delta_deg: float = 5.0
    max_translation_per_frame_cm: float = 8.0
    max_yaw_delta_per_frame_deg: float = 1.6
    max_pitch_delta_per_frame_deg: float = 1.0


@dataclass
class SpawnConfig:
    nav_search_radius_cm: float = 5500.0
    max_spawn_attempts: int = 120
    max_character_setup_attempts: int = 12
    ground_trace_start_height_cm: float = 2500.0
    ground_trace_end_depth_cm: float = 3000.0
    prefer_ground_hit_nearest_candidate_z: bool = True
    ground_hit_above_candidate_tolerance_cm: float = 150.0
    min_ground_normal_z: float = 0.5
    support_ground_normal_z: float = 0.92
    ceiling_trace_height_cm: float = 200.0
    character_ground_offset_cm: float = 0.0
    require_flat_support_patch: bool = True
    support_patch_probe_radius_cm: float = 18.0
    support_patch_required_hit_count: int = 3
    support_patch_max_height_delta_cm: float = 8.0
    support_patch_require_center_hit: bool = True
    edge_rejection_radius_cm: float = 90.0
    edge_rejection_sample_count: int = 6
    edge_rejection_max_drop_cm: float = 45.0
    seed_bbox_inset_ratio: float = 0.1
    seed_bbox_min_inset_cm: float = 150.0
    seed_bbox_grid_divisions: int = 7
    seed_bbox_z_quantile: float = 0.25
    central_spawn_area_ratio: float = 1.0
    fixed_spawn_locations_cm: Tuple[Tuple[float, float, float], ...] = ()
    cycle_fixed_spawn_locations_per_scene: bool = False
    apply_spawn_point_registry_overrides: bool = True
    respect_fixed_spawn_location_z: bool = False
    trust_fixed_spawn_ground_height: bool = False
    bypass_fixed_spawn_validation: bool = False
    validate_grounded_reachable_spawn_location: bool = True
    trusted_ground_trace_above_cm: float = 45.0
    trusted_ground_trace_below_cm: float = 90.0
    preferred_spawn_locations_cm: Tuple[Tuple[float, float, float], ...] = ()
    shuffle_preferred_spawn_locations: bool = True
    preferred_spawn_jitter_radius_cm: float = 900.0
    preferred_spawn_attempts_per_location: int = 8
    preferred_spawn_max_ground_delta_cm: float = 0.0
    beta_ground_trace_grid_fallback_enabled: bool = False
    beta_ground_trace_grid_radius_cm: float = 12000.0
    beta_ground_trace_grid_spacing_cm: float = 500.0
    beta_ground_trace_grid_candidate_z_cm: float = 0.0
    beta_ground_trace_grid_max_candidates: int = 3000
    beta_ground_trace_grid_seed_radius_cm: float = 3000.0
    beta_ground_trace_grid_seed_center_count: int = 8
    beta_ground_trace_grid_use_navmesh_bounds: bool = True
    beta_ground_trace_grid_use_actor_bounds: bool = True
    beta_ground_trace_grid_respect_central_spawn_area: bool = False
    beta_ground_trace_grid_actor_bounds_max_span_cm: float = 40000.0
    beta_ground_trace_grid_actor_max_extent_cm: float = 30000.0
    beta_ground_trace_grid_trace_channels: Tuple[str, ...] = ("VISIBILITY", "CAMERA")
    beta_ground_trace_grid_object_types: Tuple[str, ...] = ("WORLD_STATIC", "WORLD_DYNAMIC", "PHYSICS_BODY")
    beta_ground_trace_grid_sphere_object_types: Tuple[str, ...] = ("WORLD_STATIC",)
    beta_ground_trace_grid_sphere_radii_cm: Tuple[float, ...] = (10.0, 25.0)
    beta_ground_trace_grid_use_nav_projection: bool = True
    beta_ground_trace_grid_nav_query_extent_cm: Tuple[float, float, float] = (500.0, 500.0, 10000.0)
    beta_ground_trace_grid_detail_log_count: int = 20
    beta_ground_trace_grid_cache_enabled: bool = True
    allowed_xy_polygon_cm: Tuple[Tuple[float, float], ...] = ()
    allowed_pose_region_use_actor_bounds: bool = True
    max_spawn_height_z_cm: float = 0.0
    forbidden_xy_regions_cm: Tuple[Tuple[float, float, float, float], ...] = ()
    forbidden_spawn_region_margin_cm: float = 18.0
    forbidden_pose_region_margin_cm: float = 10.0
    forbidden_pose_region_use_actor_bounds: bool = True
    animation_name_allowlist_substrings: Tuple[str, ...] = ()
    animation_name_blocklist_substrings: Tuple[str, ...] = ()
    animation_validation_sample_count: int = 5
    min_character_height_cm: float = 110.0
    min_upright_height_ratio: float = 1.2
    initial_pose_upright_ratio_multiplier: float = 1.4
    initial_pose_validation_window_seconds: float = 0.15
    max_ground_penetration_cm: float = 4.0
    max_ground_hover_cm: float = 8.0
    ground_contact_clearance_cm: float = 1.0
    validate_ground_contact: bool = True
    reject_initial_floor_trace_failure: bool = False
    beta_auto_drop_floating_pose_enabled: bool = False
    beta_auto_drop_max_cm: float = 30.0
    beta_auto_lift_penetrating_pose_enabled: bool = False
    beta_auto_lift_max_cm: float = 30.0
    beta_allow_support_foot_penetration_debug: bool = False
    beta_support_foot_penetration_debug_max_cm: float = 15.0
    use_canonical_foot_contact_bottom: bool = True
    fallback_foot_bone_to_sole_offset_cm: float = 0.0
    skip_mesh_bounds_ground_alignment_when_foot_contacts_available: bool = True
    require_grounded_support_foot: bool = True
    min_grounded_feet_count: int = 1
    max_support_foot_penetration_cm: float = 4.0
    max_support_foot_hover_cm: float = 6.0
    allow_body_ground_contact_surrogate: bool = True
    body_ground_contact_surrogate_max_hover_cm: float = 12.0
    allow_short_airborne_motion: bool = True
    max_consecutive_airborne_frames: int = 30
    max_airborne_height_cm: float = 50.0
    require_airborne_landing: bool = True
    allow_initial_ground_contact_surrogate: bool = True
    initial_ground_contact_surrogate_window_seconds: float = 0.12
    initial_ground_contact_surrogate_max_hover_cm: float = 3.0
    require_initial_pose_landmarks: bool = True
    require_standing_pose_at_animation_start: bool = True
    reject_actor_ground_snap_without_mesh_support: bool = True
    actor_ground_snap_without_mesh_support_min_cm: float = 2.0
    auto_align_initial_pose_to_ground: bool = True
    max_initial_ground_alignment_cm: float = 180.0
    enforce_initial_world_upright_pose: bool = True
    force_zero_actor_rotation: bool = True
    hard_lock_character_actor_and_mesh_rotation_zero: bool = False
    actor_rotation_zero_tolerance_deg: float = 0.5
    warn_on_actor_rotation_deviation: bool = True
    align_character_to_initial_camera_after_rig: bool = True
    align_character_to_camera_trajectory_after_rig: bool = True
    force_character_camera_facing_after_rig: bool = False
    character_camera_facing_yaw_offset_deg: float = 0.0
    fixed_character_yaw_offset_after_rig_deg: float = 0.0
    align_character_yaw_to_initial_camera_forward_after_rig: bool = False
    character_camera_forward_relative_yaw_offset_deg: float = -90.0
    camera_trajectory_face_alignment_sample_count: int = 5
    initial_camera_face_alignment_min_score: float = 0.75
    auto_correct_mesh_component_rotation: bool = True
    auto_correct_mesh_component_location_to_feet: bool = True
    warn_on_pose_correction_failure: bool = True
    overlap_box_inset_cm: float = 6.0
    overlap_slice_height_fraction: float = 0.18
    overlap_slice_vertical_offsets: Tuple[float, ...] = (-0.48, -0.30, -0.12, 0.06, 0.24, 0.42)
    validate_environment_overlap: bool = True
    ignore_ground_in_environment_overlap: bool = True
    environment_overlap_ground_tolerance_cm: float = 6.0
    use_landmark_environment_overlap: bool = True
    landmark_overlap_probe_radius_cm: float = 10.0
    limb_overlap_trace_radius_cm: float = 8.0
    validate_animation_every_frame: bool = True
    validate_animation_temporal_continuity: bool = True
    max_animation_anchor_step_per_frame_cm: float = 28.0
    max_animation_bounds_step_per_frame_cm: float = 32.0
    max_animation_vertical_step_per_frame_cm: float = 18.0
    allow_looping_seamless_animations: bool = False
    require_loop_whitelist_membership: bool = True
    loop_animation_whitelist_paths: Tuple[str, ...] = ()
    loop_animation_name_blocklist_substrings: Tuple[str, ...] = ()
    hold_last_frame_animation_name_substrings: Tuple[str, ...] = ()
    max_loop_seam_anchor_delta_cm: float = 4.0
    max_loop_seam_bounds_delta_cm: float = 6.0
    max_loop_seam_vertical_delta_cm: float = 3.0
    min_loop_seam_common_landmark_count: int = 5
    max_loop_seam_relative_landmark_delta_cm: float = 4.0
    max_loop_seam_mean_relative_landmark_delta_cm: float = 2.5
    pause_animation_before_future_validation_failure: bool = False
    pause_animation_lead_frames: int = 1
    min_motion_frames_before_pause: int = 8


@dataclass
class RenderConfig:
    base_output_dir: str = "./_workspace/Output"
    output_fallback_dirs: List[str] = field(default_factory=list)
    output_min_free_bytes: int = 0
    resume_scene_index_from_existing_output: bool = False
    completion_marker_file_name: str = "_scene_complete.json"
    output_resolution_x: int = 1280
    output_resolution_y: int = 1280
    zero_pad_frame_numbers: int = 4
    scene_folder_zero_pad: int = 3
    overwrite_existing_output: bool = True
    flush_disk_writes_per_shot: bool = True
    exr_multilayer: bool = True
    write_rgb_png: bool = True
    rgb_disable_multisample_effects: bool = False
    exr_output_folder_name: str = "MultiLayerEXR"
    png_output_folder_name: str = "FinalImage"
    validate_depth_after_render: bool = True
    depth_validation_sample_frames: Tuple[int, int, int] = (0, 40, 80)
    depth_validation_warn_mid_ratio_below: float = 0.01
    validate_depth_edge_occlusion_after_render: bool = True
    depth_edge_occlusion_window_frame_span: int = 24
    depth_edge_occlusion_sample_count_per_window: int = 4
    depth_edge_occlusion_min_rejected_sample_count: int = 3
    depth_edge_occlusion_near_depth_threshold_cm: float = 250.0
    depth_edge_occlusion_min_near_pixel_ratio: float = 0.98
    depth_edge_occlusion_camera_indices: Tuple[int, ...] = ()
    validate_rgb_brightness_after_render: bool = True
    rgb_brightness_sample_frames: Tuple[int, int, int, int, int] = (0, 20, 40, 60, 80)
    rgb_brightness_min_mean_luma: float = 0.06
    rgb_brightness_min_non_dark_ratio: float = 0.10
    rgb_brightness_min_frame_mean_luma: float = 0.05
    rgb_brightness_min_frame_non_dark_ratio: float = 0.08
    rgb_brightness_min_passing_sample_count: int = 3
    rgb_brightness_dark_pixel_threshold: int = 16
    rgb_brightness_camera_indices: Tuple[int, ...] = ()
    validate_rgb_edge_occlusion_after_render: bool = True
    rgb_edge_occlusion_window_frame_span: int = 8
    rgb_edge_occlusion_sample_count_per_window: int = 4
    rgb_edge_occlusion_max_frame_luma_stddev: float = 12.0
    rgb_edge_occlusion_max_center_luma_stddev: float = 6.0
    rgb_edge_occlusion_min_rejected_sample_count: int = 3
    rgb_edge_occlusion_camera_indices: Tuple[int, ...] = ()
    engine_warm_up_count: int = 32
    render_warm_up_count: int = 8
    use_camera_cut_for_warm_up: bool = False
    temporal_sample_count: int = 0
    spatial_sample_count: int = 0
    override_anti_aliasing: bool = False
    anti_aliasing_method: str = ""
    cinematic_quality_settings: bool = True
    disable_hlods: bool = True
    use_lod_zero: bool = True
    use_high_quality_shadows: bool = True
    flush_grass_streaming: bool = True
    flush_streaming_managers: bool = True
    override_virtual_texture_feedback_factor: bool = True
    virtual_texture_feedback_factor: int = 1
    override_view_distance_scale: bool = False
    view_distance_scale: int = 2
    texture_streaming_method: str = "DISABLED"
    apply_shadow_stability_cvars: bool = False
    shadow_stability_cvars: Tuple[Tuple[str, float], ...] = (
        ("r.Shadow.Virtual.Enable", 1.0),
        ("r.Shadow.Virtual.ResolutionLodBiasDirectional", -2.0),
        ("r.Shadow.Virtual.ResolutionLodBiasDirectionalMoving", -2.0),
        ("r.Shadow.Virtual.MaxPhysicalPages", 16384.0),
        ("r.Shadow.Virtual.Cache", 0.0),
        ("r.Shadow.Virtual.SMRT.RayCountDirectional", 16.0),
        ("r.Shadow.Virtual.SMRT.SamplesPerRayDirectional", 8.0),
        ("r.Shadow.Virtual.SMRT.RayCountLocal", 16.0),
        ("r.Shadow.Virtual.SMRT.SamplesPerRayLocal", 8.0),
        ("r.Shadow.CSM.MaxCascades", 10.0),
        ("r.Shadow.MaxCSMResolution", 4096.0),
        ("r.Shadow.DistanceScale", 2.0),
        ("r.Shadow.TransitionScale", 2.0),
    )
    disable_depth_of_field: bool = True
    disable_depth_of_field_cvars: Tuple[Tuple[str, float], ...] = (
        ("r.DepthOfFieldQuality", 0.0),
    )
    apply_clean_snapshot_cvars: bool = False
    clean_snapshot_cvars: Tuple[Tuple[str, float], ...] = (
        ("r.AntiAliasingMethod", 1.0),
        ("r.DefaultFeature.MotionBlur", 0.0),
        ("r.MotionBlurQuality", 0.0),
        ("r.MotionBlur.HalfResGather", 0.0),
        ("r.MotionBlurSeparable", 0.0),
        ("r.TemporalAA.Quality", 0.0),
        ("r.TSR.History.ScreenPercentage", 100.0),
        ("r.TSR.History.UpdateQuality", 0.0),
        ("r.TSR.ShadingRejection.Flickering", 0.0),
    )


@dataclass
class SourceImportConfig:
    enabled: bool = True
    character_source_dir: str = "./external_assets/characters"
    animation_source_dir: str = "./external_assets/actions"
    character_destination_root: str = "/Game/DatasetImported/Characters"
    animation_destination_root: str = "/Game/DatasetImported/Animations"
    preferred_shared_skeleton_asset: str = "/Game/characters/Ch33_nonPBR_Skeleton"
    preferred_base_character_fbx: str = "Ch33_nonPBR.fbx"
    replace_existing_assets: bool = False
    import_materials: bool = True
    import_textures: bool = True
    create_physics_asset: bool = False


@dataclass
class PostProcessConfig:
    enabled: bool = False
    enable_render_postprocess_pipeline: bool = False
    enable_cross_scene_postprocess_pipeline: bool = False
    max_background_scene_postprocesses: int = 1
    keep_rendered_source_sequences_until_scene_finalize: bool = True
    host_python_executable: str = "python"
    ffmpeg_executable: str = "ffmpeg"
    ffprobe_executable: str = "ffprobe"
    script_path: Optional[str] = None
    rgb_crf: int = 18
    rgb_pixel_format: str = "yuv420p"
    stereo_camera_indices: Tuple[int, int] = (0, 1)
    raw_pose_file_name: str = "raw_pose_data.json"
    trajectory_file_name: str = "trajectory.json"
    baseline_file_name: str = "baseline.json"
    delete_depth_preview_png: bool = True
    depth_archive_format: str = "fp32_npz"
    depth_roundtrip_validation_mode: str = "sample"
    depth_roundtrip_validation_sample_count: int = 3
    depth_meters_per_unit: float = 0.1
    depth_png_scratch_root: str = ""
    depth_png_compression: int = 1
    depth_ffv1_level: int = 3
    depth_ffmpeg_threads: int = 8
    depth_ffmpeg_slices: int = 16
    depth_parallel_encode_workers: int = 6
    parallel_camera_workers: int = 2
    depth_keep_scratch_png_on_failure: bool = True
    subprocess_timeout_seconds: int = 1800
    strict: bool = False


@dataclass
class EngineConfig:
    map_candidates: List[str] = field(default_factory=list)
    map_scene_quotas: Optional[List[int]] = None
    preferred_first_map: Optional[str] = None
    preferred_map_order: List[str] = field(default_factory=list)
    promote_current_editor_map: bool = True
    character_mesh_candidates: List[str] = field(default_factory=list)
    character_mesh_excluded_paths: List[str] = field(default_factory=list)
    animation_candidates: List[str] = field(default_factory=list)
    character_discovery_roots: List[str] = field(default_factory=list)
    animation_discovery_roots: List[str] = field(default_factory=list)
    sequence_package_root: str = "/Game/Cinematics/AutonomousDataset"
    scenes_per_map: int = 15
    total_scene_limit: Optional[int] = None
    round_robin_maps: bool = False
    max_scene_generation_attempts: int = 40
    max_render_retries_per_scene: int = 3
    skip_scene_on_max_render_retries: bool = False
    skip_maps_on_scene_build_failure: bool = True
    delete_temporary_assets_after_render: bool = True
    delete_spawned_actors_after_render: bool = True
    random_seed: Optional[int] = None
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    camera_rig: CameraRigConfig = field(default_factory=CameraRigConfig)
    spawn: SpawnConfig = field(default_factory=SpawnConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    source_import: SourceImportConfig = field(default_factory=SourceImportConfig)
    postprocess: PostProcessConfig = field(default_factory=PostProcessConfig)


_PREFERRED_DEFAULT_MAP_CANDIDATES = [
    "/Game/AssetsvilleTown/Maps/Demonstration",
    "/Game/Car_Dealer/Maps/Demo",
    "/Game/UtopianCity/Maps/UtopianCityDemoMap",
    "/Game/ProceduralNtr_vol2/maps/Demo_Scene",
    "/Game/RestaurantScene/Maps/Showcase",
    "/Game/OWD_Yucca_Pack/Maps/Scene",
    "/Game/UndergroundSciFi/Maps/DemoMap3",
    "/Game/UndergroundSciFi/Maps/UndergroundSciFi_Demo",
    "/Game/AbandonedPowerPlant/Maps/PowerPlant",
    "/Game/Downtown_West/Maps/Demo_Environment",
    "/Game/GeunjeongjeonComplex/Map/Demo_Geunjeongjeon",
    "/Game/JapaneseStyleRoom/Levels/Map_Day",
    "/Game/Modular_Scifi_Mechanic_Base/Map/Map",
    "/Game/Scene_Bazaar_Vol1/Maps/Historic_Bazaar_Vol1",
    "/Game/Scene_Saloon/Maps/Historic_Saloon",
    "/Game/Scene_UnfinishedBuilding/Maps/Industrial_UnfinishedBuilding",
    "/Game/Scene_Warehouse/Maps/Industrial_Warehouse",
]

_DEFAULT_EXCLUDED_CHARACTER_MESH_PATHS = [
    "/Game/DatasetImported/Characters/Remy/SK_Remy",
]

_AUTO_MAP_EXCLUDED_PATH_PARTS = {
    "PackedLevels",
    "Sub-Levels",
}

_AUTO_MAP_EXCLUDED_NAME_TOKENS = (
    "overview",
    "preview",
    "showroom",
    "breakdown",
    "lighting",
    "asset_overview",
    "asset_showcase",
    "example",
)

_AUTO_MAP_EXCLUDED_PATH_PREFIXES = (
    "/game/paragonprops",
)


def is_auto_excluded_map_name(map_name: str) -> bool:
    normalized_map_name = str(map_name).strip().lower()
    if not normalized_map_name:
        return False
    return any(token in normalized_map_name for token in _AUTO_MAP_EXCLUDED_NAME_TOKENS)


def is_auto_excluded_map_path(map_path: str) -> bool:
    normalized_map_path = _normalize_asset_path(str(map_path).strip()).lower()
    if not normalized_map_path:
        return False
    map_name = normalized_map_path.rstrip("/").split("/")[-1]
    if is_auto_excluded_map_name(map_name):
        return True
    return any(
        normalized_map_path.startswith(prefix)
        for prefix in _AUTO_MAP_EXCLUDED_PATH_PREFIXES
    )


def discover_default_map_candidates() -> List[str]:
    project_content_root = _project_content_root()
    discovered_candidates = []
    seen = set()

    for preferred_map_path in _PREFERRED_DEFAULT_MAP_CANDIDATES:
        normalized_map_path = _normalize_asset_path(preferred_map_path)
        if is_auto_excluded_map_path(normalized_map_path):
            continue
        if normalized_map_path in seen:
            continue
        discovered_candidates.append(normalized_map_path)
        seen.add(normalized_map_path)

    if not os.path.isdir(project_content_root):
        return discovered_candidates

    for current_root, _dir_names, file_names in os.walk(project_content_root):
        normalized_root = current_root.replace("\\", "/")
        if any(f"/{excluded_part}/" in f"{normalized_root}/" for excluded_part in _AUTO_MAP_EXCLUDED_PATH_PARTS):
            continue

        for file_name in sorted(file_names):
            if not file_name.lower().endswith(".umap"):
                continue

            map_stem = os.path.splitext(file_name)[0]
            if is_auto_excluded_map_name(map_stem):
                continue

            asset_relative_path = os.path.relpath(
                os.path.join(current_root, file_name),
                project_content_root,
            )
            asset_relative_path = asset_relative_path.replace("\\", "/")
            asset_path = _normalize_asset_path("/Game/" + os.path.splitext(asset_relative_path)[0])
            if is_auto_excluded_map_path(asset_path):
                continue
            if asset_path in seen:
                continue
            seen.add(asset_path)
            discovered_candidates.append(asset_path)

    return discovered_candidates

_LOOP_ANIMATION_WHITELIST_JSON_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "loop_animation_whitelist.json",
)


def _normalize_asset_path(asset_path: str) -> str:
    if "." in asset_path:
        return asset_path.split(".", 1)[0]
    return asset_path


DEFAULT_MAP_CANDIDATES = discover_default_map_candidates()
_PREFERRED_DEFAULT_MAP_CANDIDATE_SET = {
    _normalize_asset_path(map_path) for map_path in _PREFERRED_DEFAULT_MAP_CANDIDATES
}
NEWLY_DISCOVERED_DEFAULT_MAP_CANDIDATES = [
    map_path for map_path in DEFAULT_MAP_CANDIDATES if map_path not in _PREFERRED_DEFAULT_MAP_CANDIDATE_SET
]


def load_loop_animation_whitelist_paths() -> Tuple[str, ...]:
    if not os.path.isfile(_LOOP_ANIMATION_WHITELIST_JSON_PATH):
        return ()

    try:
        with open(_LOOP_ANIMATION_WHITELIST_JSON_PATH, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return ()

    raw_paths = []
    if isinstance(payload, dict):
        raw_paths = payload.get("animation_paths", []) or []
    elif isinstance(payload, list):
        raw_paths = payload

    normalized_paths = []
    seen = set()
    for raw_path in raw_paths:
        normalized_path = _normalize_asset_path(str(raw_path).strip())
        if not normalized_path or normalized_path in seen:
            continue
        seen.add(normalized_path)
        normalized_paths.append(normalized_path)
    return tuple(normalized_paths)


def build_default_config() -> EngineConfig:
    config = EngineConfig(
        map_candidates=list(DEFAULT_MAP_CANDIDATES),
        preferred_map_order=list(NEWLY_DISCOVERED_DEFAULT_MAP_CANDIDATES),
        character_mesh_candidates=[
            "/Game/characters/Ch33_nonPBR",
        ],
        character_mesh_excluded_paths=list(_DEFAULT_EXCLUDED_CHARACTER_MESH_PATHS),
        animation_candidates=[
            "/Game/DatasetImported/Animations/AN_Arm_Stretching",
            "/Game/DatasetImported/Animations/AN_Arm_Stretching_1",
            "/Game/DatasetImported/Animations/AN_Block_With_Rifle",
            "/Game/DatasetImported/Animations/AN_Brooklyn_Uprock",
            "/Game/DatasetImported/Animations/AN_Brutal_Assassination_1",
            "/Game/DatasetImported/Animations/AN_Boxing",
            "/Game/DatasetImported/Animations/AN_Cards",
            "/Game/DatasetImported/Animations/AN_Dismissing_Gesture",
            "/Game/DatasetImported/Animations/AN_Dig_And_Plant_Seeds",
            "/Game/DatasetImported/Animations/AN_Female_Dance_Pose",
            "/Game/DatasetImported/Animations/AN_Fist_Fight_B_1",
            "/Game/DatasetImported/Animations/AN_Flair",
            "/Game/DatasetImported/Animations/AN_Floating",
            "/Game/DatasetImported/Animations/AN_Golf_Bad_Shot",
            "/Game/DatasetImported/Animations/AN_Golf_Chip",
            "/Game/DatasetImported/Animations/AN_Hip_Hop_Dancing",
            "/Game/DatasetImported/Animations/AN_Joyful_Jump",
            "/Game/DatasetImported/Animations/AN_Kettlebell_Swing",
            "/Game/DatasetImported/Animations/AN_Light_Hit_To_Head",
            "/Game/DatasetImported/Animations/AN_Old_Man_Idle",
            "/Game/DatasetImported/Animations/AN_Petting_Animal",
            "/Game/DatasetImported/Animations/AN_Pistol_Kneeling_Idle",
            "/Game/DatasetImported/Animations/AN_Pontera",
            "/Game/DatasetImported/Animations/AN_Praying",
            "/Game/DatasetImported/Animations/AN_Silly_Dancing",
            "/Game/DatasetImported/Animations/AN_Skinning_Test",
            "/Game/DatasetImported/Animations/AN_Standing_Greeting",
            "/Game/DatasetImported/Animations/AN_Taunt",
            "/Game/DatasetImported/Animations/AN_Talking_At_Watercooler",
            "/Game/DatasetImported/Animations/AN_Wave_Hip_Hop_Dance",
            "/Game/DatasetImported/Animations/AN_Zombie_Headbutt",
            "/Game/characters/Golf_Bad_Shot",
        ],
        character_discovery_roots=[
            "/Game/characters",
        ],
        animation_discovery_roots=[
            "/Game/characters",
            "/Game/DatasetImported/Animations",
        ],
    )
    config.spawn.allow_looping_seamless_animations = True
    config.spawn.require_loop_whitelist_membership = True
    config.spawn.loop_animation_whitelist_paths = load_loop_animation_whitelist_paths()
    config.spawn.animation_name_allowlist_substrings = (
        "an_arm_stretching",
        "an_arm_stretching_1",
        "an_block_with_rifle",
        "an_brooklyn_uprock",
        "an_brutal_assassination_1",
        "an_boxing",
        "an_cards",
        "an_dig_and_plant_seeds",
        "an_dismissing_gesture",
        "an_female_dance_pose",
        "an_fist_fight_b_1",
        "an_flair",
        "an_floating",
        "an_golf_bad_shot",
        "an_golf_chip",
        "an_hip_hop_dancing",
        "an_joyful_jump",
        "an_kettlebell_swing",
        "an_light_hit_to_head",
        "an_old_man_idle",
        "an_petting_animal",
        "an_pistol_kneeling_idle",
        "an_pontera",
        "an_praying",
        "an_silly_dancing",
        "an_skinning_test",
        "an_standing_greeting",
        "an_taunt",
        "an_talking_at_watercooler",
        "an_wave_hip_hop_dance",
        "an_zombie_headbutt",
        "golf_bad_shot",
    )
    config.spawn.animation_name_blocklist_substrings = tuple(
        list(config.spawn.animation_name_blocklist_substrings)
        + [
            "jumping_down",
        ]
    )
    config.spawn.loop_animation_name_blocklist_substrings = (
        "walk_strafe_left",
        "standing_cover_turn",
        "run_to_rolling",
        "an_jump",
        "cover_to_stand",
        "backward_right_turn",
    )
    config.spawn.hold_last_frame_animation_name_substrings = (
        "an_brutal_assassination_1",
        "an_fist_fight_b_1",
    )
    return config
