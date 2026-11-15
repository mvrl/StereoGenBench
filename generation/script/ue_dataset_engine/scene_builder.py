from dataclasses import dataclass, replace
import json
import math
import os
import re
import time
from typing import List, Optional, Tuple

import unreal

from ue_dataset_engine.asset_utils import map_name_aliases, normalize_asset_path, sanitize_identifier
from ue_dataset_engine.config import EngineConfig
from ue_dataset_engine.models import (
    CameraRigPose,
    CharacterAnimationSet,
    SpawnedCameraRig,
    SpawnedCharacter,
    TrajectoryComparisonPose,
)

_HIT_RESULT_DIAGNOSTIC_EMITTED = False
_LANDMARK_CACHE = {}
_CAMERA_REJECTION_STATS_LOG_COUNTS = {}
_BETA_GROUND_TRACE_GRID_CACHE = {}
_GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE: Optional[dict] = None
_GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE_PATH: str = ""
_GLOBAL_CAMERA_TRAJECTORY_LIBRARY_INDEX: Tuple[Tuple[str, str], ...] = ()


def clear_map_caches() -> None:
    global _HIT_RESULT_DIAGNOSTIC_EMITTED, _SPAWN_POINT_REGISTRY_CACHE
    _HIT_RESULT_DIAGNOSTIC_EMITTED = False
    _LANDMARK_CACHE.clear()
    _CAMERA_REJECTION_STATS_LOG_COUNTS.clear()
    _BETA_GROUND_TRACE_GRID_CACHE.clear()
    _SPAWN_POINT_REGISTRY_CACHE = None


_SPAWN_POINT_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "spawn_point_registry.json",
)
_SPAWN_POINT_REGISTRY_CACHE: Optional[dict] = None


def _load_spawn_point_registry() -> dict:
    global _SPAWN_POINT_REGISTRY_CACHE
    if _SPAWN_POINT_REGISTRY_CACHE is not None:
        return _SPAWN_POINT_REGISTRY_CACHE

    if not os.path.isfile(_SPAWN_POINT_REGISTRY_PATH):
        _SPAWN_POINT_REGISTRY_CACHE = {}
        return _SPAWN_POINT_REGISTRY_CACHE

    try:
        with open(_SPAWN_POINT_REGISTRY_PATH, "r", encoding="utf-8") as handle:
            _SPAWN_POINT_REGISTRY_CACHE = json.load(handle)
    except Exception:
        _SPAWN_POINT_REGISTRY_CACHE = {}
    return _SPAWN_POINT_REGISTRY_CACHE


def reload_spawn_point_registry() -> dict:
    global _SPAWN_POINT_REGISTRY_CACHE
    _SPAWN_POINT_REGISTRY_CACHE = None
    return _load_spawn_point_registry()


def _registry_entry_for_map(
    map_path: str = "",
    map_name: str = "",
):
    registry = _load_spawn_point_registry()
    maps_section = registry.get("maps") or {}

    normalized_map_path = normalize_asset_path(map_path)
    normalized_map_name = str(map_name or "").strip().lower()

    for _key, entry in maps_section.items():
        entry_paths = [
            normalize_asset_path(p).lower()
            for p in (entry.get("map_paths") or [])
        ]
        key_lower = str(_key).strip().lower()

        matched = False
        if normalized_map_path and normalized_map_path.lower() in entry_paths:
            matched = True
        elif normalized_map_name and (
            normalized_map_name == key_lower
            or key_lower in normalized_map_name
            or normalized_map_name in key_lower
        ):
            matched = True

        if not matched:
            continue

        return entry

    return None


def _coerce_spawn_locations(raw_locations) -> Tuple[Tuple[float, float, float], ...]:
    locations = []
    for loc in raw_locations or ():
        if isinstance(loc, (list, tuple)) and len(loc) >= 3:
            locations.append((float(loc[0]), float(loc[1]), float(loc[2])))
    return tuple(locations)


def _registry_spawn_selection_for_map(
    map_path: str = "",
    map_name: str = "",
    scene_index: Optional[int] = None,
    build_attempt: Optional[int] = None,
):
    entry = _registry_entry_for_map(map_path, map_name)
    if not entry:
        return {
            "mode": "",
            "locations": (),
            "layer_name": "",
            "layer_index": -1,
            "layer_count": 0,
            "max_ground_delta_cm": None,
            "shuffle_preferred_spawn_locations": None,
        }

    fixed_locations = _coerce_spawn_locations(entry.get("fixed_spawn_locations_cm") or ())
    if fixed_locations:
        return {
            "mode": "fixed",
            "locations": fixed_locations,
            "layer_name": "",
            "layer_index": -1,
            "layer_count": 0,
            "max_ground_delta_cm": entry.get("max_ground_delta_cm"),
            "shuffle_preferred_spawn_locations": None,
            "cycle_fixed_spawn_locations_per_scene": entry.get("cycle_fixed_spawn_locations_per_scene"),
            "respect_fixed_spawn_location_z": entry.get("respect_fixed_spawn_location_z"),
            "trust_fixed_spawn_ground_height": entry.get("trust_fixed_spawn_ground_height"),
            "bypass_fixed_spawn_validation": entry.get("bypass_fixed_spawn_validation"),
            "validate_grounded_reachable_spawn_location": entry.get("validate_grounded_reachable_spawn_location"),
            "reject_actor_ground_snap_without_mesh_support": entry.get("reject_actor_ground_snap_without_mesh_support"),
            "reject_initial_floor_trace_failure": entry.get("reject_initial_floor_trace_failure"),
        }

    raw_layers = entry.get("preferred_spawn_layers_cm") or ()
    layers = []
    for raw_layer in raw_layers:
        if not isinstance(raw_layer, dict):
            continue
        layer_locations = _coerce_spawn_locations(raw_layer.get("locations_cm") or raw_layer.get("locations") or ())
        if not layer_locations:
            continue
        layers.append(
            {
                "name": str(raw_layer.get("name") or f"layer_{len(layers):02d}"),
                "locations": layer_locations,
                "max_ground_delta_cm": raw_layer.get("max_ground_delta_cm"),
            }
        )

    if layers:
        layer_count = len(layers)
        base_index = (max(1, int(scene_index or 1)) - 1) % layer_count
        attempts_per_layer = max(
            1,
            int(entry.get("layer_attempts_before_fallback") or 4),
        )
        fallback_index_offset = max(0, int(build_attempt or 1) - 1) // attempts_per_layer
        selected_index = (base_index + fallback_index_offset) % layer_count
        selected_layer = layers[selected_index]
        return {
            "mode": "preferred",
            "locations": tuple(selected_layer["locations"]),
            "layer_name": str(selected_layer["name"]),
            "layer_index": selected_index,
            "layer_count": layer_count,
            "max_ground_delta_cm": selected_layer.get("max_ground_delta_cm"),
            "shuffle_preferred_spawn_locations": entry.get("shuffle_preferred_spawn_locations"),
        }

    locations = _coerce_spawn_locations(entry.get("preferred_spawn_locations_cm") or ())
    if locations:
        return {
            "mode": "preferred",
            "locations": locations,
            "layer_name": "",
            "layer_index": -1,
            "layer_count": 0,
            "max_ground_delta_cm": entry.get("max_ground_delta_cm"),
            "shuffle_preferred_spawn_locations": entry.get("shuffle_preferred_spawn_locations"),
        }

    return {
        "mode": "",
        "locations": (),
        "layer_name": "",
        "layer_index": -1,
        "layer_count": 0,
        "max_ground_delta_cm": None,
        "shuffle_preferred_spawn_locations": None,
    }


def _apply_spawn_point_registry(
    config: EngineConfig,
    map_path: str = "",
    map_name: str = "",
    scene_index: Optional[int] = None,
    build_attempt: Optional[int] = None,
) -> EngineConfig:
    spawn_selection = _registry_spawn_selection_for_map(map_path, map_name, scene_index, build_attempt)
    registry_locations = tuple(spawn_selection.get("locations") or ())
    if not registry_locations:
        return config

    spawn_mode = str(spawn_selection.get("mode") or "preferred").strip().lower()
    if spawn_mode == "fixed":
        spawn_kwargs = {
            "fixed_spawn_locations_cm": registry_locations,
            "preferred_spawn_locations_cm": (),
        }
        for option_name in (
            "cycle_fixed_spawn_locations_per_scene",
            "respect_fixed_spawn_location_z",
            "trust_fixed_spawn_ground_height",
            "bypass_fixed_spawn_validation",
            "validate_grounded_reachable_spawn_location",
            "reject_actor_ground_snap_without_mesh_support",
            "reject_initial_floor_trace_failure",
        ):
            option_value = spawn_selection.get(option_name)
            if option_value is not None:
                spawn_kwargs[option_name] = bool(option_value)
        try:
            unreal.log(
                "[DatasetEngine] Registry fixed spawn selected | "
                f"map={map_name or map_path} | scene_index={scene_index} | "
                f"locations={len(registry_locations)} | "
                f"bypass_validation={bool(spawn_kwargs.get('bypass_fixed_spawn_validation', False))}"
            )
        except Exception:
            pass
    else:
        existing = tuple(getattr(config.spawn, "preferred_spawn_locations_cm", ()) or ())
        merged = registry_locations + tuple(
            loc for loc in existing if loc not in registry_locations
        )
        spawn_kwargs = {
            "preferred_spawn_locations_cm": merged,
        }
    max_ground_delta_cm = spawn_selection.get("max_ground_delta_cm")
    if max_ground_delta_cm is not None:
        try:
            spawn_kwargs["preferred_spawn_max_ground_delta_cm"] = max(
                float(max_ground_delta_cm),
                float(getattr(config.spawn, "preferred_spawn_max_ground_delta_cm", 0.0)),
            )
        except Exception:
            pass
    shuffle_preferred_spawn_locations = spawn_selection.get("shuffle_preferred_spawn_locations")
    if shuffle_preferred_spawn_locations is not None:
        spawn_kwargs["shuffle_preferred_spawn_locations"] = bool(shuffle_preferred_spawn_locations)

    if spawn_selection.get("layer_count"):
        try:
            unreal.log(
                "[DatasetEngine] Registry spawn layer selected | "
                f"map={map_name or map_path} | scene_index={scene_index} | build_attempt={build_attempt} | "
                f"layer={spawn_selection.get('layer_name')} "
                f"({int(spawn_selection.get('layer_index', -1)) + 1}/{int(spawn_selection.get('layer_count', 0))}) | "
                f"locations={len(registry_locations)}"
            )
        except Exception:
            pass

    return replace(
        config,
        spawn=replace(
            config.spawn,
            **spawn_kwargs,
        ),
    )


_TRAJECTORY_BANK_VERSION = 1
_UPRIGHT_MESH_ROTATION_CANDIDATES_DEG: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    (90.0, 0.0, 0.0),
    (-90.0, 0.0, 0.0),
    (180.0, 0.0, 0.0),
    (0.0, 0.0, 90.0),
    (0.0, 0.0, -90.0),
    (0.0, 0.0, 180.0),
    (90.0, 0.0, 90.0),
    (90.0, 0.0, -90.0),
    (-90.0, 0.0, 90.0),
    (-90.0, 0.0, -90.0),
    (180.0, 0.0, 90.0),
    (180.0, 0.0, -90.0),
)
_HISTORIC_SALOON_FIXED_SPAWN_LOCATIONS_CM: Tuple[Tuple[float, float, float], ...] = (
    (8178.5, 425.33, 353.69),
    (8273.8, 1771.1, 353.69),
)
_UNDERGROUND_SCIFI_PREFERRED_SPAWN_LOCATIONS_CM: Tuple[Tuple[float, float, float], ...] = (
    (3550.0, -440.0, 100.0),
    (4080.0, -1300.0, 100.0),
    (1800.0, 600.0, -200.0),
    (600.0, 0.0, 100.0),
    (-2300.0, 1950.0, 250.0),
)
_INDUSTRIAL_UNFINISHED_PREFERRED_SPAWN_LOCATIONS_CM: Tuple[Tuple[float, float, float], ...] = (
    (5581.4, -1469.0, 6.6989),
    (5723.6, 1472.3, 17.6270),
    (5281.8, 1532.6, 5.6283),
    (5736.8, -1671.0, 12.2250),
)
_CAR_DEALER_ALLOWED_SPAWN_POLYGON_CM: Tuple[Tuple[float, float, float], ...] = (
    (-160.94, 5207.70, 100.28),
    (1941.90, 5207.70, 100.28),
    (1943.30, 1207.70, 100.28),
    (-162.60, 164.79, 100.00),
)
_CAR_DEALER_MAX_SPAWN_HEIGHT_Z_CM: float = 658.68042
_CAR_DEALER_FORBIDDEN_XY_REGIONS_CM: Tuple[Tuple[float, float, float, float], ...] = (
    (210.0, 4610.0, 290.0, 4690.0),
)
_JAPANESE_STYLE_ROOM_PREFERRED_SPAWN_RECT_CORNERS_CM: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = (
    (-343.9, -310.9, 0.0),
    (273.61, 171.8, 0.0),
)
_JAPANESE_STYLE_ROOM_GROUND_LEVEL_MAX_DELTA_CM: float = 24.0
_JAPANESE_STYLE_ROOM_FORBIDDEN_XY_REGIONS_CM: Tuple[Tuple[float, float, float, float], ...] = (
    (-50.70, -210.6, 178.75, 30.365),
)
_JAPANESE_STYLE_ROOM_ALLOWED_ANIMATION_TOKENS: Tuple[str, ...] = (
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
_JAPANESE_STYLE_ROOM_BLOCKED_ANIMATION_TOKENS: Tuple[str, ...] = (
    "roll",
    "catwalk",
)
_INDUSTRIAL_UNFINISHED_BRIGHTNESS_CAMERA_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)
_LOOP_SEAM_POSE_LANDMARK_NAMES: Tuple[str, ...] = (
    "head",
    "chest",
    "left_elbow",
    "left_hand",
    "right_elbow",
    "right_hand",
    "left_knee",
    "left_foot",
    "right_knee",
    "right_foot",
)


@dataclass
class _HemisphereCameraCandidate:
    frame: int
    source_frame: int
    location: object
    rotation: object
    focus_point: object
    azimuth_deg: float
    elevation_deg: float
    distance_cm: float
    height_cm: float
    frontal_alignment: float
    eye_level_score: float


@dataclass
class _TrajectoryBankAnchor:
    source_frame: int
    output_frame: int
    azimuth_deg: float
    elevation_deg: float
    distance_cm: float


@dataclass
class _TrajectoryBankEntry:
    anchors: List[_TrajectoryBankAnchor]
    generation_focal_length_mm: float = 0.0
    rank: int = 0


@dataclass
class _TrajectoryVariant:
    base_poses: List[CameraRigPose]
    candidate_path: List[_HemisphereCameraCandidate]
    source: str = "live"
    rank: int = 0
    trajectory_key: str = ""


@dataclass
class _TrajectoryVariantValidationResult:
    selected_variant: _TrajectoryVariant
    base_poses: List[CameraRigPose]
    dense_camera_pose_sets: List[List[CameraRigPose]]
    adjacent_baselines_cm: List[float]
    cumulative_offsets_cm: List[float]


@dataclass(frozen=True)
class _TrajectoryMotionSummary:
    axis_scores: Tuple[float, float, float]
    lateral_presence_score: float
    lateral_share: float
    orbit_mix_score: float
    active_axis_count: int
    start_azimuth_bucket: int
    end_azimuth_bucket: int
    lateral_direction_bucket: int
    dominant_axis_index: int
    lateral_share_bucket: int


def get_editor_world() -> object:
    editor_subsystem = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    return editor_subsystem.get_editor_world()


def build_spawn_config_for_map(
    config: EngineConfig,
    map_path: str = "",
    map_name: str = "",
    scene_index: Optional[int] = None,
    build_attempt: Optional[int] = None,
) -> EngineConfig:
    config = _build_hardcoded_spawn_config_for_map(config, map_path, map_name, scene_index)
    if bool(getattr(config.spawn, "apply_spawn_point_registry_overrides", True)):
        config = _apply_spawn_point_registry(config, map_path, map_name, scene_index, build_attempt)
    try:
        config._active_map_path = str(map_path or "")
        config._active_map_name = str(map_name or "")
    except Exception:
        pass
    return config


def _build_hardcoded_spawn_config_for_map(
    config: EngineConfig,
    map_path: str = "",
    map_name: str = "",
    scene_index: Optional[int] = None,
) -> EngineConfig:
    if _is_car_dealer_map(map_path, map_name):
        return replace(
            config,
            spawn=replace(
                config.spawn,
                preferred_spawn_locations_cm=_build_polygon_spawn_grid(
                    _CAR_DEALER_ALLOWED_SPAWN_POLYGON_CM,
                    divisions_x=6,
                    divisions_y=10,
                ),
                preferred_spawn_jitter_radius_cm=min(
                    float(getattr(config.spawn, "preferred_spawn_jitter_radius_cm", 900.0)),
                    180.0,
                ),
                preferred_spawn_attempts_per_location=max(
                    int(getattr(config.spawn, "preferred_spawn_attempts_per_location", 8)),
                    10,
                ),
                preferred_spawn_max_ground_delta_cm=max(
                    32.0,
                    float(getattr(config.spawn, "preferred_spawn_max_ground_delta_cm", 0.0)),
                ),
                allowed_xy_polygon_cm=tuple(
                    (float(point[0]), float(point[1]))
                    for point in _CAR_DEALER_ALLOWED_SPAWN_POLYGON_CM
                ),
                forbidden_xy_regions_cm=tuple(config.spawn.forbidden_xy_regions_cm)
                + _CAR_DEALER_FORBIDDEN_XY_REGIONS_CM,
                forbidden_spawn_region_margin_cm=max(
                    float(getattr(config.spawn, "forbidden_spawn_region_margin_cm", 18.0)),
                    18.0,
                ),
                max_spawn_height_z_cm=float(_CAR_DEALER_MAX_SPAWN_HEIGHT_Z_CM),
                nav_search_radius_cm=max(250.0, min(float(config.spawn.nav_search_radius_cm), 420.0)),
                max_spawn_attempts=max(config.spawn.max_spawn_attempts, 140),
                max_character_setup_attempts=max(config.spawn.max_character_setup_attempts, 12),
            ),
            camera_rig=replace(
                config.camera_rig,
                inward_facing_region_xy_polygon_cm=tuple(
                    (float(point[0]), float(point[1]))
                    for point in _CAR_DEALER_ALLOWED_SPAWN_POLYGON_CM
                ),
                inward_facing_min_alignment=max(
                    0.22,
                    float(getattr(config.camera_rig, "inward_facing_min_alignment", 0.0)),
                ),
            ),
        )

    if _is_historic_saloon_map(map_path, map_name):
        explicit_fixed_spawn_locations_cm = tuple(
            getattr(config.spawn, "fixed_spawn_locations_cm", ()) or ()
        )
        return replace(
            config,
            spawn=replace(
                config.spawn,
                fixed_spawn_locations_cm=(
                    explicit_fixed_spawn_locations_cm
                    if explicit_fixed_spawn_locations_cm
                    else _HISTORIC_SALOON_FIXED_SPAWN_LOCATIONS_CM
                ),
                respect_fixed_spawn_location_z=True,
                trust_fixed_spawn_ground_height=True,
                max_spawn_attempts=max(config.spawn.max_spawn_attempts, 16),
                max_character_setup_attempts=max(config.spawn.max_character_setup_attempts, 12),
            ),
            camera_rig=replace(
                config.camera_rig,
                fixed_azimuth_deg=0.0,
                azimuth_step_min_deg=0.0,
                azimuth_step_max_deg=0.0,
                focus_xy_jitter_cm=0.0,
            ),
        )

    if _is_japanese_style_room_map(map_path, map_name):
        prefer_ground_level_spawn = _prefer_ground_level_spawn_for_scene(scene_index)
        return replace(
            config,
            spawn=replace(
                config.spawn,
                preferred_spawn_locations_cm=_build_rectangular_spawn_grid(
                    _JAPANESE_STYLE_ROOM_PREFERRED_SPAWN_RECT_CORNERS_CM[0],
                    _JAPANESE_STYLE_ROOM_PREFERRED_SPAWN_RECT_CORNERS_CM[1],
                    divisions_x=5,
                    divisions_y=5,
                ),
                preferred_spawn_jitter_radius_cm=90.0,
                preferred_spawn_attempts_per_location=max(
                    int(getattr(config.spawn, "preferred_spawn_attempts_per_location", 8)),
                    10,
                ),
                preferred_spawn_max_ground_delta_cm=(
                    max(
                        _JAPANESE_STYLE_ROOM_GROUND_LEVEL_MAX_DELTA_CM,
                        float(getattr(config.spawn, "preferred_spawn_max_ground_delta_cm", 0.0)),
                    )
                    if prefer_ground_level_spawn
                    else 0.0
                ),
                forbidden_xy_regions_cm=_JAPANESE_STYLE_ROOM_FORBIDDEN_XY_REGIONS_CM,
                forbidden_spawn_region_margin_cm=max(
                    float(getattr(config.spawn, "forbidden_spawn_region_margin_cm", 18.0)),
                    24.0,
                ),
                forbidden_pose_region_margin_cm=max(
                    float(getattr(config.spawn, "forbidden_pose_region_margin_cm", 10.0)),
                    16.0,
                ),
                forbidden_pose_region_use_actor_bounds=False,
                nav_search_radius_cm=max(config.spawn.nav_search_radius_cm, 250.0),
                max_spawn_attempts=max(config.spawn.max_spawn_attempts, 120),
                max_character_setup_attempts=max(config.spawn.max_character_setup_attempts, 12),
                max_ground_hover_cm=max(config.spawn.max_ground_hover_cm, 18.0),
                max_support_foot_hover_cm=max(config.spawn.max_support_foot_hover_cm, 18.0),
                body_ground_contact_surrogate_max_hover_cm=max(
                    float(getattr(config.spawn, "body_ground_contact_surrogate_max_hover_cm", 12.0)),
                    18.0,
                ),
                initial_ground_contact_surrogate_window_seconds=max(
                    float(getattr(config.spawn, "initial_ground_contact_surrogate_window_seconds", 0.12)),
                    0.35,
                ),
                initial_ground_contact_surrogate_max_hover_cm=max(
                    float(getattr(config.spawn, "initial_ground_contact_surrogate_max_hover_cm", 3.0)),
                    8.0,
                ),
                allow_looping_seamless_animations=False,
                pause_animation_before_future_validation_failure=True,
                pause_animation_lead_frames=max(
                    int(getattr(config.spawn, "pause_animation_lead_frames", 1)),
                    1,
                ),
                min_motion_frames_before_pause=min(
                    int(getattr(config.spawn, "min_motion_frames_before_pause", 8)),
                    8,
                ),
                animation_name_allowlist_substrings=_JAPANESE_STYLE_ROOM_ALLOWED_ANIMATION_TOKENS,
                animation_name_blocklist_substrings=_JAPANESE_STYLE_ROOM_BLOCKED_ANIMATION_TOKENS,
            ),
            camera_rig=replace(
                config.camera_rig,
                preferred_base_azimuth_candidates_deg=(180.0, 165.0, -165.0, 145.0, -145.0),
                preferred_base_azimuth_jitter_deg=4.0,
                focal_length_min_mm=max(24.0, float(config.camera_rig.focal_length_min_mm)),
                focal_length_max_mm=min(38.0, float(config.camera_rig.focal_length_max_mm)),
                orbit_distance_min_cm=max(100.0, float(config.camera_rig.orbit_distance_min_cm)),
                orbit_distance_max_cm=min(500.0, float(config.camera_rig.orbit_distance_max_cm)),
                orbit_elevation_min_deg=max(-32.0, float(config.camera_rig.orbit_elevation_min_deg)),
                orbit_elevation_max_deg=min(38.0, float(config.camera_rig.orbit_elevation_max_deg)),
                orbit_height_min_cm=max(35.0, float(config.camera_rig.orbit_height_min_cm)),
                orbit_height_max_cm=min(115.0, float(config.camera_rig.orbit_height_max_cm)),
                low_spawn_reference_z_cm=0.0,
                low_spawn_height_tolerance_cm=50.0,
                low_spawn_absolute_camera_z_max_cm=250.0,
                dense_interpolation_mode="orbit_cubic",
                dense_interpolation_tension=max(0.68, float(getattr(config.camera_rig, "dense_interpolation_tension", 0.62))),
                dense_orbit_curve_blend=max(0.82, float(getattr(config.camera_rig, "dense_orbit_curve_blend", 0.72))),
                azimuth_step_max_deg=min(28.0, float(config.camera_rig.azimuth_step_max_deg)),
                motion_pattern_strength=min(0.48, float(config.camera_rig.motion_pattern_strength)),
                motion_distance_wave_cm=min(38.0, float(config.camera_rig.motion_distance_wave_cm)),
                motion_height_wave_cm=min(26.0, float(config.camera_rig.motion_height_wave_cm)),
                motion_focus_tangent_wave_cm=min(16.0, float(config.camera_rig.motion_focus_tangent_wave_cm)),
                motion_focus_radial_wave_cm=min(9.0, float(config.camera_rig.motion_focus_radial_wave_cm)),
                distance_jitter_cm=min(30.0, float(config.camera_rig.distance_jitter_cm)),
                height_jitter_cm=min(18.0, float(config.camera_rig.height_jitter_cm)),
                large_motion_preference=max(0.56, float(getattr(config.camera_rig, "large_motion_preference", 0.50))),
                frontal_view_preference_weight=max(
                    1.05,
                    float(getattr(config.camera_rig, "frontal_view_preference_weight", 0.82)),
                ),
                eye_level_soft_limit_deg=min(28.0, float(getattr(config.camera_rig, "eye_level_soft_limit_deg", 34.0))),
                trajectory_motion_preference_quantile=max(
                    0.70,
                    float(getattr(config.camera_rig, "trajectory_motion_preference_quantile", 0.66)),
                ),
                trajectory_direction_consistency_weight=min(
                    0.58,
                    float(getattr(config.camera_rig, "trajectory_direction_consistency_weight", 0.82)),
                ),
                trajectory_motion_magnitude_weight=max(
                    0.16,
                    float(getattr(config.camera_rig, "trajectory_motion_magnitude_weight", 0.07)),
                ),
                trajectory_lateral_motion_weight=1.0,
                trajectory_depth_motion_weight=1.0,
                trajectory_vertical_motion_weight=1.0,
                trajectory_multi_axis_preference_weight=max(
                    0.24,
                    float(getattr(config.camera_rig, "trajectory_multi_axis_preference_weight", 0.18)),
                ),
                trajectory_motion_balance_weight=max(
                    0.18,
                    float(getattr(config.camera_rig, "trajectory_motion_balance_weight", 0.14)),
                ),
                min_motion_direction_alignment=min(
                    0.03,
                    float(getattr(config.camera_rig, "min_motion_direction_alignment", 0.12)),
                ),
                max_trajectory_hemisphere_angle_deg=max(
                    54.0,
                    float(getattr(config.camera_rig, "max_trajectory_hemisphere_angle_deg", 52.0)),
                ),
                max_start_end_rotation_delta_deg=min(
                    55.0,
                    float(getattr(config.camera_rig, "max_start_end_rotation_delta_deg", 62.0)),
                ),
                max_translation_per_frame_cm=min(
                    6.8,
                    float(getattr(config.camera_rig, "max_translation_per_frame_cm", 8.0)),
                ),
                max_yaw_delta_per_frame_deg=min(
                    1.15,
                    float(getattr(config.camera_rig, "max_yaw_delta_per_frame_deg", 1.6)),
                ),
                max_pitch_delta_per_frame_deg=min(
                    0.75,
                    float(getattr(config.camera_rig, "max_pitch_delta_per_frame_deg", 1.0)),
                ),
            ),
        )

    if _is_modular_scifi_mechanic_base_map(map_path, map_name):
        return replace(
            config,
            spawn=replace(
                config.spawn,
                preferred_spawn_jitter_radius_cm=min(
                    float(getattr(config.spawn, "preferred_spawn_jitter_radius_cm", 900.0)),
                    700.0,
                ),
                preferred_spawn_attempts_per_location=max(
                    int(getattr(config.spawn, "preferred_spawn_attempts_per_location", 8)),
                    12,
                ),
                preferred_spawn_max_ground_delta_cm=max(
                    420.0,
                    float(getattr(config.spawn, "preferred_spawn_max_ground_delta_cm", 0.0)),
                ),
                ground_hit_above_candidate_tolerance_cm=max(
                    700.0,
                    float(getattr(config.spawn, "ground_hit_above_candidate_tolerance_cm", 150.0)),
                ),
                nav_search_radius_cm=max(250.0, min(float(config.spawn.nav_search_radius_cm), 1200.0)),
                max_spawn_attempts=max(config.spawn.max_spawn_attempts, 140),
                max_character_setup_attempts=max(config.spawn.max_character_setup_attempts, 12),
            ),
        )

    if _is_underground_scifi_map(map_path, map_name):
        configured_preferred_spawn_locations = tuple(
            getattr(config.spawn, "preferred_spawn_locations_cm", ()) or ()
        )
        return replace(
            config,
            spawn=replace(
                config.spawn,
                preferred_spawn_locations_cm=(
                    configured_preferred_spawn_locations or _UNDERGROUND_SCIFI_PREFERRED_SPAWN_LOCATIONS_CM
                ),
                preferred_spawn_jitter_radius_cm=(
                    float(getattr(config.spawn, "preferred_spawn_jitter_radius_cm", 1200.0))
                    if configured_preferred_spawn_locations
                    else 1200.0
                ),
                preferred_spawn_attempts_per_location=max(
                    int(getattr(config.spawn, "preferred_spawn_attempts_per_location", 8)),
                    10,
                ),
                nav_search_radius_cm=max(config.spawn.nav_search_radius_cm, 6500.0),
                max_spawn_attempts=max(config.spawn.max_spawn_attempts, 140),
                max_character_setup_attempts=max(config.spawn.max_character_setup_attempts, 14),
            ),
            camera_rig=replace(
                config.camera_rig,
                baseline_distribution_mode="gaussian",
            ),
        )

    if _is_industrial_unfinished_map(map_path, map_name):
        return replace(
            config,
            spawn=replace(
                config.spawn,
                preferred_spawn_locations_cm=_INDUSTRIAL_UNFINISHED_PREFERRED_SPAWN_LOCATIONS_CM,
                preferred_spawn_jitter_radius_cm=min(
                    float(getattr(config.spawn, "preferred_spawn_jitter_radius_cm", 900.0)),
                    180.0,
                ),
                preferred_spawn_attempts_per_location=max(
                    int(getattr(config.spawn, "preferred_spawn_attempts_per_location", 8)),
                    12,
                ),
                preferred_spawn_max_ground_delta_cm=max(
                    24.0,
                    float(getattr(config.spawn, "preferred_spawn_max_ground_delta_cm", 0.0)),
                ),
                nav_search_radius_cm=max(250.0, min(config.spawn.nav_search_radius_cm, 600.0)),
                max_spawn_attempts=max(config.spawn.max_spawn_attempts, 120),
                max_character_setup_attempts=max(config.spawn.max_character_setup_attempts, 12),
            ),
            camera_rig=replace(
                config.camera_rig,
                focal_length_min_mm=max(18.0, float(config.camera_rig.focal_length_min_mm)),
                focal_length_max_mm=min(35.0, float(config.camera_rig.focal_length_max_mm)),
                aperture_fstop_max=min(4.0, float(config.camera_rig.aperture_fstop_max)),
                orbit_distance_min_cm=max(100.0, float(config.camera_rig.orbit_distance_min_cm)),
                orbit_distance_max_cm=min(500.0, float(config.camera_rig.orbit_distance_max_cm)),
                orbit_height_min_cm=max(35.0, float(config.camera_rig.orbit_height_min_cm)),
                orbit_height_max_cm=min(120.0, float(config.camera_rig.orbit_height_max_cm)),
                azimuth_step_max_deg=min(24.0, float(config.camera_rig.azimuth_step_max_deg)),
                motion_pattern_strength=min(0.5, float(config.camera_rig.motion_pattern_strength)),
                motion_distance_wave_cm=min(34.0, float(config.camera_rig.motion_distance_wave_cm)),
                motion_height_wave_cm=min(24.0, float(config.camera_rig.motion_height_wave_cm)),
                motion_focus_tangent_wave_cm=min(16.0, float(config.camera_rig.motion_focus_tangent_wave_cm)),
                motion_focus_radial_wave_cm=min(9.0, float(config.camera_rig.motion_focus_radial_wave_cm)),
                distance_jitter_cm=min(28.0, float(config.camera_rig.distance_jitter_cm)),
                height_jitter_cm=min(18.0, float(config.camera_rig.height_jitter_cm)),
                large_motion_preference=min(0.84, float(getattr(config.camera_rig, "large_motion_preference", 0.72))),
            ),
            render=replace(
                config.render,
                rgb_brightness_camera_indices=_INDUSTRIAL_UNFINISHED_BRIGHTNESS_CAMERA_INDICES,
                rgb_brightness_min_mean_luma=max(0.09, float(config.render.rgb_brightness_min_mean_luma)),
                rgb_brightness_min_non_dark_ratio=max(0.18, float(config.render.rgb_brightness_min_non_dark_ratio)),
                rgb_brightness_min_frame_mean_luma=max(0.08, float(config.render.rgb_brightness_min_frame_mean_luma)),
                rgb_brightness_min_frame_non_dark_ratio=max(
                    0.14,
                    float(config.render.rgb_brightness_min_frame_non_dark_ratio),
                ),
                rgb_brightness_min_passing_sample_count=max(
                    4,
                    int(config.render.rgb_brightness_min_passing_sample_count),
                ),
                rgb_brightness_dark_pixel_threshold=max(
                    24,
                    int(config.render.rgb_brightness_dark_pixel_threshold),
                ),
            ),
        )

    if not _is_utopian_city_map(map_path, map_name):
        return config

    # Utopian City has fewer clearly isolated walkable pockets than the other demo maps, so allow
    # more candidate probes and slightly looser grounding/overlap tolerances only for that map.
    return replace(
        config,
        spawn=replace(
            config.spawn,
            nav_search_radius_cm=max(config.spawn.nav_search_radius_cm, 6500.0),
            max_spawn_attempts=max(config.spawn.max_spawn_attempts, 160),
            max_character_setup_attempts=max(config.spawn.max_character_setup_attempts, 14),
            ground_trace_start_height_cm=max(config.spawn.ground_trace_start_height_cm, 3500.0),
            ground_trace_end_depth_cm=max(config.spawn.ground_trace_end_depth_cm, 4500.0),
            min_ground_normal_z=min(config.spawn.min_ground_normal_z, 0.55),
            overlap_box_inset_cm=max(config.spawn.overlap_box_inset_cm, 14.0),
            overlap_slice_height_fraction=min(config.spawn.overlap_slice_height_fraction, 0.24),
        ),
    )


def _is_utopian_city_map(map_path: str = "", map_name: str = "") -> bool:
    normalized_map_path = str(map_path or "").lower()
    normalized_map_name = str(map_name or "").lower()
    return "utopiancity" in normalized_map_path or "utopiancity" in normalized_map_name


def _is_car_dealer_map(map_path: str = "", map_name: str = "") -> bool:
    normalized_map_path = str(map_path or "").lower()
    normalized_map_name = str(map_name or "").lower()
    return "car_dealer" in normalized_map_path or normalized_map_name == "car_dealer"


def _is_historic_saloon_map(map_path: str = "", map_name: str = "") -> bool:
    normalized_map_path = str(map_path or "").lower()
    normalized_map_name = str(map_name or "").lower()
    return "scene_saloon" in normalized_map_path or "historic_saloon" in normalized_map_name


def _is_modular_scifi_mechanic_base_map(map_path: str = "", map_name: str = "") -> bool:
    normalized_map_path = str(map_path or "").lower()
    normalized_map_name = str(map_name or "").lower()
    return "modular_scifi_mechanic_base" in normalized_map_path or "modular_scifi_mechanic_base" in normalized_map_name


def _is_underground_scifi_map(map_path: str = "", map_name: str = "") -> bool:
    normalized_map_path = str(map_path or "").lower()
    normalized_map_name = str(map_name or "").lower()
    return "undergroundscifi" in normalized_map_path or "undergroundscifi" in normalized_map_name


def _is_japanese_style_room_map(map_path: str = "", map_name: str = "") -> bool:
    normalized_map_path = str(map_path or "").lower()
    normalized_map_name = str(map_name or "").lower()
    return "japanesestyleroom" in normalized_map_path or "map_day" == normalized_map_name


def _is_industrial_unfinished_map(map_path: str = "", map_name: str = "") -> bool:
    normalized_map_path = str(map_path or "").lower()
    normalized_map_name = str(map_name or "").lower()
    return "scene_unfinishedbuilding" in normalized_map_path or "industrial_unfinishedbuilding" in normalized_map_name


def _prefer_ground_level_spawn_for_scene(scene_index: Optional[int]) -> bool:
    if scene_index is None:
        return True

    normalized_scene_index = max(1, int(scene_index))
    return (normalized_scene_index % 2) == 1


def _build_rectangular_spawn_grid(corner_a, corner_b, divisions_x: int, divisions_y: int):
    min_x = min(float(corner_a[0]), float(corner_b[0]))
    max_x = max(float(corner_a[0]), float(corner_b[0]))
    min_y = min(float(corner_a[1]), float(corner_b[1]))
    max_y = max(float(corner_a[1]), float(corner_b[1]))
    base_z = (float(corner_a[2]) + float(corner_b[2])) * 0.5

    step_count_x = max(1, int(divisions_x))
    step_count_y = max(1, int(divisions_y))
    grid_points = []
    for ix in range(step_count_x):
        alpha_x = 0.5 if step_count_x == 1 else float(ix) / float(step_count_x - 1)
        x = min_x + ((max_x - min_x) * alpha_x)
        for iy in range(step_count_y):
            alpha_y = 0.5 if step_count_y == 1 else float(iy) / float(step_count_y - 1)
            y = min_y + ((max_y - min_y) * alpha_y)
            grid_points.append((x, y, base_z))

    return tuple(grid_points)


def _build_polygon_spawn_grid(polygon_points, divisions_x: int, divisions_y: int):
    normalized_polygon = _normalize_xy_polygon_vertices(polygon_points)
    if len(normalized_polygon) < 3:
        return ()

    min_x = min(point[0] for point in normalized_polygon)
    max_x = max(point[0] for point in normalized_polygon)
    min_y = min(point[1] for point in normalized_polygon)
    max_y = max(point[1] for point in normalized_polygon)
    base_z = _polygon_average_z_cm(polygon_points)

    step_count_x = max(1, int(divisions_x))
    step_count_y = max(1, int(divisions_y))
    grid_points = []
    seen = set()

    for ix in range(step_count_x):
        alpha_x = 0.5 if step_count_x == 1 else float(ix) / float(step_count_x - 1)
        x = min_x + ((max_x - min_x) * alpha_x)
        for iy in range(step_count_y):
            alpha_y = 0.5 if step_count_y == 1 else float(iy) / float(step_count_y - 1)
            y = min_y + ((max_y - min_y) * alpha_y)
            if not _xy_point_is_inside_polygon(x, y, normalized_polygon):
                continue
            key = (round(float(x), 4), round(float(y), 4))
            if key in seen:
                continue
            seen.add(key)
            grid_points.append((float(x), float(y), float(base_z)))

    centroid_x, centroid_y = _polygon_centroid_xy(normalized_polygon)
    centroid_key = (round(float(centroid_x), 4), round(float(centroid_y), 4))
    if _xy_point_is_inside_polygon(centroid_x, centroid_y, normalized_polygon) and centroid_key not in seen:
        grid_points.append((float(centroid_x), float(centroid_y), float(base_z)))

    if grid_points:
        return tuple(grid_points)

    fallback_points = []
    for point in polygon_points:
        if len(point) >= 3:
            fallback_points.append((float(point[0]), float(point[1]), float(point[2])))
        elif len(point) >= 2:
            fallback_points.append((float(point[0]), float(point[1]), float(base_z)))
    return tuple(fallback_points)


def _normalize_xy_polygon_vertices(polygon_points) -> Tuple[Tuple[float, float], ...]:
    normalized_vertices = []
    for point in tuple(polygon_points or ()):
        if len(point) < 2:
            continue
        normalized_vertices.append((float(point[0]), float(point[1])))
    return tuple(normalized_vertices)


def _polygon_average_z_cm(polygon_points) -> float:
    z_values = [
        float(point[2])
        for point in tuple(polygon_points or ())
        if len(point) >= 3
    ]
    if not z_values:
        return 0.0
    return sum(z_values) / float(len(z_values))


def _xy_point_is_inside_polygon(point_x: float, point_y: float, polygon_vertices) -> bool:
    normalized_vertices = _normalize_xy_polygon_vertices(polygon_vertices)
    if len(normalized_vertices) < 3:
        return True

    if _xy_point_is_on_polygon_edge(point_x, point_y, normalized_vertices):
        return True

    inside = False
    previous_vertex = normalized_vertices[-1]
    for current_vertex in normalized_vertices:
        previous_x, previous_y = previous_vertex
        current_x, current_y = current_vertex
        intersects_edge = ((current_y > point_y) != (previous_y > point_y))
        if intersects_edge:
            x_intersection = current_x + ((point_y - current_y) * (previous_x - current_x) / (previous_y - current_y))
            if point_x < x_intersection:
                inside = not inside
        previous_vertex = current_vertex

    return inside


def _xy_point_is_on_polygon_edge(point_x: float, point_y: float, polygon_vertices, tolerance_cm: float = 1.0) -> bool:
    if len(polygon_vertices) < 2:
        return False
    previous_vertex = polygon_vertices[-1]
    for current_vertex in polygon_vertices:
        if _xy_point_to_segment_distance_cm(
            point_x,
            point_y,
            previous_vertex[0],
            previous_vertex[1],
            current_vertex[0],
            current_vertex[1],
        ) <= float(tolerance_cm):
            return True
        previous_vertex = current_vertex
    return False


def _xy_point_to_segment_distance_cm(
    point_x: float,
    point_y: float,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
) -> float:
    segment_dx = float(end_x) - float(start_x)
    segment_dy = float(end_y) - float(start_y)
    segment_length_sq = (segment_dx * segment_dx) + (segment_dy * segment_dy)
    if segment_length_sq <= 1e-8:
        return math.sqrt(((float(point_x) - float(start_x)) ** 2) + ((float(point_y) - float(start_y)) ** 2))

    projection_alpha = (
        ((float(point_x) - float(start_x)) * segment_dx)
        + ((float(point_y) - float(start_y)) * segment_dy)
    ) / segment_length_sq
    projection_alpha = max(0.0, min(1.0, projection_alpha))
    closest_x = float(start_x) + (segment_dx * projection_alpha)
    closest_y = float(start_y) + (segment_dy * projection_alpha)
    return math.sqrt(((float(point_x) - closest_x) ** 2) + ((float(point_y) - closest_y) ** 2))


def _polygon_centroid_xy(polygon_vertices) -> Tuple[float, float]:
    normalized_vertices = _normalize_xy_polygon_vertices(polygon_vertices)
    if not normalized_vertices:
        return 0.0, 0.0
    if len(normalized_vertices) == 1:
        return normalized_vertices[0]

    doubled_area = 0.0
    centroid_x = 0.0
    centroid_y = 0.0
    previous_vertex = normalized_vertices[-1]
    for current_vertex in normalized_vertices:
        previous_x, previous_y = previous_vertex
        current_x, current_y = current_vertex
        cross = (previous_x * current_y) - (current_x * previous_y)
        doubled_area += cross
        centroid_x += (previous_x + current_x) * cross
        centroid_y += (previous_y + current_y) * cross
        previous_vertex = current_vertex

    if abs(doubled_area) <= 1e-6:
        average_x = sum(vertex[0] for vertex in normalized_vertices) / float(len(normalized_vertices))
        average_y = sum(vertex[1] for vertex in normalized_vertices) / float(len(normalized_vertices))
        return average_x, average_y

    scale = 1.0 / (3.0 * doubled_area)
    return centroid_x * scale, centroid_y * scale


def _iter_forbidden_xy_regions(config: EngineConfig):
    for region in tuple(getattr(config.spawn, "forbidden_xy_regions_cm", ()) or ()):
        if len(region) != 4:
            continue
        min_x = min(float(region[0]), float(region[2]))
        max_x = max(float(region[0]), float(region[2]))
        min_y = min(float(region[1]), float(region[3]))
        max_y = max(float(region[1]), float(region[3]))
        yield min_x, min_y, max_x, max_y


def _point_is_inside_forbidden_xy_region(point, config: EngineConfig, margin_cm: float) -> bool:
    point_x = float(point.x)
    point_y = float(point.y)
    margin_cm = max(0.0, float(margin_cm))
    for min_x, min_y, max_x, max_y in _iter_forbidden_xy_regions(config):
        if (
            (min_x - margin_cm) <= point_x <= (max_x + margin_cm)
            and (min_y - margin_cm) <= point_y <= (max_y + margin_cm)
        ):
            return True
    return False


def _allowed_xy_polygon_vertices(config: EngineConfig) -> Tuple[Tuple[float, float], ...]:
    return _normalize_xy_polygon_vertices(getattr(config.spawn, "allowed_xy_polygon_cm", ()) or ())


def _point_is_inside_allowed_xy_region(point, config: EngineConfig) -> bool:
    polygon_vertices = _allowed_xy_polygon_vertices(config)
    if len(polygon_vertices) < 3:
        return True
    return _xy_point_is_inside_polygon(float(point.x), float(point.y), polygon_vertices)


def _pose_leaves_allowed_xy_region(bounds_origin, bounds_extent, pose_landmarks, config: EngineConfig) -> bool:
    polygon_vertices = _allowed_xy_polygon_vertices(config)
    if len(polygon_vertices) < 3:
        return False

    probe_points = [bounds_origin]
    if bool(getattr(config.spawn, "allowed_pose_region_use_actor_bounds", True)):
        for x_sign in (-1.0, 1.0):
            for y_sign in (-1.0, 1.0):
                probe_points.append(
                    unreal.Vector(
                        float(bounds_origin.x) + (float(bounds_extent.x) * x_sign),
                        float(bounds_origin.y) + (float(bounds_extent.y) * y_sign),
                        float(bounds_origin.z),
                    )
                )

    for landmark_name in (
        "pelvis",
        "spine_02",
        "chest",
        "head",
        "left_hand",
        "right_hand",
        "left_foot",
        "right_foot",
    ):
        landmark = pose_landmarks.get(landmark_name)
        if landmark is not None:
            probe_points.append(landmark)

    return any(
        not _xy_point_is_inside_polygon(float(probe_point.x), float(probe_point.y), polygon_vertices)
        for probe_point in probe_points
    )


def _point_is_below_spawn_height_limit(point, config: EngineConfig) -> bool:
    max_spawn_height_z_cm = float(getattr(config.spawn, "max_spawn_height_z_cm", 0.0))
    if max_spawn_height_z_cm <= 0.0:
        return True
    return float(point.z) <= max_spawn_height_z_cm


def _resolve_central_spawn_xy_bounds(locations, config: EngineConfig):
    area_ratio = float(getattr(config.spawn, "central_spawn_area_ratio", 1.0))
    if area_ratio >= 0.999:
        return None

    area_ratio = min(max(area_ratio, 0.05), 1.0)
    span_ratio = math.sqrt(area_ratio)
    inset_ratio = min(max((1.0 - span_ratio) * 0.5, 0.0), 0.45)

    if not locations:
        return None

    xs = [float(location.x) for location in locations]
    ys = [float(location.y) for location in locations]
    min_x, max_x = _inset_bounds(min(xs), max(xs), inset_ratio, 0.0)
    min_y, max_y = _inset_bounds(min(ys), max(ys), inset_ratio, 0.0)
    return (float(min_x), float(max_x), float(min_y), float(max_y))


def _point_is_inside_central_spawn_area(point, config: EngineConfig) -> bool:
    bounds = getattr(config, "_central_spawn_xy_bounds", None)
    if not bounds:
        return True

    min_x, max_x, min_y, max_y = bounds
    point_x = float(point.x)
    point_y = float(point.y)
    return min_x <= point_x <= max_x and min_y <= point_y <= max_y


def _pose_intersects_forbidden_xy_region(bounds_origin, bounds_extent, pose_landmarks, config: EngineConfig) -> bool:
    regions = tuple(_iter_forbidden_xy_regions(config))
    if not regions:
        return False

    margin_cm = max(0.0, float(getattr(config.spawn, "forbidden_pose_region_margin_cm", 10.0)))
    if bool(getattr(config.spawn, "forbidden_pose_region_use_actor_bounds", True)):
        half_extent_x = max(0.0, float(bounds_extent.x))
        half_extent_y = max(0.0, float(bounds_extent.y))
        actor_min_x = float(bounds_origin.x) - half_extent_x - margin_cm
        actor_max_x = float(bounds_origin.x) + half_extent_x + margin_cm
        actor_min_y = float(bounds_origin.y) - half_extent_y - margin_cm
        actor_max_y = float(bounds_origin.y) + half_extent_y + margin_cm

        for min_x, min_y, max_x, max_y in regions:
            if actor_max_x < min_x or actor_min_x > max_x or actor_max_y < min_y or actor_min_y > max_y:
                continue
            return True

    probe_points = [bounds_origin]
    for landmark_name in (
        "pelvis",
        "spine_02",
        "chest",
        "head",
        "left_hand",
        "right_hand",
        "left_foot",
        "right_foot",
    ):
        landmark = pose_landmarks.get(landmark_name)
        if landmark is not None:
            probe_points.append(landmark)

    for probe_point in probe_points:
        if _point_is_inside_forbidden_xy_region(probe_point, config, margin_cm):
            return True
    return False


def get_safe_location(world: object, rng, config: EngineConfig, ignore_actors: Optional[List[object]] = None) -> object:
    ignore_actors = ignore_actors or []
    trace_channel = _visibility_trace_channel()
    require_grounded_reachable_spawn = bool(
        getattr(config.spawn, "validate_grounded_reachable_spawn_location", True)
    )
    fixed_spawn_locations = list(getattr(config.spawn, "fixed_spawn_locations_cm", ()) or ())
    if fixed_spawn_locations:
        return _get_safe_fixed_location(world, rng, trace_channel, ignore_actors, fixed_spawn_locations, config)
    preferred_spawn_locations = list(getattr(config.spawn, "preferred_spawn_locations_cm", ()) or ())
    if bool(getattr(config.spawn, "shuffle_preferred_spawn_locations", True)):
        rng.shuffle(preferred_spawn_locations)
    try:
        seed_locations = _collect_seed_locations(config)
    except Exception as exc:
        unreal.log_warning(f"[DatasetEngine] _collect_seed_locations raised: {exc}")
        seed_locations = []
    if not seed_locations:
        unreal.log_warning("[DatasetEngine] No seed locations available, spawn cannot proceed")
        return None

    for attempt_index in range(config.spawn.max_spawn_attempts):
        preferred_spawn_origin = _preferred_spawn_origin_for_attempt(
            preferred_spawn_locations,
            config,
            attempt_index,
        )
        origin = preferred_spawn_origin if preferred_spawn_origin is not None else rng.choice(seed_locations)
        search_radius_cm = _spawn_search_radius_for_attempt(config, attempt_index)
        if preferred_spawn_origin is not None:
            search_radius_cm = min(
                search_radius_cm,
                max(150.0, float(getattr(config.spawn, "preferred_spawn_jitter_radius_cm", search_radius_cm))),
            )
        navigation_candidate = unreal.NavigationSystemV1.get_random_reachable_point_in_radius(
            world,
            origin,
            search_radius_cm,
        )
        candidate_points = [origin]
        if navigation_candidate is not None:
            candidate_points.append(navigation_candidate)
            candidate_points.append(
                _sample_candidate_near_origin(
                    navigation_candidate,
                    rng,
                    min(search_radius_cm * 0.35, 1800.0),
                )
            )
        candidate_points.append(_sample_candidate_near_origin(origin, rng, search_radius_cm))
        if attempt_index >= max(12, int(config.spawn.max_spawn_attempts * 0.25)):
            candidate_points.append(_sample_candidate_near_origin(origin, rng, search_radius_cm * 1.2))

        _spawn_diag = getattr(config, "_spawn_diagnostics", None)
        if _spawn_diag is None:
            _spawn_diag = {"ground_trace": 0, "ground_delta": 0, "xy_region": 0, "height_limit": 0, "forbidden": 0, "ceiling": 0, "edge": 0, "support": 0, "total": 0}
            config._spawn_diagnostics = _spawn_diag

        for candidate in _dedupe_seed_locations(candidate_points, max_count=5):
            _spawn_diag["total"] += 1
            grounded = _project_point_to_ground(world, candidate, trace_channel, ignore_actors, config)
            if not require_grounded_reachable_spawn:
                if grounded is not None and _point_is_inside_central_spawn_area(grounded, config) and _point_is_inside_allowed_xy_region(grounded, config) and _point_is_below_spawn_height_limit(
                    grounded,
                    config,
                ) and not _point_is_inside_forbidden_xy_region(
                    grounded,
                    config,
                    float(getattr(config.spawn, "forbidden_spawn_region_margin_cm", 18.0)),
                ):
                    return grounded
            if grounded is None:
                _spawn_diag["ground_trace"] += 1
                continue

            if not _point_is_inside_central_spawn_area(grounded, config):
                _spawn_diag["xy_region"] += 1
                continue

            if preferred_spawn_origin is not None:
                max_ground_delta_cm = max(
                    0.0,
                    float(getattr(config.spawn, "preferred_spawn_max_ground_delta_cm", 0.0)),
                )
                if max_ground_delta_cm > 0.0:
                    preferred_origin_z = float(preferred_spawn_origin.z)
                    if abs(float(grounded.z) - preferred_origin_z) > max_ground_delta_cm:
                        _spawn_diag["ground_delta"] += 1
                        continue

            if not _point_is_inside_allowed_xy_region(grounded, config):
                _spawn_diag["xy_region"] += 1
                continue

            if not _point_is_below_spawn_height_limit(grounded, config):
                _spawn_diag["height_limit"] += 1
                continue

            if _point_is_inside_forbidden_xy_region(
                grounded,
                config,
                float(getattr(config.spawn, "forbidden_spawn_region_margin_cm", 18.0)),
            ):
                _spawn_diag["forbidden"] += 1
                continue

            ceiling_hit = unreal.SystemLibrary.line_trace_single(
                world,
                grounded + unreal.Vector(0.0, 0.0, 10.0),
                grounded + unreal.Vector(0.0, 0.0, config.spawn.ceiling_trace_height_cm),
                trace_channel,
                True,
                ignore_actors,
                unreal.DrawDebugTrace.NONE,
                True,
            )
            if _is_blocking_hit(ceiling_hit):
                _spawn_diag["ceiling"] += 1
                continue

            if not _has_spawn_edge_clearance(world, grounded, trace_channel, ignore_actors, config):
                _spawn_diag["edge"] += 1
                continue

            if not _has_spawn_support_patch(world, grounded, ignore_actors, config):
                _spawn_diag["support"] += 1
                continue

            return grounded

    fallback_location = _find_beta_ground_trace_grid_fallback_location(
        world,
        rng,
        config,
        ignore_actors,
        seed_locations,
        trace_channel,
        require_grounded_reachable_spawn,
    )
    if fallback_location is not None:
        return fallback_location

    unreal.log_warning(f"[DatasetEngine] Spawn diagnostics: {config._spawn_diagnostics}")
    raise RuntimeError("[DatasetEngine] Failed to find a grounded, reachable spawn location.")


def _find_beta_ground_trace_grid_fallback_location(
    world,
    rng,
    config: EngineConfig,
    ignore_actors,
    seed_locations,
    default_trace_channel,
    require_grounded_reachable_spawn: bool,
):
    if not bool(getattr(config.spawn, "beta_ground_trace_grid_fallback_enabled", False)):
        return None

    cache_enabled = bool(getattr(config.spawn, "beta_ground_trace_grid_cache_enabled", True))
    cache_key = _beta_ground_trace_grid_cache_key(config)
    if cache_enabled:
        cached_result = _BETA_GROUND_TRACE_GRID_CACHE.get(cache_key)
        if cached_result and cached_result.get("status") == "failed":
            cached_result["skip_log_count"] = int(cached_result.get("skip_log_count", 0)) + 1
            if int(cached_result["skip_log_count"]) <= 3:
                unreal.log_warning(
                    "[DatasetEngine][BetaSpawnGrid] Reusing cached failed grid scan; "
                    f"skipping {int(cached_result.get('candidate_count', 0))} candidate(s). "
                    f"diag={cached_result.get('diag')}"
                )
            return None

    candidates = _build_beta_ground_trace_grid_candidates(config, seed_locations, rng)
    if not candidates:
        unreal.log_warning("[DatasetEngine][BetaSpawnGrid] No fallback grid candidates were generated.")
        return None

    trace_channels = _beta_ground_trace_channels(config, default_trace_channel)
    object_types = _beta_ground_object_types(config)
    sphere_object_types = _beta_ground_sphere_object_types(config)
    detail_log_limit = max(0, int(getattr(config.spawn, "beta_ground_trace_grid_detail_log_count", 20)))
    trace_detail_records = []
    fallback_diag = {
        "ground_trace": 0,
        "xy_region": 0,
        "height_limit": 0,
        "forbidden": 0,
        "ceiling": 0,
        "edge": 0,
        "support": 0,
        "total": 0,
    }
    unreal.log_warning(
        "[DatasetEngine][BetaSpawnGrid] Normal spawn search failed; "
        f"trying {len(candidates)} z-plane grid candidate(s) "
        f"with trace_channels={tuple(getattr(config.spawn, 'beta_ground_trace_grid_trace_channels', ()) or ())} "
        f"object_types={tuple(getattr(config.spawn, 'beta_ground_trace_grid_object_types', ()) or ())} "
        f"sphere_object_types={tuple(getattr(config.spawn, 'beta_ground_trace_grid_sphere_object_types', ()) or ())} "
        f"sphere_radii_cm={tuple(getattr(config.spawn, 'beta_ground_trace_grid_sphere_radii_cm', ()) or ())}."
    )

    for candidate in candidates:
        fallback_diag["total"] += 1
        grounded = _project_point_to_ground_with_beta_fallbacks(
            world,
            candidate,
            trace_channels,
            object_types,
            sphere_object_types,
            ignore_actors,
            config,
            trace_detail_records,
            detail_log_limit,
        )
        if grounded is None:
            fallback_diag["ground_trace"] += 1
            continue

        if bool(getattr(config.spawn, "beta_ground_trace_grid_respect_central_spawn_area", False)) and not _point_is_inside_central_spawn_area(grounded, config):
            fallback_diag["xy_region"] += 1
            continue

        if not _point_is_inside_allowed_xy_region(grounded, config):
            fallback_diag["xy_region"] += 1
            continue

        if not _point_is_below_spawn_height_limit(grounded, config):
            fallback_diag["height_limit"] += 1
            continue

        if _point_is_inside_forbidden_xy_region(
            grounded,
            config,
            float(getattr(config.spawn, "forbidden_spawn_region_margin_cm", 18.0)),
        ):
            fallback_diag["forbidden"] += 1
            continue

        if require_grounded_reachable_spawn:
            ceiling_hit = unreal.SystemLibrary.line_trace_single(
                world,
                grounded + unreal.Vector(0.0, 0.0, 10.0),
                grounded + unreal.Vector(0.0, 0.0, config.spawn.ceiling_trace_height_cm),
                trace_channels[0] if trace_channels else default_trace_channel,
                True,
                ignore_actors,
                unreal.DrawDebugTrace.NONE,
                True,
            )
            if _is_blocking_hit(ceiling_hit):
                fallback_diag["ceiling"] += 1
                continue

            if not _has_spawn_edge_clearance(world, grounded, trace_channels[0] if trace_channels else default_trace_channel, ignore_actors, config):
                fallback_diag["edge"] += 1
                continue

            if not _has_spawn_support_patch(world, grounded, ignore_actors, config):
                fallback_diag["support"] += 1
                continue

        unreal.log_warning(
            "[DatasetEngine][BetaSpawnGrid] Accepted fallback spawn "
            f"at ({float(grounded.x):.1f}, {float(grounded.y):.1f}, {float(grounded.z):.1f}) "
            f"after {fallback_diag['total']}/{len(candidates)} candidate(s). "
            f"diag={fallback_diag}"
        )
        return grounded

    _log_beta_ground_trace_detail_records(trace_detail_records)
    unreal.log_warning(
        "[DatasetEngine][BetaSpawnGrid] Grid fallback did not find a valid spawn. "
        f"diag={fallback_diag}"
    )
    if cache_enabled:
        _BETA_GROUND_TRACE_GRID_CACHE[cache_key] = {
            "status": "failed",
            "candidate_count": len(candidates),
            "diag": dict(fallback_diag),
            "skip_log_count": 0,
        }
    return None


def _build_beta_ground_trace_grid_candidates(config: EngineConfig, seed_locations, rng=None) -> List[object]:
    max_candidates = max(
        1,
        int(getattr(config.spawn, "beta_ground_trace_grid_max_candidates", 3000)),
    )
    fallback_z = float(getattr(config.spawn, "beta_ground_trace_grid_candidate_z_cm", 0.0))
    spacing_cm = max(
        100.0,
        float(getattr(config.spawn, "beta_ground_trace_grid_spacing_cm", 500.0)),
    )
    radius_cm = max(
        spacing_cm,
        float(getattr(config.spawn, "beta_ground_trace_grid_radius_cm", 12000.0)),
    )

    candidates = [unreal.Vector(0.0, 0.0, fallback_z)]
    seed_center_count = max(
        0,
        int(getattr(config.spawn, "beta_ground_trace_grid_seed_center_count", 8)),
    )
    for seed_location in list(seed_locations or ())[:seed_center_count]:
        candidates.append(unreal.Vector(float(seed_location.x), float(seed_location.y), fallback_z))

    nav_bounds_records, actor_bounds = _collect_beta_ground_trace_grid_bounds(config)
    if bool(getattr(config.spawn, "beta_ground_trace_grid_use_navmesh_bounds", True)):
        for bounds_origin, bounds_extent in nav_bounds_records:
            candidates.append(unreal.Vector(float(bounds_origin.x), float(bounds_origin.y), fallback_z))
            _append_beta_rect_grid_candidates(
                candidates,
                float(bounds_origin.x) - float(bounds_extent.x),
                float(bounds_origin.x) + float(bounds_extent.x),
                float(bounds_origin.y) - float(bounds_extent.y),
                float(bounds_origin.y) + float(bounds_extent.y),
                fallback_z,
                spacing_cm,
                max_candidates,
            )
            if len(candidates) >= max_candidates:
                break

    if len(candidates) < max_candidates and bool(
        getattr(config.spawn, "beta_ground_trace_grid_use_actor_bounds", True)
    ) and actor_bounds is not None:
        min_x, max_x, min_y, max_y = actor_bounds
        candidates.append(unreal.Vector((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, fallback_z))
        _append_beta_rect_grid_candidates(
            candidates,
            min_x,
            max_x,
            min_y,
            max_y,
            fallback_z,
            spacing_cm,
            max_candidates,
        )

    if len(candidates) < max_candidates:
        _append_beta_radial_grid_candidates(
            candidates,
            0.0,
            0.0,
            fallback_z,
            radius_cm,
            spacing_cm,
            max_candidates,
        )

    seed_radius_cm = max(
        spacing_cm,
        float(getattr(config.spawn, "beta_ground_trace_grid_seed_radius_cm", 3000.0)),
    )
    if len(candidates) < max_candidates:
        for seed_location in list(seed_locations or ())[:seed_center_count]:
            _append_beta_radial_grid_candidates(
                candidates,
                float(seed_location.x),
                float(seed_location.y),
                fallback_z,
                seed_radius_cm,
                spacing_cm,
                max_candidates,
            )
            if len(candidates) >= max_candidates:
                break

    candidates = _dedupe_seed_locations(candidates, max_count=max_candidates)
    if rng is not None and len(candidates) > 1:
        center_candidates = candidates[: min(8, len(candidates))]
        shuffled_candidates = candidates[min(8, len(candidates)) :]
        rng.shuffle(shuffled_candidates)
        candidates = center_candidates + shuffled_candidates
    return candidates


def _append_beta_radial_grid_candidates(candidates, center_x: float, center_y: float, z_value: float, radius_cm: float, spacing_cm: float, max_candidates: int) -> None:
    step_count = max(1, int(math.ceil(float(radius_cm) / float(spacing_cm))))
    offsets = []
    for offset_y_index in range(-step_count, step_count + 1):
        dy = float(offset_y_index) * float(spacing_cm)
        for offset_x_index in range(-step_count, step_count + 1):
            dx = float(offset_x_index) * float(spacing_cm)
            distance_sq = (dx * dx) + (dy * dy)
            if distance_sq <= float(radius_cm) * float(radius_cm):
                offsets.append((distance_sq, dx, dy))
    offsets.sort(key=lambda item: item[0])
    for _distance_sq, dx, dy in offsets:
        if len(candidates) >= max_candidates:
            return
        candidates.append(unreal.Vector(float(center_x) + dx, float(center_y) + dy, float(z_value)))


def _append_beta_rect_grid_candidates(candidates, min_x: float, max_x: float, min_y: float, max_y: float, z_value: float, spacing_cm: float, max_candidates: int) -> None:
    if len(candidates) >= max_candidates:
        return
    min_x, max_x = sorted((float(min_x), float(max_x)))
    min_y, max_y = sorted((float(min_y), float(max_y)))
    max_span_cm = max(1.0, float(max_x - min_x), float(max_y - min_y))
    if max_span_cm <= 1.0:
        return

    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5

    remaining_budget = max(1, int(max_candidates) - len(candidates))
    axis_cap = max(2, int(math.ceil(math.sqrt(float(remaining_budget)))) + 1)
    x_count = min(axis_cap, max(2, int(math.floor((max_x - min_x) / float(spacing_cm))) + 1))
    y_count = min(axis_cap, max(2, int(math.floor((max_y - min_y) / float(spacing_cm))) + 1))
    points = []
    for y_index in range(y_count):
        alpha_y = 0.0 if y_count <= 1 else float(y_index) / float(y_count - 1)
        y_value = _lerp_float(min_y, max_y, alpha_y)
        for x_index in range(x_count):
            alpha_x = 0.0 if x_count <= 1 else float(x_index) / float(x_count - 1)
            x_value = _lerp_float(min_x, max_x, alpha_x)
            distance_sq = ((x_value - center_x) * (x_value - center_x)) + ((y_value - center_y) * (y_value - center_y))
            points.append((distance_sq, x_value, y_value))
    points.sort(key=lambda item: item[0])
    for _distance_sq, x_value, y_value in points:
        if len(candidates) >= max_candidates:
            return
        candidates.append(unreal.Vector(float(x_value), float(y_value), float(z_value)))


def _collect_beta_ground_trace_grid_bounds(config: EngineConfig):
    nav_bounds_records = []
    actor_bounds_points = []
    if not bool(getattr(config.spawn, "beta_ground_trace_grid_use_actor_bounds", True)) and not bool(
        getattr(config.spawn, "beta_ground_trace_grid_use_navmesh_bounds", True)
    ):
        return nav_bounds_records, None

    actor_subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    excluded_actor_classes = {
        "WorldSettings",
        "DefaultPhysicsVolume",
        "Brush",
        "AbstractNavData",
        "LandscapeGizmoActiveActor",
        "LandscapeGizmoActor",
    }
    max_actor_extent_cm = max(
        100.0,
        float(getattr(config.spawn, "beta_ground_trace_grid_actor_max_extent_cm", 30000.0)),
    )
    max_bounds_span_cm = max(
        1000.0,
        float(getattr(config.spawn, "beta_ground_trace_grid_actor_bounds_max_span_cm", 40000.0)),
    )

    for actor in actor_subsystem.get_all_level_actors():
        try:
            class_name = actor.get_class().get_name()
            actor_location = actor.get_actor_location()
        except Exception:
            continue
        if class_name in excluded_actor_classes or not _is_reasonable_seed_location(actor_location):
            continue

        try:
            bounds_origin, bounds_extent = actor.get_actor_bounds(False)
        except Exception:
            bounds_origin = actor_location
            bounds_extent = unreal.Vector(0.0, 0.0, 0.0)

        if class_name == "NavMeshBoundsVolume":
            nav_bounds_records.append((bounds_origin, bounds_extent))
            continue

        if (
            abs(float(bounds_extent.x)) > max_actor_extent_cm
            or abs(float(bounds_extent.y)) > max_actor_extent_cm
        ):
            continue

        actor_bounds_points.extend(
            (
                unreal.Vector(float(bounds_origin.x) - float(bounds_extent.x), float(bounds_origin.y) - float(bounds_extent.y), float(bounds_origin.z)),
                unreal.Vector(float(bounds_origin.x) + float(bounds_extent.x), float(bounds_origin.y) + float(bounds_extent.y), float(bounds_origin.z)),
            )
        )

    if not actor_bounds_points:
        return nav_bounds_records, None

    xs = [float(point.x) for point in actor_bounds_points]
    ys = [float(point.y) for point in actor_bounds_points]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    min_x, max_x = _clamp_beta_bounds_span(min_x, max_x, max_bounds_span_cm)
    min_y, max_y = _clamp_beta_bounds_span(min_y, max_y, max_bounds_span_cm)
    return nav_bounds_records, (min_x, max_x, min_y, max_y)


def _clamp_beta_bounds_span(min_value: float, max_value: float, max_span_cm: float):
    min_value, max_value = sorted((float(min_value), float(max_value)))
    span = float(max_value - min_value)
    if span <= float(max_span_cm):
        return min_value, max_value
    center = (min_value + max_value) * 0.5
    half_span = float(max_span_cm) * 0.5
    return center - half_span, center + half_span


def _beta_ground_trace_channels(config: EngineConfig, default_trace_channel):
    channels = [default_trace_channel]
    for channel_name in tuple(getattr(config.spawn, "beta_ground_trace_grid_trace_channels", ()) or ()):
        trace_channel = _trace_channel_from_name(channel_name)
        if trace_channel is None:
            continue
        if all(str(trace_channel) != str(existing_channel) for existing_channel in channels):
            channels.append(trace_channel)
    return channels


def _trace_channel_from_name(channel_name: str):
    normalized_name = str(channel_name or "").strip().upper()
    if not normalized_name:
        return None
    if not normalized_name.startswith("ECC_"):
        normalized_name = f"ECC_{normalized_name}"
    try:
        collision_channel = getattr(unreal.CollisionChannel, normalized_name)
        return unreal.EngineTypes.convert_to_trace_type(collision_channel)
    except Exception:
        return None


def _beta_ground_object_types(config: EngineConfig):
    object_types = []
    for object_type_name in tuple(getattr(config.spawn, "beta_ground_trace_grid_object_types", ()) or ()):
        object_type = _object_type_from_name(object_type_name)
        if object_type is None:
            continue
        if all(str(object_type) != str(existing_type) for existing_type in object_types):
            object_types.append(object_type)
    return object_types


def _beta_ground_sphere_object_types(config: EngineConfig):
    object_type_names = tuple(getattr(config.spawn, "beta_ground_trace_grid_sphere_object_types", ()) or ())
    object_types = []
    for object_type_name in object_type_names:
        object_type = _object_type_from_name(object_type_name)
        if object_type is None:
            continue
        if all(str(object_type) != str(existing_type) for existing_type in object_types):
            object_types.append(object_type)
    return object_types


def _object_type_from_name(object_type_name: str):
    normalized_name = str(object_type_name or "").strip().upper()
    if not normalized_name:
        return None
    if not normalized_name.startswith("ECC_"):
        normalized_name = f"ECC_{normalized_name}"
    try:
        collision_channel = getattr(unreal.CollisionChannel, normalized_name)
        return unreal.EngineTypes.convert_to_object_type(collision_channel)
    except Exception:
        return None


def _beta_ground_trace_grid_cache_key(config: EngineConfig):
    spawn_cfg = config.spawn
    return (
        str(getattr(config, "_active_map_path", "") or ""),
        str(getattr(config, "_active_map_name", "") or ""),
        round(float(getattr(spawn_cfg, "beta_ground_trace_grid_radius_cm", 12000.0)), 3),
        round(float(getattr(spawn_cfg, "beta_ground_trace_grid_spacing_cm", 500.0)), 3),
        round(float(getattr(spawn_cfg, "beta_ground_trace_grid_candidate_z_cm", 0.0)), 3),
        int(getattr(spawn_cfg, "beta_ground_trace_grid_max_candidates", 3000)),
        tuple(getattr(spawn_cfg, "beta_ground_trace_grid_trace_channels", ()) or ()),
        tuple(getattr(spawn_cfg, "beta_ground_trace_grid_object_types", ()) or ()),
        tuple(getattr(spawn_cfg, "beta_ground_trace_grid_sphere_object_types", ()) or ()),
        tuple(float(value) for value in tuple(getattr(spawn_cfg, "beta_ground_trace_grid_sphere_radii_cm", ()) or ())),
        bool(getattr(spawn_cfg, "beta_ground_trace_grid_use_nav_projection", True)),
    )


def _project_point_to_ground_with_beta_fallbacks(
    world,
    candidate,
    trace_channels,
    object_types,
    sphere_object_types,
    ignore_actors,
    config: EngineConfig,
    trace_detail_records=None,
    detail_log_limit: int = 0,
):
    candidate_variants = _beta_ground_candidate_variants(world, candidate, config, trace_detail_records, detail_log_limit)
    sphere_radii = _beta_ground_sphere_radii(config)
    for candidate_variant, variant_label in candidate_variants:
        for trace_channel in trace_channels:
            grounded = _beta_trace_candidate_with_channel(
                world,
                candidate_variant,
                trace_channel,
                f"line:{variant_label}:{trace_channel}",
                ignore_actors,
                config,
                trace_detail_records,
                detail_log_limit,
            )
            if grounded is not None:
                return grounded

        for object_type in object_types:
            grounded = _beta_trace_candidate_with_object_types(
                world,
                candidate_variant,
                [object_type],
                f"object-line:{variant_label}:{object_type}",
                ignore_actors,
                config,
                trace_detail_records,
                detail_log_limit,
            )
            if grounded is not None:
                return grounded

        for radius_cm in sphere_radii:
            for object_type in sphere_object_types:
                grounded = _beta_trace_candidate_with_sphere_object_types(
                    world,
                    candidate_variant,
                    [object_type],
                    float(radius_cm),
                    f"object-sphere:{variant_label}:r{float(radius_cm):.1f}:{object_type}",
                    ignore_actors,
                    config,
                    trace_detail_records,
                    detail_log_limit,
                )
                if grounded is not None:
                    return grounded
    return None


def _beta_ground_sphere_radii(config: EngineConfig):
    radii = []
    for value in tuple(getattr(config.spawn, "beta_ground_trace_grid_sphere_radii_cm", ()) or ()):
        try:
            radius = float(value)
        except Exception:
            continue
        if radius <= 0.0:
            continue
        radii.append(radius)
    return tuple(radii)


def _beta_ground_candidate_variants(world, candidate, config: EngineConfig, trace_detail_records=None, detail_log_limit: int = 0):
    variants = []
    if bool(getattr(config.spawn, "beta_ground_trace_grid_use_nav_projection", True)):
        projected_candidate = _beta_project_point_to_navigation(world, candidate, config)
        if projected_candidate is not None:
            variants.append((projected_candidate, "nav"))
    variants.append((candidate, "raw"))
    return variants


def _beta_project_point_to_navigation(world, candidate, config: EngineConfig):
    try:
        extent_values = tuple(getattr(config.spawn, "beta_ground_trace_grid_nav_query_extent_cm", (500.0, 500.0, 10000.0)) or ())
        extent = unreal.Vector(float(extent_values[0]), float(extent_values[1]), float(extent_values[2]))
    except Exception:
        extent = unreal.Vector(500.0, 500.0, 10000.0)

    project_point = getattr(unreal.NavigationSystemV1, "project_point_to_navigation", None)
    if project_point is None:
        return None

    call_attempts = (
        lambda: project_point(world, candidate, None, None, extent),
        lambda: project_point(world, candidate, query_extent=extent),
        lambda: project_point(world, candidate),
    )
    for call_project_point in call_attempts:
        try:
            projected_result = call_project_point()
        except Exception:
            continue
        projected_location = _coerce_navigation_projection_result(projected_result)
        if projected_location is not None:
            return projected_location
    return None


def _coerce_navigation_projection_result(projected_result):
    if projected_result is None:
        return None
    if isinstance(projected_result, (tuple, list)):
        if len(projected_result) >= 2 and isinstance(projected_result[0], bool):
            if not bool(projected_result[0]):
                return None
            return projected_result[1]
        if len(projected_result) >= 1:
            return projected_result[0]
        return None
    return projected_result


def _beta_trace_candidate_with_channel(
    world,
    candidate,
    trace_channel,
    method_label: str,
    ignore_actors,
    config: EngineConfig,
    trace_detail_records=None,
    detail_log_limit: int = 0,
):
    def _trace_ground_hit(start, end):
        return unreal.SystemLibrary.line_trace_single(
            world,
            start,
            end,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    multi_trace = getattr(unreal.SystemLibrary, "line_trace_multi", None)

    def _trace_ground_hits(start, end):
        if multi_trace is None:
            return None
        return multi_trace(
            world,
            start,
            end,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    return _beta_trace_candidate_with_trace_callable(
        candidate,
        method_label,
        _trace_ground_hit,
        ignore_actors,
        config,
        trace_detail_records,
        detail_log_limit,
        trace_ground_hits=_trace_ground_hits,
    )


def _beta_trace_candidate_with_object_types(
    world,
    candidate,
    object_types,
    method_label: str,
    ignore_actors,
    config: EngineConfig,
    trace_detail_records=None,
    detail_log_limit: int = 0,
):
    trace_for_objects = getattr(unreal.SystemLibrary, "line_trace_single_for_objects", None)
    if trace_for_objects is None:
        _record_beta_ground_trace_detail(
            trace_detail_records,
            detail_log_limit,
            candidate,
            method_label,
            None,
            "unsupported",
        )
        return None

    def _trace_ground_hit(start, end):
        return trace_for_objects(
            world,
            start,
            end,
            object_types,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    trace_multi_for_objects = getattr(unreal.SystemLibrary, "line_trace_multi_for_objects", None)

    def _trace_ground_hits(start, end):
        if trace_multi_for_objects is None:
            return None
        return trace_multi_for_objects(
            world,
            start,
            end,
            object_types,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    return _beta_trace_candidate_with_trace_callable(
        candidate,
        method_label,
        _trace_ground_hit,
        ignore_actors,
        config,
        trace_detail_records,
        detail_log_limit,
        trace_ground_hits=_trace_ground_hits,
    )


def _beta_trace_candidate_with_sphere_object_types(
    world,
    candidate,
    object_types,
    radius_cm: float,
    method_label: str,
    ignore_actors,
    config: EngineConfig,
    trace_detail_records=None,
    detail_log_limit: int = 0,
):
    sphere_trace_for_objects = getattr(unreal.SystemLibrary, "sphere_trace_single_for_objects", None)
    if sphere_trace_for_objects is None:
        _record_beta_ground_trace_detail(
            trace_detail_records,
            detail_log_limit,
            candidate,
            method_label,
            None,
            "unsupported",
        )
        return None

    def _trace_ground_hit(start, end):
        return sphere_trace_for_objects(
            world,
            start,
            end,
            float(radius_cm),
            object_types,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    sphere_trace_multi_for_objects = getattr(unreal.SystemLibrary, "sphere_trace_multi_for_objects", None)

    def _trace_ground_hits(start, end):
        if sphere_trace_multi_for_objects is None:
            return None
        return sphere_trace_multi_for_objects(
            world,
            start,
            end,
            float(radius_cm),
            object_types,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    return _beta_trace_candidate_with_trace_callable(
        candidate,
        method_label,
        _trace_ground_hit,
        ignore_actors,
        config,
        trace_detail_records,
        detail_log_limit,
        trace_ground_hits=_trace_ground_hits,
    )


def _beta_trace_candidate_with_trace_callable(
    candidate,
    method_label: str,
    trace_ground_hit,
    ignore_actors,
    config: EngineConfig,
    trace_detail_records=None,
    detail_log_limit: int = 0,
    trace_ground_hits=None,
):
    start = candidate + unreal.Vector(0.0, 0.0, config.spawn.ground_trace_start_height_cm)
    end = candidate - unreal.Vector(0.0, 0.0, config.spawn.ground_trace_end_depth_cm)
    if trace_ground_hits is not None and _prefer_ground_hit_nearest_candidate_z(config):
        grounded = _grounded_location_from_best_trace_hits(
            candidate,
            trace_ground_hits(start, end),
            ignore_actors,
            config,
            None,
        )
        if grounded is not None:
            return grounded

    ground_hit = trace_ground_hit(start, end)
    grounded = _beta_grounded_location_from_hit(
        candidate,
        method_label,
        ground_hit,
        ignore_actors,
        config,
        None,
        0,
    )
    if grounded is not None:
        return grounded

    candidate_abs_z = abs(float(candidate.z))
    world_span_cm = max(
        candidate_abs_z + float(config.spawn.ground_trace_start_height_cm) + float(config.spawn.ground_trace_end_depth_cm),
        20000.0,
    )
    wide_start = unreal.Vector(float(candidate.x), float(candidate.y), float(world_span_cm))
    wide_end = unreal.Vector(float(candidate.x), float(candidate.y), -float(world_span_cm))
    if trace_ground_hits is not None and _prefer_ground_hit_nearest_candidate_z(config):
        grounded = _grounded_location_from_best_trace_hits(
            candidate,
            trace_ground_hits(wide_start, wide_end),
            ignore_actors,
            config,
            None,
        )
        if grounded is not None:
            return grounded

    wide_hit = trace_ground_hit(wide_start, wide_end)
    return _beta_grounded_location_from_hit(
        candidate,
        f"{method_label}:wide",
        wide_hit,
        ignore_actors,
        config,
        trace_detail_records,
        detail_log_limit,
    )


def _beta_grounded_location_from_hit(
    candidate,
    method_label: str,
    ground_hit,
    ignore_actors,
    config: EngineConfig,
    trace_detail_records=None,
    detail_log_limit: int = 0,
):
    if not _is_blocking_hit(ground_hit):
        _record_beta_ground_trace_detail(
            trace_detail_records,
            detail_log_limit,
            candidate,
            method_label,
            ground_hit,
            "no_hit",
        )
        return None

    hit_actor = _hit_result_value(ground_hit, "actor", "hit_actor", "HitActor", default=None)
    if _hit_actor_is_ignored(hit_actor, ignore_actors):
        _record_beta_ground_trace_detail(
            trace_detail_records,
            detail_log_limit,
            candidate,
            method_label,
            ground_hit,
            "ignored_actor",
        )
        return None

    impact_normal = _hit_result_value(ground_hit, "impact_normal", "normal", default=None)
    impact_point = _hit_result_value(ground_hit, "impact_point", "location", default=None)
    if impact_normal is None or impact_point is None:
        _record_beta_ground_trace_detail(
            trace_detail_records,
            detail_log_limit,
            candidate,
            method_label,
            ground_hit,
            "invalid_hit",
        )
        return None

    required_ground_normal_z = float(config.spawn.min_ground_normal_z)
    if float(impact_normal.z) < required_ground_normal_z:
        _record_beta_ground_trace_detail(
            trace_detail_records,
            detail_log_limit,
            candidate,
            method_label,
            ground_hit,
            "too_steep",
        )
        return None

    return unreal.Vector(
        impact_point.x,
        impact_point.y,
        impact_point.z + config.spawn.character_ground_offset_cm,
    )


def _hit_actor_is_ignored(hit_actor, ignore_actors) -> bool:
    if hit_actor is None:
        return False
    for ignored_actor in list(ignore_actors or ()):
        try:
            if hit_actor == ignored_actor:
                return True
        except Exception:
            continue
    return False


def _record_beta_ground_trace_detail(
    trace_detail_records,
    detail_log_limit: int,
    candidate,
    method_label: str,
    ground_hit,
    reject_reason: str,
    projected_candidate=None,
) -> None:
    if trace_detail_records is None or len(trace_detail_records) >= int(detail_log_limit):
        return

    impact_point = _hit_result_value(ground_hit, "impact_point", "location", default=None)
    impact_normal = _hit_result_value(ground_hit, "impact_normal", "normal", default=None)
    hit_actor = _hit_result_value(ground_hit, "actor", "hit_actor", "HitActor", default=None)
    hit_component = _hit_result_value(ground_hit, "component", "hit_component", "HitComponent", default=None)
    trace_detail_records.append(
        {
            "candidate_x": float(candidate.x),
            "candidate_y": float(candidate.y),
            "candidate_z": float(candidate.z),
            "trace_method": str(method_label),
            "reject_reason": str(reject_reason),
            "hit_actor_name": _beta_object_name(hit_actor),
            "hit_component_name": _beta_object_name(hit_component),
            "hit_object_type": _beta_hit_object_type_name(hit_component),
            "impact_z": None if impact_point is None else float(impact_point.z),
            "impact_normal_z": None if impact_normal is None else float(impact_normal.z),
            "projected_x": None if projected_candidate is None else float(projected_candidate.x),
            "projected_y": None if projected_candidate is None else float(projected_candidate.y),
            "projected_z": None if projected_candidate is None else float(projected_candidate.z),
        }
    )


def _log_beta_ground_trace_detail_records(trace_detail_records) -> None:
    if not trace_detail_records:
        return
    for record_index, record in enumerate(trace_detail_records, start=1):
        unreal.log_warning(
            "[DatasetEngine][BetaSpawnGrid][TraceDiag] "
            f"#{record_index} candidate=({record['candidate_x']:.1f},{record['candidate_y']:.1f},{record['candidate_z']:.1f}) "
            f"method={record['trace_method']} reason={record['reject_reason']} "
            f"hit_actor={record['hit_actor_name'] or '<none>'} "
            f"hit_component={record['hit_component_name'] or '<none>'} "
            f"hit_object_type={record['hit_object_type'] or '<unknown>'} "
            f"impact_z={_format_optional_float(record['impact_z'])} "
            f"normal_z={_format_optional_float(record['impact_normal_z'])} "
            f"projected=({_format_optional_float(record['projected_x'])},"
            f"{_format_optional_float(record['projected_y'])},"
            f"{_format_optional_float(record['projected_z'])})"
        )


def _beta_object_name(value) -> str:
    if value is None:
        return ""
    try:
        return str(value.get_name())
    except Exception:
        return str(value)


def _beta_hit_object_type_name(hit_component) -> str:
    if hit_component is None:
        return ""
    for method_name in ("get_collision_object_type", "get_collision_response_to_channel"):
        try:
            value = getattr(hit_component, method_name)()
            return str(value)
        except Exception:
            continue
    return ""


def _format_optional_float(value) -> str:
    if value is None:
        return "None"
    try:
        return f"{float(value):.1f}"
    except Exception:
        return str(value)


def _preferred_spawn_origin_for_attempt(preferred_spawn_locations, config: EngineConfig, attempt_index: int):
    if not preferred_spawn_locations:
        return None

    attempts_per_location = max(1, int(getattr(config.spawn, "preferred_spawn_attempts_per_location", 8)))
    preferred_attempt_budget = len(preferred_spawn_locations) * attempts_per_location
    if attempt_index >= preferred_attempt_budget:
        return None

    preferred_location = preferred_spawn_locations[attempt_index % len(preferred_spawn_locations)]
    return unreal.Vector(
        float(preferred_location[0]),
        float(preferred_location[1]),
        float(preferred_location[2]),
    )


def _get_safe_fixed_location(
    world,
    rng,
    trace_channel,
    ignore_actors,
    fixed_spawn_locations,
    config: EngineConfig,
):
    candidate_locations = list(fixed_spawn_locations)
    rng.shuffle(candidate_locations)
    respect_fixed_spawn_location_z = bool(getattr(config.spawn, "respect_fixed_spawn_location_z", False))
    if bool(getattr(config.spawn, "bypass_fixed_spawn_validation", False)):
        candidate_location = candidate_locations[0]
        trusted_location = unreal.Vector(
            float(candidate_location[0]),
            float(candidate_location[1]),
            float(candidate_location[2]),
        )
        unreal.log_warning(
            "[DatasetEngine] Bypassing fixed spawn validation and using trusted location "
            f"({_format_vector(trusted_location)})."
        )
        return trusted_location
    require_grounded_reachable_spawn = bool(
        getattr(config.spawn, "validate_grounded_reachable_spawn_location", True)
    )

    for candidate_location in candidate_locations:
        candidate = unreal.Vector(
            float(candidate_location[0]),
            float(candidate_location[1]),
            float(candidate_location[2]),
        )
        grounded = _project_point_to_ground(world, candidate, trace_channel, ignore_actors, config)
        if grounded is None:
            continue

        resolved_location = candidate if respect_fixed_spawn_location_z else grounded
        if not _point_is_inside_central_spawn_area(resolved_location, config):
            continue
        if not _point_is_inside_allowed_xy_region(resolved_location, config):
            continue
        if not _point_is_below_spawn_height_limit(resolved_location, config):
            continue
        if _point_is_inside_forbidden_xy_region(
            resolved_location,
            config,
            float(getattr(config.spawn, "forbidden_spawn_region_margin_cm", 18.0)),
        ):
            continue
        ceiling_hit = unreal.SystemLibrary.line_trace_single(
            world,
            resolved_location + unreal.Vector(0.0, 0.0, 10.0),
            resolved_location + unreal.Vector(0.0, 0.0, config.spawn.ceiling_trace_height_cm),
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )
        if _is_blocking_hit(ceiling_hit):
            continue

        if not _has_spawn_edge_clearance(world, grounded, trace_channel, ignore_actors, config):
            continue

        if not _has_spawn_support_patch(world, grounded, ignore_actors, config):
            continue

        return resolved_location

    raise RuntimeError("[DatasetEngine] Failed to validate any configured fixed spawn location.")


def spawn_character(
    world: object,
    character_set: CharacterAnimationSet,
    scene_label: str,
    rng,
    config: EngineConfig,
) -> SpawnedCharacter:
    validation_errors = []

    for _ in range(config.spawn.max_character_setup_attempts):
        compatible_animation = None
        animation_play_length_seconds = 0.0
        animation_section_end_frame_exclusive = config.sequence.section_end_frame_exclusive
        animation_playback_mode = "fit"
        spawn_location = get_safe_location(world, rng, config)
        trusted_ground_height_z = _trusted_ground_height_for_spawn_location(spawn_location, config)
        if bool(getattr(config.spawn, "force_zero_actor_rotation", True)):
            spawn_rotation = unreal.Rotator(0.0, 0.0, 0.0)
        else:
            spawn_rotation = unreal.Rotator(0.0, rng.uniform(-180.0, 180.0), 0.0)

        actor = _spawn_dataset_character_actor(
            spawn_location=spawn_location,
            spawn_rotation=spawn_rotation,
            scene_label=scene_label,
        )

        try:
            mesh_component = _resolve_skeletal_mesh_component(actor)
            if mesh_component is None:
                raise RuntimeError(
                    f"[DatasetEngine] Spawned actor for {scene_label} has no SkeletalMeshComponent: "
                    f"{actor.get_class().get_name() if actor is not None else '<none>'}"
                )
            _configure_spawned_mesh_component(mesh_component, character_set.skeletal_mesh)
            _stabilize_character_child_mesh_transform(actor, mesh_component)
            _hard_lock_actor_and_mesh_rotation_zero(actor, mesh_component, config)
            reference_pose_alignment = normalize_spawned_humanoid_actor(
                world=world,
                actor=actor,
                mesh_component=mesh_component,
                animation_asset=None,
                config=config,
                trusted_ground_height_z=trusted_ground_height_z,
                debug_label=f"{scene_label}_reference_pose",
            )
            reference_pose_alignment_error = _ground_alignment_compensation_failure(
                reference_pose_alignment,
                config,
            )
            if reference_pose_alignment_error is not None:
                validation_errors.append(
                    f"reference_pose: {reference_pose_alignment_error}"
                )
                continue

            compatible_animation, animation_play_length_seconds, animation_section_end_frame_exclusive, animation_playback_mode = _choose_valid_animation_for_actor(
                world=world,
                actor=actor,
                mesh_component=mesh_component,
                animations=character_set.animation_assets,
                rng=rng,
                config=config,
                validation_errors=validation_errors,
                trusted_ground_height_z=trusted_ground_height_z,
            )
            if compatible_animation is None:
                continue

            _apply_preview_animation_pose(mesh_component, compatible_animation, 0.0)
            focus_point = _compute_focus_point(actor)

            # --- diagnostic: final character state before sequence build ---
            _diag_landmarks = _extract_pose_landmarks(mesh_component)
            _diag_loc = actor.get_actor_location()
            _diag_rot = actor.get_actor_rotation()
            _diag_bounds_origin, _diag_bounds_extent = actor.get_actor_bounds(False)
            _diag_mesh_rel_loc = _get_component_relative_location(mesh_component)
            _diag_mesh_rel_rot = _get_component_relative_rotation(mesh_component)
            try:
                _diag_actor_class = actor.get_class().get_name()
            except Exception:
                _diag_actor_class = "<unknown>"
            unreal.log(
                f"[DatasetEngine][DIAG] Final spawn state for {scene_label} | "
                f"actor_class={_diag_actor_class} | "
                f"actor_loc=({_diag_loc.x:.1f}, {_diag_loc.y:.1f}, {_diag_loc.z:.1f}) | "
                f"actor_rot=({_diag_rot.pitch:.1f}, {_diag_rot.yaw:.1f}, {_diag_rot.roll:.1f}) | "
                f"mesh_rel_loc={_format_vector(_diag_mesh_rel_loc)} | "
                f"mesh_rel_rot={_format_rotator(_diag_mesh_rel_rot)} | "
                f"bounds_origin=({_diag_bounds_origin.x:.1f}, {_diag_bounds_origin.y:.1f}, {_diag_bounds_origin.z:.1f}) | "
                f"bounds_extent=({_diag_bounds_extent.x:.1f}, {_diag_bounds_extent.y:.1f}, {_diag_bounds_extent.z:.1f}) | "
                f"mesh_path={character_set.skeletal_mesh_path} | "
                f"anim={compatible_animation.get_name()} | "
                + " | ".join(
                    f"{k}=({v.x:.1f},{v.y:.1f},{v.z:.1f})"
                    for k, v in sorted(_diag_landmarks.items())
                    if v is not None
                )
            )

            return SpawnedCharacter(
                actor=actor,
                skeletal_mesh_component=mesh_component,
                mesh_asset=character_set.skeletal_mesh,
                animation_asset=compatible_animation,
                animation_play_length_seconds=animation_play_length_seconds,
                animation_section_end_frame_exclusive=animation_section_end_frame_exclusive,
                animation_playback_mode=animation_playback_mode,
                focus_point=focus_point,
                trusted_ground_height_z=trusted_ground_height_z,
            )
        finally:
            if actor is not None and compatible_animation is None:
                try:
                    unreal.EditorLevelLibrary.destroy_actor(actor)
                except Exception:
                    pass

    raise RuntimeError(
        "[DatasetEngine] Failed to spawn a character with a collision-safe non-penetrating animation. "
        f"Last validation errors: {validation_errors[-5:]}"
    )


def _configure_spawned_mesh_component(mesh_component, skeletal_mesh) -> None:
    mesh_component.set_editor_property("skeletal_mesh_asset", skeletal_mesh)
    try:
        mesh_component.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE)
    except Exception:
        pass
    mesh_component.set_editor_property("animation_mode", unreal.AnimationMode.ANIMATION_SINGLE_NODE)
    # Disable ALL physics so the character stays at its placed position during
    # PIE rendering.  SkeletalMeshActor defaults to collision profile
    # "PhysicsActor" which enables simulation during PIE.
    _disable_mesh_component_physics(mesh_component, skeletal_mesh)


def _hard_lock_actor_and_mesh_rotation_zero(actor, mesh_component, config: Optional[EngineConfig] = None) -> None:
    if not bool(getattr(getattr(config, "spawn", None), "hard_lock_character_actor_and_mesh_rotation_zero", False)):
        return
    _safe_set_actor_rotation(actor, unreal.Rotator(0.0, 0.0, 0.0))
    if _can_adjust_mesh_relative_rotation(actor, mesh_component):
        _set_component_relative_rotation(mesh_component, unreal.Rotator(0.0, 0.0, 0.0))


def _stabilize_character_child_mesh_transform(actor, mesh_component) -> None:
    if actor is None or mesh_component is None:
        return
    if _resolve_capsule_component(actor) is None:
        return
    if _get_root_component(actor) == mesh_component:
        return

    relative_rotation = _get_component_relative_rotation(mesh_component)
    if relative_rotation is not None:
        stabilized_rotation = unreal.Rotator(
            0.0,
            float(relative_rotation.yaw),
            0.0,
        )
        if not _rotators_are_close(relative_rotation, stabilized_rotation):
            _set_component_relative_rotation(mesh_component, stabilized_rotation)

    relative_location = _get_component_relative_location(mesh_component)
    if relative_location is not None:
        stabilized_location = unreal.Vector(
            0.0,
            0.0,
            float(relative_location.z),
        )
        if (
            abs(float(relative_location.x) - float(stabilized_location.x)) > 1e-3
            or abs(float(relative_location.y) - float(stabilized_location.y)) > 1e-3
            or abs(float(relative_location.z) - float(stabilized_location.z)) > 1e-3
        ):
            _set_component_relative_location(mesh_component, stabilized_location)


def _spawn_dataset_character_actor(spawn_location, spawn_rotation, scene_label: str):
    spawn_candidates = []
    try:
        spawn_candidates.append(("Character", unreal.Character.static_class()))
    except Exception:
        pass
    try:
        spawn_candidates.append(("SkeletalMeshActor", unreal.SkeletalMeshActor.static_class()))
    except Exception:
        pass

    spawn_errors = []
    for actor_type_name, actor_class in spawn_candidates:
        try:
            actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
                actor_class,
                spawn_location,
                spawn_rotation,
            )
        except Exception as exc:
            spawn_errors.append(f"{actor_type_name}: {exc}")
            continue

        if actor is None:
            spawn_errors.append(f"{actor_type_name}: spawn returned None")
            continue

        try:
            actor.set_actor_label(f"{scene_label}_Character")
        except Exception:
            pass

        _configure_spawned_actor_runtime_state(actor)
        unreal.log(f"[DatasetEngine] Spawned {actor_type_name} for {scene_label}.")
        return actor

    raise RuntimeError(
        "[DatasetEngine] Failed to spawn a character actor. "
        f"Tried: {spawn_errors if spawn_errors else '<no candidates>'}"
    )


def _configure_spawned_actor_runtime_state(actor) -> None:
    if actor is None:
        return

    try:
        actor.set_actor_enable_collision(False)
    except Exception:
        pass

    capsule_component = _resolve_capsule_component(actor)
    if capsule_component is not None:
        try:
            capsule_component.set_collision_profile_name("NoCollision", True)
        except Exception:
            try:
                capsule_component.set_collision_profile_name("NoCollision")
            except Exception:
                pass
        try:
            capsule_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        except Exception:
            pass
        try:
            capsule_component.set_simulate_physics(False)
        except Exception:
            pass
        try:
            capsule_component.set_enable_gravity(False)
        except Exception:
            pass

    movement_component = _resolve_character_movement_component(actor)
    if movement_component is not None:
        try:
            movement_component.stop_movement_immediately()
        except Exception:
            pass
        try:
            movement_component.disable_movement()
        except Exception:
            pass
        try:
            movement_component.set_component_tick_enabled(False)
        except Exception:
            pass
        try:
            movement_component.set_editor_property("gravity_scale", 0.0)
        except Exception:
            pass


# ---------- empty PhysicsAsset management ----------

_empty_physics_asset_cache = None


def _get_or_create_empty_physics_asset():
    """Return a persistent empty PhysicsAsset (zero bodies).

    Reuse a single empty PhysicsAsset instance to avoid per-spawn overhead.
    We intentionally do not use UPhysicsAssetFactory here: in UE 5.5 that
    factory requires a target skeletal mesh and opens modal dialogs during
    scripted execution, which interrupts unattended dataset generation.
    """
    global _empty_physics_asset_cache
    if _empty_physics_asset_cache is not None:
        return _empty_physics_asset_cache

    # Create a transient empty PhysicsAsset directly. This avoids the factory's
    # modal "Must specify a valid skeletal mesh..." dialog and has been
    # sufficient for component-level physics_asset_override usage.
    try:
        pa = unreal.new_object(type=unreal.PhysicsAsset, name="EmptyPhysAsset_Transient")
        if pa is not None:
            _empty_physics_asset_cache = pa
            unreal.log("[DatasetEngine] Using transient empty PhysicsAsset for physics-free rendering.")
            return pa
    except Exception as exc:
        unreal.log_warning(f"[DatasetEngine] Failed to create transient empty PhysicsAsset: {exc}")

    unreal.log_warning("[DatasetEngine] Failed to create an empty PhysicsAsset. Falling back to None override.")
    return None


def _restore_mesh_physics_asset_if_cleared(skeletal_mesh, results: dict) -> None:
    """If a prior run cleared the mesh's own PhysicsAsset, try to find and restore it."""
    try:
        current_pa = skeletal_mesh.get_editor_property("physics_asset")
        if current_pa is not None:
            return  # Nothing to restore.
    except Exception:
        return

    # The mesh's PhysicsAsset is None — likely cleared by a prior run.
    # Try to find the matching PhysicsAsset by naming convention.
    mesh_name = skeletal_mesh.get_name()
    mesh_path = skeletal_mesh.get_path_name().rsplit(".", 1)[0]
    mesh_dir = mesh_path.rsplit("/", 1)[0] if "/" in mesh_path else "/Game"
    candidates = [
        f"{mesh_dir}/{mesh_name}_PhysicsAsset",
        f"{mesh_dir}/{mesh_name}_Physics",
        f"{mesh_dir}/{mesh_name}_PhysAsset",
    ]
    for candidate_path in candidates:
        if unreal.EditorAssetLibrary.does_asset_exist(candidate_path):
            try:
                pa = unreal.EditorAssetLibrary.load_asset(candidate_path)
                if pa is not None:
                    skeletal_mesh.set_editor_property("physics_asset", pa)
                    results["mesh_pa_restore"] = f"ok({candidate_path})"
                    unreal.log(f"[DatasetEngine] Restored mesh PhysicsAsset from {candidate_path}")
                    return
            except Exception:
                pass

    results["mesh_pa_restore"] = "skipped(no candidate found)"


# ---------- end empty PhysicsAsset management ----------


def _disable_mesh_component_physics(mesh_component, skeletal_mesh=None) -> None:
    """Aggressively disable every physics path on a SkeletalMeshComponent.

    Setting ``physics_asset_override`` to *None* just *removes the override*
    and falls back to the mesh asset's own PhysicsAsset, so physics bodies
    still exist during PIE.  Instead we create (or reuse) an **empty**
    PhysicsAsset — one with zero bodies — and set it as the override.  This
    keeps the mesh renderable while guaranteeing no physics bodies are
    created.
    """
    results = {}

    # 0. *** KEY FIX *** Set an EMPTY PhysicsAsset as the component override.
    #    An empty PhysicsAsset has zero bodies → no physics simulation in PIE.
    #    We must NOT set the override to None (that falls back to the mesh
    #    default) and must NOT clear the mesh asset's own PhysicsAsset (that
    #    can break rendering / skinning).
    empty_pa = _get_or_create_empty_physics_asset()
    if empty_pa is not None:
        try:
            mesh_component.set_editor_property("physics_asset_override", empty_pa)
            results["pa_override"] = "ok(empty)"
        except Exception as exc:
            results["pa_override"] = str(exc)
    else:
        # Fallback: clear the override (less reliable but still try).
        for prop in ("physics_asset_override", "phys_asset", "physics_asset"):
            try:
                mesh_component.set_editor_property(prop, None)
                results[prop] = "ok(None)"
                break
            except Exception as exc:
                results[prop] = str(exc)

    # 1. Also restore the mesh asset's PhysicsAsset if a prior run cleared it.
    if skeletal_mesh is not None:
        _restore_mesh_physics_asset_if_cleared(skeletal_mesh, results)

    # 2. Switch collision profile away from PhysicsActor.
    try:
        mesh_component.set_collision_profile_name("NoCollision", True)
        results["profile"] = "ok"
    except Exception:
        try:
            mesh_component.set_collision_profile_name("NoCollision")
            results["profile"] = "ok(1arg)"
        except Exception:
            try:
                mesh_component.set_editor_property("collision_profile_name", "NoCollision")
                results["profile"] = "ok(prop)"
            except Exception as exc:
                results["profile"] = str(exc)

    # 3. Disable physics simulation.
    try:
        mesh_component.set_simulate_physics(False)
        results["sim_phys"] = "ok"
    except Exception:
        try:
            mesh_component.set_editor_property("simulate_physics", False)
            results["sim_phys"] = "ok(prop)"
        except Exception as exc:
            results["sim_phys"] = str(exc)

    # 4. Disable collision.
    try:
        mesh_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        results["collision"] = "ok"
    except Exception as exc:
        results["collision"] = str(exc)

    # 5. Disable gravity.
    try:
        mesh_component.set_enable_gravity(False)
        results["gravity"] = "ok"
    except Exception:
        try:
            mesh_component.set_editor_property("enable_gravity", False)
            results["gravity"] = "ok(prop)"
        except Exception as exc:
            results["gravity"] = str(exc)

    # 6. Body instance: set to kinematic.
    try:
        body_instance = mesh_component.get_editor_property("body_instance")
        if body_instance is not None:
            body_instance.set_editor_property("simulate_physics", False)
            body_instance.set_editor_property("enable_gravity", False)
            try:
                body_instance.set_editor_property("collision_enabled", unreal.CollisionEnabled.NO_COLLISION)
            except Exception:
                pass
            results["body_inst"] = "ok"
    except Exception as exc:
        results["body_inst"] = str(exc)

    unreal.log(f"[DatasetEngine][DIAG] Physics disable results: {results}")
    try:
        mesh_component.set_update_animation_in_editor(True)
    except Exception:
        pass
    try:
        mesh_component.set_editor_property(
            "visibility_based_anim_tick_option",
            unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES,
        )
    except Exception:
        pass


def normalize_spawned_humanoid_actor(
    world,
    actor,
    mesh_component=None,
    animation_asset=None,
    config: Optional[EngineConfig] = None,
    trusted_ground_height_z: Optional[float] = None,
    debug_label: str = "",
):
    if actor is None or config is None:
        return {}

    mesh_component = mesh_component or _resolve_skeletal_mesh_component(actor)
    if mesh_component is None:
        warning_message = f"[DatasetEngine] No skeletal mesh component available for {_actor_debug_label(actor)}."
        unreal.log_warning(warning_message)
        return {"warning": warning_message}

    spawn_cfg = config.spawn
    debug_label = debug_label or _actor_debug_label(actor)
    _hard_lock_actor_and_mesh_rotation_zero(actor, mesh_component, config)
    original_actor_rotation = actor.get_actor_rotation()
    original_mesh_relative_rotation = _get_component_relative_rotation(mesh_component)
    original_mesh_relative_location = _get_component_relative_location(mesh_component)
    actor_snap_delta_z = 0.0
    mesh_snap_delta_z = 0.0
    bounds_snap_delta_z = 0.0
    floor_trace_ok = False
    applied_mesh_rotation = False
    mesh_relative_rotation_safe = _can_adjust_mesh_relative_rotation(actor, mesh_component)
    mesh_relative_location_safe = _can_adjust_mesh_relative_location(actor, mesh_component)
    support_source = "unknown"
    capsule_component = None

    target_actor_rotation = _target_spawn_actor_rotation(original_actor_rotation, config)
    _safe_set_actor_rotation(actor, target_actor_rotation)
    _refresh_preview_pose(mesh_component, animation_asset)

    initial_landmarks = _extract_pose_landmarks(mesh_component)
    initial_error = _validate_upright_pose_landmarks(initial_landmarks, config, 0.0)

    chosen_mesh_relative_rotation = original_mesh_relative_rotation
    if (
        bool(getattr(spawn_cfg, "enforce_initial_world_upright_pose", True))
        and bool(getattr(spawn_cfg, "auto_correct_mesh_component_rotation", True))
        and not bool(getattr(spawn_cfg, "hard_lock_character_actor_and_mesh_rotation_zero", False))
        and mesh_relative_rotation_safe
        and original_mesh_relative_rotation is not None
    ):
        chosen_mesh_relative_rotation, corrected_error = _find_best_mesh_relative_rotation_for_pose(
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=animation_asset,
            config=config,
            base_relative_rotation=original_mesh_relative_rotation,
            target_actor_rotation=target_actor_rotation,
        )
        if chosen_mesh_relative_rotation is not None:
            _set_component_relative_rotation(mesh_component, chosen_mesh_relative_rotation)
            _safe_set_actor_rotation(actor, target_actor_rotation)
            _refresh_preview_pose(mesh_component, animation_asset)
            applied_mesh_rotation = not _rotators_are_close(
                chosen_mesh_relative_rotation,
                original_mesh_relative_rotation,
            )
            initial_error = corrected_error

    current_pose_landmarks = _extract_pose_landmarks(mesh_component)
    preserve_fixed_spawn_z = (
        bool(getattr(spawn_cfg, "fixed_spawn_locations_cm", ()))
        and bool(getattr(spawn_cfg, "respect_fixed_spawn_location_z", False))
    )
    ground_probe_origin = (
        _foot_contact_bottom_location(current_pose_landmarks, config=config)
        or current_pose_landmarks.get("pelvis")
        or actor.get_actor_location()
    )
    ground_height_z = _resolve_ground_height_for_pose(
        world=world,
        probe_location=ground_probe_origin,
        actor=actor,
        config=config,
        trusted_ground_height_z=trusted_ground_height_z,
        min_normal_z=float(getattr(spawn_cfg, "support_ground_normal_z", spawn_cfg.min_ground_normal_z)),
    )
    floor_trace_ok = ground_height_z is not None
    max_alignment_cm = max(0.0, float(getattr(spawn_cfg, "max_initial_ground_alignment_cm", 180.0)))

    if ground_height_z is None:
        unreal.log_warning(
            f"[DatasetEngine] Floor trace failed during upright correction for {debug_label}. "
            "Keeping current actor location."
        )
    else:
        support_bottom_z, support_source = _resolve_ground_support_bottom_z(
            actor,
            current_pose_landmarks,
            config=config,
        )
        actor_snap_delta_z = float(ground_height_z) - float(support_bottom_z)
        # _trace_ground_height subtracts character_ground_offset_cm from the trace
        # impact point, which is intended for capsule-based characters where the
        # capsule bottom naturally sits above the visible feet.  For actors whose
        # support comes from foot bones or bounding-box bottom (no capsule), this
        # offset pushes the character underground.  Compensate here.
        if support_source != "capsule":
            actor_snap_delta_z += float(getattr(spawn_cfg, "character_ground_offset_cm", 6.0))
        if not preserve_fixed_spawn_z and 1e-3 < abs(actor_snap_delta_z) <= max_alignment_cm:
            current_location = actor.get_actor_location()
            aligned_location = unreal.Vector(
                current_location.x,
                current_location.y,
                current_location.z + actor_snap_delta_z,
            )
            try:
                actor.set_actor_location(aligned_location, False, False)
            except Exception:
                actor_snap_delta_z = 0.0
            _refresh_preview_pose(mesh_component, animation_asset)
            current_pose_landmarks = _extract_pose_landmarks(mesh_component)
        elif preserve_fixed_spawn_z and abs(actor_snap_delta_z) > 2.0:
            unreal.log(
                f"[DatasetEngine] Preserving fixed spawn Z for {debug_label}; "
                f"predicted ground snap delta {actor_snap_delta_z:.1f} cm from {support_source}."
            )

        capsule_component = _resolve_capsule_component(actor)
        if (
            capsule_component is not None
            and bool(getattr(spawn_cfg, "auto_correct_mesh_component_location_to_feet", True))
            and mesh_relative_location_safe
        ):
            per_foot_alignment = _apply_per_foot_ground_clearance_alignment(
                world=world,
                actor=actor,
                mesh_component=mesh_component,
                pose_landmarks=current_pose_landmarks,
                config=config,
                trusted_ground_height_z=trusted_ground_height_z,
                animation_asset=animation_asset,
            )
            mesh_snap_delta_z += float(per_foot_alignment.get("delta_z", 0.0))
            if bool(per_foot_alignment.get("applied", False)):
                current_pose_landmarks = _extract_pose_landmarks(mesh_component)

    has_canonical_foot_contacts = _foot_bottom_z(current_pose_landmarks, config=config) is not None
    skip_mesh_bounds_ground_alignment = (
        has_canonical_foot_contacts
        and bool(getattr(spawn_cfg, "skip_mesh_bounds_ground_alignment_when_foot_contacts_available", True))
    )
    if skip_mesh_bounds_ground_alignment:
        precise_ground_alignment = {
            "trace_ok": False,
            "applied": False,
            "ground_z": None,
            "bottom_offset_z": None,
            "actor_delta_z": 0.0,
        }
    else:
        precise_ground_alignment = _precise_ground_align_actor_with_mesh_bounds(
            world=world,
            actor=actor,
            mesh_component=mesh_component,
            config=config,
            animation_asset=animation_asset,
            debug_label=debug_label,
        )
    floor_trace_ok = floor_trace_ok or bool(precise_ground_alignment.get("trace_ok", False))
    bounds_snap_delta_z = float(precise_ground_alignment.get("actor_delta_z", 0.0))
    if bool(precise_ground_alignment.get("applied", False)):
        current_pose_landmarks = _extract_pose_landmarks(mesh_component)
        if (
            capsule_component is not None
            and bool(getattr(spawn_cfg, "auto_correct_mesh_component_location_to_feet", True))
            and mesh_relative_location_safe
        ):
            per_foot_alignment = _apply_per_foot_ground_clearance_alignment(
                world=world,
                actor=actor,
                mesh_component=mesh_component,
                pose_landmarks=current_pose_landmarks,
                config=config,
                trusted_ground_height_z=trusted_ground_height_z,
                animation_asset=animation_asset,
            )
            mesh_snap_delta_z += float(per_foot_alignment.get("delta_z", 0.0))
            if bool(per_foot_alignment.get("applied", False)):
                current_pose_landmarks = _extract_pose_landmarks(mesh_component)

    _safe_set_actor_rotation(actor, target_actor_rotation)
    _hard_lock_actor_and_mesh_rotation_zero(actor, mesh_component, config)
    _refresh_preview_pose(mesh_component, animation_asset)
    current_pose_landmarks = _extract_pose_landmarks(mesh_component)
    final_error = _validate_upright_pose_landmarks(current_pose_landmarks, config, 0.0)
    current_actor_rotation = actor.get_actor_rotation()
    actor_rotation_ok = _is_rotation_within_expected_limits(current_actor_rotation, config)
    if (
        not actor_rotation_ok
        and bool(getattr(spawn_cfg, "warn_on_actor_rotation_deviation", True))
    ):
        unreal.log_warning(
            f"[DatasetEngine] {debug_label} actor rotation deviates from expected spawn rotation: "
            f"{_format_rotator(current_actor_rotation)}"
        )
    if final_error is not None and bool(getattr(spawn_cfg, "warn_on_pose_correction_failure", True)):
        unreal.log_warning(
            f"[DatasetEngine] {debug_label} still not upright after correction: {final_error} | "
            f"actor_rot={_format_rotator(actor.get_actor_rotation())} | "
            f"mesh_rel_rot={_format_rotator(_get_component_relative_rotation(mesh_component))}"
        )
    elif (
        applied_mesh_rotation
        or abs(actor_snap_delta_z) > 1e-3
        or abs(mesh_snap_delta_z) > 1e-3
        or abs(bounds_snap_delta_z) > 1e-3
        or not actor_rotation_ok
    ):
        unreal.log(
            f"[DatasetEngine] Upright correction applied for {debug_label} | "
            f"actor_rot={_format_rotator(original_actor_rotation)} -> {_format_rotator(actor.get_actor_rotation())} | "
            f"mesh_rel_rot={_format_rotator(original_mesh_relative_rotation)} -> "
            f"{_format_rotator(_get_component_relative_rotation(mesh_component))} | "
            f"mesh_rel_loc={_format_vector(original_mesh_relative_location)} -> "
            f"{_format_vector(_get_component_relative_location(mesh_component))} | "
            f"floor_trace_ok={floor_trace_ok} | actor_snap_delta_z={actor_snap_delta_z:.1f} | "
            f"mesh_snap_delta_z={mesh_snap_delta_z:.1f} | bounds_snap_delta_z={bounds_snap_delta_z:.1f}"
        )

    return {
        "initial_error": initial_error,
        "final_error": final_error,
        "actor_rotation_ok": actor_rotation_ok,
        "floor_trace_ok": floor_trace_ok,
        "actor_snap_delta_z": actor_snap_delta_z,
        "mesh_snap_delta_z": mesh_snap_delta_z,
        "bounds_snap_delta_z": bounds_snap_delta_z,
        "support_source": support_source,
        "preserve_fixed_spawn_z": preserve_fixed_spawn_z,
        "mesh_bounds_grounded": bool(precise_ground_alignment.get("applied", False)),
        "capsule_component_present": capsule_component is not None,
    }


def _resolve_skeletal_mesh_component(actor):
    candidate_component = None
    for attribute_name in ("skeletal_mesh_component", "mesh", "mesh_component"):
        try:
            candidate_component = getattr(actor, attribute_name)
        except Exception:
            candidate_component = None
        if isinstance(candidate_component, unreal.SkeletalMeshComponent):
            return candidate_component

    for property_name in ("skeletal_mesh_component", "mesh"):
        try:
            candidate_component = actor.get_editor_property(property_name)
        except Exception:
            candidate_component = None
        if isinstance(candidate_component, unreal.SkeletalMeshComponent):
            return candidate_component

    try:
        candidate_component = actor.get_component_by_class(unreal.SkeletalMeshComponent)
    except Exception:
        candidate_component = None
    if isinstance(candidate_component, unreal.SkeletalMeshComponent):
        return candidate_component

    return None


def _resolve_capsule_component(actor):
    try:
        capsule_component = actor.get_component_by_class(unreal.CapsuleComponent)
    except Exception:
        capsule_component = None
    if isinstance(capsule_component, unreal.CapsuleComponent):
        return capsule_component

    for attribute_name in ("capsule_component",):
        try:
            capsule_component = getattr(actor, attribute_name)
        except Exception:
            capsule_component = None
        if isinstance(capsule_component, unreal.CapsuleComponent):
            return capsule_component

    for property_name in ("capsule_component",):
        try:
            capsule_component = actor.get_editor_property(property_name)
        except Exception:
            capsule_component = None
        if isinstance(capsule_component, unreal.CapsuleComponent):
            return capsule_component

    return None


def _resolve_character_movement_component(actor):
    if actor is None:
        return None

    try:
        movement_component = actor.get_movement_component()
    except Exception:
        movement_component = None
    if movement_component is not None:
        return movement_component

    try:
        movement_component = actor.get_component_by_class(unreal.CharacterMovementComponent)
    except Exception:
        movement_component = None
    if movement_component is not None:
        return movement_component

    for attribute_name in ("character_movement", "movement_component"):
        try:
            movement_component = getattr(actor, attribute_name)
        except Exception:
            movement_component = None
        if movement_component is not None:
            return movement_component

    for property_name in ("character_movement", "movement_component"):
        try:
            movement_component = actor.get_editor_property(property_name)
        except Exception:
            movement_component = None
        if movement_component is not None:
            return movement_component

    return None


def _get_root_component(actor):
    if actor is None:
        return None
    try:
        return actor.get_root_component()
    except Exception:
        pass
    for property_name in ("root_component",):
        try:
            root_component = actor.get_editor_property(property_name)
        except Exception:
            root_component = None
        if root_component is not None:
            return root_component
    return None


def _component_uses_absolute_transform(component, property_name: str) -> bool:
    if component is None:
        return False
    method_name = f"is_using_absolute_{property_name}"
    try:
        method = getattr(component, method_name)
    except Exception:
        method = None
    if callable(method):
        try:
            return bool(method())
        except Exception:
            pass
    editor_property_name = f"absolute_{property_name}"
    try:
        return bool(component.get_editor_property(editor_property_name))
    except Exception:
        return False


def _is_component_actor_root(actor, component) -> bool:
    if actor is None or component is None:
        return False
    root_component = _get_root_component(actor)
    if root_component is None:
        return False
    return root_component == component


def _can_adjust_mesh_relative_rotation(actor, component) -> bool:
    return (
        component is not None
        and not _is_component_actor_root(actor, component)
        and not _component_uses_absolute_transform(component, "rotation")
    )


def _can_adjust_mesh_relative_location(actor, component) -> bool:
    return (
        component is not None
        and not _is_component_actor_root(actor, component)
        and not _component_uses_absolute_transform(component, "location")
    )


def _find_best_mesh_relative_rotation_for_pose(
    actor,
    mesh_component,
    animation_asset,
    config: EngineConfig,
    base_relative_rotation,
    target_actor_rotation=None,
):
    best_rotation = base_relative_rotation
    _set_component_relative_rotation(mesh_component, base_relative_rotation)
    if target_actor_rotation is not None:
        _safe_set_actor_rotation(actor, target_actor_rotation)
    _refresh_preview_pose(mesh_component, animation_asset)
    best_landmarks = _extract_pose_landmarks(mesh_component)
    best_error = _validate_upright_pose_landmarks(best_landmarks, config, 0.0)
    best_score = _upright_candidate_score(actor, best_landmarks, config, best_error)

    candidate_deltas = _UPRIGHT_MESH_ROTATION_CANDIDATES_DEG
    if _resolve_capsule_component(actor) is not None and _get_root_component(actor) != mesh_component:
        candidate_deltas = (
            (0.0, 0.0, 0.0),
            (0.0, 90.0, 0.0),
            (0.0, -90.0, 0.0),
            (0.0, 180.0, 0.0),
        )

    for delta_pitch, delta_yaw, delta_roll in candidate_deltas[1:]:
        candidate_rotation = unreal.Rotator(
            float(base_relative_rotation.pitch) + float(delta_pitch),
            float(base_relative_rotation.yaw) + float(delta_yaw),
            float(base_relative_rotation.roll) + float(delta_roll),
        )
        _set_component_relative_rotation(mesh_component, candidate_rotation)
        if target_actor_rotation is not None:
            _safe_set_actor_rotation(actor, target_actor_rotation)
        _refresh_preview_pose(mesh_component, animation_asset)
        candidate_landmarks = _extract_pose_landmarks(mesh_component)
        candidate_error = _validate_upright_pose_landmarks(candidate_landmarks, config, 0.0)
        candidate_score = _upright_candidate_score(actor, candidate_landmarks, config, candidate_error)
        if candidate_score > best_score:
            best_rotation = candidate_rotation
            best_score = candidate_score
            best_error = candidate_error

    _set_component_relative_rotation(mesh_component, best_rotation)
    if target_actor_rotation is not None:
        _safe_set_actor_rotation(actor, target_actor_rotation)
    _refresh_preview_pose(mesh_component, animation_asset)
    return best_rotation, best_error


def _upright_candidate_score(actor, pose_landmarks, config: EngineConfig, validation_error=None) -> float:
    validation_error = (
        validation_error
        if validation_error is not None
        else _validate_upright_pose_landmarks(pose_landmarks, config, 0.0)
    )
    pose_metrics = _measure_upright_pose_metrics(pose_landmarks)
    if pose_metrics is None:
        bounds_score = _bounds_upright_score(actor)
        return (1000.0 if validation_error is None else 0.0) + bounds_score

    base_score = min(pose_metrics["body_up_dot"], pose_metrics["support_up_dot"]) * 1000.0
    base_score += min(pose_metrics["head_to_feet_cm"], 250.0)
    base_score -= (pose_metrics["body_horizontal_cm"] + pose_metrics["support_horizontal_cm"]) * 0.5
    if validation_error is None:
        base_score += 100000.0
    return base_score


def _measure_upright_pose_metrics(pose_landmarks):
    head_location = pose_landmarks.get("head")
    pelvis_location = pose_landmarks.get("pelvis")
    left_foot_location = pose_landmarks.get("left_foot")
    right_foot_location = pose_landmarks.get("right_foot")

    foot_candidates = [location for location in (left_foot_location, right_foot_location) if location is not None]
    if head_location is None or pelvis_location is None or not foot_candidates:
        return None

    foot_center = unreal.Vector(
        sum(float(location.x) for location in foot_candidates) / float(len(foot_candidates)),
        sum(float(location.y) for location in foot_candidates) / float(len(foot_candidates)),
        sum(float(location.z) for location in foot_candidates) / float(len(foot_candidates)),
    )
    body_vector = unreal.Vector(
        float(head_location.x) - float(pelvis_location.x),
        float(head_location.y) - float(pelvis_location.y),
        float(head_location.z) - float(pelvis_location.z),
    )
    support_vector = unreal.Vector(
        float(pelvis_location.x) - float(foot_center.x),
        float(pelvis_location.y) - float(foot_center.y),
        float(pelvis_location.z) - float(foot_center.z),
    )
    body_length_cm = _vector_length(body_vector)
    support_length_cm = _vector_length(support_vector)
    if body_length_cm <= 1e-3 or support_length_cm <= 1e-3:
        return None

    foot_z = min(float(location.z) for location in foot_candidates)
    return {
        "head_to_feet_cm": float(head_location.z) - foot_z,
        "body_horizontal_cm": math.hypot(float(body_vector.x), float(body_vector.y)),
        "support_horizontal_cm": math.hypot(float(support_vector.x), float(support_vector.y)),
        "body_up_dot": float(body_vector.z) / body_length_cm,
        "support_up_dot": float(support_vector.z) / support_length_cm,
    }


def _bounds_upright_score(actor) -> float:
    bounds_origin, bounds_extent = actor.get_actor_bounds(False)
    horizontal_extent = max(float(bounds_extent.x), float(bounds_extent.y), 1e-3)
    return float(bounds_extent.z) / horizontal_extent


def _resolve_ground_support_bottom_z(actor, pose_landmarks, config: Optional[EngineConfig] = None):
    foot_bottom_z = _foot_bottom_z(pose_landmarks, config=config)
    if foot_bottom_z is not None:
        return foot_bottom_z, "foot_contact"

    capsule_bottom_z = _capsule_bottom_z(actor)
    if capsule_bottom_z is not None:
        return capsule_bottom_z, "capsule"

    bounds_origin, bounds_extent = actor.get_actor_bounds(False)
    return float(bounds_origin.z) - float(bounds_extent.z), "bounds"


def _foot_bottom_z(pose_landmarks, config: Optional[EngineConfig] = None) -> Optional[float]:
    foot_bottom_location = _foot_contact_bottom_location(pose_landmarks, config=config)
    if foot_bottom_location is None:
        return None
    return float(foot_bottom_location.z)


def _foot_contact_bottom_location(pose_landmarks, config: Optional[EngineConfig] = None):
    bottom_location = None
    for foot_side in ("left", "right"):
        for _landmark_name, location in _foot_contact_landmarks(pose_landmarks, foot_side, config=config):
            if bottom_location is None or float(location.z) < float(bottom_location.z):
                bottom_location = location
    return bottom_location


def _clone_vector_with_z_offset(location, z_offset_cm: float):
    return unreal.Vector(
        float(location.x),
        float(location.y),
        float(location.z) + float(z_offset_cm),
    )


def _foot_contact_landmarks(pose_landmarks, foot_side: str, config: Optional[EngineConfig] = None):
    use_canonical_contacts = True
    if config is not None:
        use_canonical_contacts = bool(getattr(config.spawn, "use_canonical_foot_contact_bottom", True))
    if use_canonical_contacts:
        return _canonical_foot_contact_landmarks(pose_landmarks, foot_side, config=config)

    landmark_names = ()
    if str(foot_side).lower() == "left":
        landmark_names = ("left_heel", "left_foot", "left_ball")
    elif str(foot_side).lower() == "right":
        landmark_names = ("right_heel", "right_foot", "right_ball")

    return _dedupe_foot_contact_landmarks(pose_landmarks, landmark_names, config=config)


def _canonical_foot_contact_landmarks(pose_landmarks, foot_side: str, config: Optional[EngineConfig] = None):
    foot_side = str(foot_side).lower()
    if foot_side == "left":
        sole_landmark_names = ("left_heel", "left_ball")
        fallback_landmark_names = ("left_foot",)
    elif foot_side == "right":
        sole_landmark_names = ("right_heel", "right_ball")
        fallback_landmark_names = ("right_foot",)
    else:
        return []

    sole_landmarks = _dedupe_foot_contact_landmarks(pose_landmarks, sole_landmark_names, config=config)
    if sole_landmarks:
        return sole_landmarks
    return _dedupe_foot_contact_landmarks(
        pose_landmarks,
        fallback_landmark_names,
        config=config,
        apply_fallback_sole_offset=True,
    )


def _dedupe_foot_contact_landmarks(
    pose_landmarks,
    landmark_names,
    config: Optional[EngineConfig] = None,
    apply_fallback_sole_offset: bool = False,
):
    contact_landmarks = []
    seen_positions = set()
    fallback_sole_offset_cm = 0.0
    if apply_fallback_sole_offset:
        fallback_sole_offset_cm = max(
            0.0,
            float(getattr(config.spawn, "fallback_foot_bone_to_sole_offset_cm", 0.0))
            if config is not None
            else 0.0,
        )
    for landmark_name in landmark_names:
        location = pose_landmarks.get(landmark_name) if pose_landmarks else None
        if location is None:
            continue
        if apply_fallback_sole_offset and fallback_sole_offset_cm > 0.0:
            location = _clone_vector_with_z_offset(location, -fallback_sole_offset_cm)
        dedupe_key = (
            round(float(location.x), 3),
            round(float(location.y), 3),
            round(float(location.z), 3),
        )
        if dedupe_key in seen_positions:
            continue
        seen_positions.add(dedupe_key)
        contact_landmarks.append((landmark_name, location))
    return contact_landmarks


def _effective_ground_contact_clearance_cm(config: EngineConfig) -> float:
    requested_clearance_cm = float(getattr(config.spawn, "ground_contact_clearance_cm", 0.0))
    max_penetration_cm = max(
        0.0,
        float(getattr(config.spawn, "max_ground_penetration_cm", 4.0)),
        float(getattr(config.spawn, "max_support_foot_penetration_cm", 4.0)),
    )
    return max(-max_penetration_cm, requested_clearance_cm)


def _apply_per_foot_ground_clearance_alignment(
    world,
    actor,
    mesh_component,
    pose_landmarks,
    config: EngineConfig,
    trusted_ground_height_z: Optional[float] = None,
    animation_asset=None,
):
    if actor is None or mesh_component is None:
        return {
            "applied": False,
            "delta_z": 0.0,
        }

    desired_clearance_cm = _effective_ground_contact_clearance_cm(config)
    max_alignment_cm = max(
        0.0,
        float(getattr(config.spawn, "max_initial_ground_alignment_cm", 180.0)),
    )

    required_delta_z = None
    for foot_side in ("left", "right"):
        contact_landmarks = _foot_contact_landmarks(pose_landmarks, foot_side, config=config)
        if not contact_landmarks:
            continue

        foot_required_delta_z = None
        for _landmark_name, landmark_location in contact_landmarks:
            foot_ground_height_z = _resolve_ground_height_for_pose(
                world=world,
                probe_location=landmark_location,
                actor=actor,
                config=config,
                trusted_ground_height_z=trusted_ground_height_z,
                min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
            )
            if foot_ground_height_z is None:
                continue

            contact_delta_z = (float(foot_ground_height_z) + desired_clearance_cm) - float(landmark_location.z)
            if foot_required_delta_z is None:
                foot_required_delta_z = float(contact_delta_z)
            else:
                foot_required_delta_z = max(float(foot_required_delta_z), float(contact_delta_z))

        if foot_required_delta_z is None:
            continue
        if required_delta_z is None:
            required_delta_z = float(foot_required_delta_z)
        else:
            required_delta_z = max(float(required_delta_z), float(foot_required_delta_z))

    if required_delta_z is None or abs(float(required_delta_z)) <= 0.1:
        return {
            "applied": False,
            "delta_z": 0.0,
        }

    if max_alignment_cm > 0.0 and abs(float(required_delta_z)) > max_alignment_cm:
        return {
            "applied": False,
            "delta_z": float(required_delta_z),
        }

    relative_location = _get_component_relative_location(mesh_component)
    if relative_location is None:
        return {
            "applied": False,
            "delta_z": 0.0,
        }

    corrected_relative_location = unreal.Vector(
        float(relative_location.x),
        float(relative_location.y),
        float(relative_location.z) + float(required_delta_z),
    )
    _set_component_relative_location(mesh_component, corrected_relative_location)
    _refresh_preview_pose(mesh_component, animation_asset)
    return {
        "applied": True,
        "delta_z": float(required_delta_z),
    }


def _capsule_bottom_z(actor) -> Optional[float]:
    capsule_component = _resolve_capsule_component(actor)
    if capsule_component is None:
        return None

    capsule_location = _component_world_location(capsule_component)
    if capsule_location is None:
        return None

    scaled_half_height = None
    try:
        scaled_half_height = float(capsule_component.get_scaled_capsule_half_height())
    except Exception:
        try:
            capsule_half_height = float(capsule_component.get_editor_property("capsule_half_height"))
            capsule_scale = capsule_component.get_component_scale()
            scaled_half_height = capsule_half_height * float(capsule_scale.z)
        except Exception:
            scaled_half_height = None

    if scaled_half_height is None:
        return None

    return float(capsule_location.z) - scaled_half_height


def _component_world_location(component):
    try:
        return component.get_component_location()
    except Exception:
        pass
    try:
        return component.k2_get_component_location()
    except Exception:
        pass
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
        pass
    return None


def _set_component_relative_rotation(component, rotation) -> None:
    if component is None or rotation is None:
        return
    try:
        component.set_relative_rotation(rotation, False, False)
    except Exception:
        try:
            component.set_editor_property("relative_rotation", rotation)
        except Exception:
            pass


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
        pass
    return None


def _set_component_relative_location(component, location) -> None:
    if component is None or location is None:
        return
    try:
        component.set_relative_location(location, False, False)
    except Exception:
        try:
            component.set_editor_property("relative_location", location)
        except Exception:
            pass


def _copy_vector(vector):
    if vector is None:
        return None
    return unreal.Vector(float(vector.x), float(vector.y), float(vector.z))


def _copy_rotator(rotation):
    if rotation is None:
        return None
    return _make_rotator(
        pitch=float(rotation.pitch),
        yaw=float(rotation.yaw),
        roll=float(rotation.roll),
    )


def _make_rotator(pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0):
    """Build a Rotator by named fields; UE Python positional order is not pitch,yaw,roll."""
    try:
        rotation = unreal.Rotator()
        rotation.pitch = float(pitch)
        rotation.yaw = float(yaw)
        rotation.roll = float(roll)
        return rotation
    except Exception:
        rotation = unreal.Rotator()
        try:
            rotation.set_editor_property("pitch", float(pitch))
            rotation.set_editor_property("yaw", float(yaw))
            rotation.set_editor_property("roll", float(roll))
            return rotation
        except Exception:
            # Fallback for UE's struct constructor order: roll, pitch, yaw.
            return unreal.Rotator(float(roll), float(pitch), float(yaw))


def _safe_set_actor_rotation(actor, rotation) -> None:
    if actor is None or rotation is None:
        return
    try:
        actor.set_actor_rotation(rotation, False)
    except Exception:
        try:
            actor.set_actor_rotation(rotation)
        except Exception:
            try:
                actor.set_editor_property("actor_rotation", rotation)
            except Exception:
                pass


def _refresh_preview_pose(mesh_component, animation_asset) -> None:
    if mesh_component is None:
        return
    if animation_asset is not None:
        _apply_preview_animation_pose(mesh_component, animation_asset, 0.0)
        return
    _refresh_mesh_component(mesh_component)


def _refresh_mesh_component(mesh_component) -> None:
    try:
        mesh_component.refresh_bone_transforms()
    except Exception:
        pass
    try:
        mesh_component.refresh_bounds()
    except Exception:
        pass


def _yaw_only_rotator(rotation):
    if rotation is None:
        return _make_rotator(pitch=0.0, yaw=0.0, roll=0.0)
    return _make_rotator(pitch=0.0, yaw=float(rotation.yaw), roll=0.0)


def _target_spawn_actor_rotation(rotation, config: EngineConfig):
    if bool(getattr(config.spawn, "force_zero_actor_rotation", True)):
        return _make_rotator(pitch=0.0, yaw=0.0, roll=0.0)
    return _yaw_only_rotator(rotation)


def _is_rotation_within_expected_limits(rotation, config: EngineConfig) -> bool:
    tolerance_degrees = max(
        0.0,
        float(getattr(config.spawn, "actor_rotation_zero_tolerance_deg", 0.5)),
    )
    if bool(getattr(config.spawn, "force_zero_actor_rotation", True)):
        return (
            abs(float(rotation.pitch)) <= tolerance_degrees
            and abs(float(rotation.yaw)) <= tolerance_degrees
            and abs(float(rotation.roll)) <= tolerance_degrees
        )

    return (
        abs(float(rotation.pitch)) <= tolerance_degrees
        and abs(float(rotation.roll)) <= tolerance_degrees
    )


def _rotators_are_close(rotation_a, rotation_b, tolerance_degrees: float = 0.1) -> bool:
    if rotation_a is None or rotation_b is None:
        return rotation_a is rotation_b
    return (
        abs(float(rotation_a.pitch) - float(rotation_b.pitch)) <= tolerance_degrees
        and abs(float(rotation_a.yaw) - float(rotation_b.yaw)) <= tolerance_degrees
        and abs(float(rotation_a.roll) - float(rotation_b.roll)) <= tolerance_degrees
    )


def _actor_debug_label(actor) -> str:
    try:
        return str(actor.get_actor_label())
    except Exception:
        pass
    try:
        return str(actor.get_name())
    except Exception:
        pass
    return "<actor>"


def _format_rotator(rotation) -> str:
    if rotation is None:
        return "<none>"
    return (
        f"(pitch={float(rotation.pitch):.1f}, yaw={float(rotation.yaw):.1f}, "
        f"roll={float(rotation.roll):.1f})"
    )


def _format_vector(vector) -> str:
    if vector is None:
        return "<none>"
    return f"({float(vector.x):.1f}, {float(vector.y):.1f}, {float(vector.z):.1f})"


def _choose_valid_animation_for_actor(
    world,
    actor,
    mesh_component,
    animations,
    rng,
    config: EngineConfig,
    validation_errors: List[str],
    trusted_ground_height_z: Optional[float] = None,
):
    candidate_animations = _filter_animation_candidates_for_config(animations, config)
    rng.shuffle(candidate_animations)
    original_actor_location = _copy_vector(actor.get_actor_location())
    original_actor_rotation = _copy_rotator(actor.get_actor_rotation())
    original_mesh_relative_rotation = _copy_rotator(_get_component_relative_rotation(mesh_component))
    original_mesh_relative_location = _copy_vector(_get_component_relative_location(mesh_component))

    for animation_asset in candidate_animations:
        try:
            actor.set_actor_location(original_actor_location, False, False)
        except Exception:
            pass
        _safe_set_actor_rotation(actor, original_actor_rotation)
        _set_component_relative_rotation(mesh_component, original_mesh_relative_rotation)
        _set_component_relative_location(mesh_component, original_mesh_relative_location)

        animation_alignment = _align_actor_for_animation_preview(
            world=world,
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=animation_asset,
            config=config,
            trusted_ground_height_z=trusted_ground_height_z,
        )
        alignment_error = _ground_alignment_compensation_failure(animation_alignment, config)
        if alignment_error is not None:
            validation_errors.append(f"{animation_asset.get_name()}: {alignment_error}")
            continue
        initial_pose_error = _validate_animation_start_pose(
            world=world,
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=animation_asset,
            config=config,
            trusted_ground_height_z=trusted_ground_height_z,
        )
        if initial_pose_error is not None:
            validation_errors.append(f"{animation_asset.get_name()}: {initial_pose_error}")
            continue
        if not _is_rotation_within_expected_limits(actor.get_actor_rotation(), config):
            validation_errors.append(
                f"{animation_asset.get_name()}: actor rotation deviates from expected zero rotation "
                f"{_format_rotator(actor.get_actor_rotation())}"
            )
            continue
        animation_play_length_seconds = _get_animation_play_length_seconds(animation_asset, config)
        playback_mode = _select_animation_playback_mode(
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=animation_asset,
            animation_play_length_seconds=animation_play_length_seconds,
            config=config,
        )
        validation_error, animation_section_end_frame_exclusive = _validate_animation_for_actor(
            world=world,
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=animation_asset,
            animation_play_length_seconds=animation_play_length_seconds,
            playback_mode=playback_mode,
            config=config,
            trusted_ground_height_z=trusted_ground_height_z,
        )
        if validation_error is None:
            return animation_asset, animation_play_length_seconds, animation_section_end_frame_exclusive, playback_mode
        validation_errors.append(f"{animation_asset.get_name()}: {validation_error}")

    return None, 0.0, config.sequence.section_end_frame_exclusive, "fit"


def _filter_animation_candidates_for_config(animations, config: EngineConfig):
    candidate_animations = list(animations)
    allowlist_tokens = tuple(
        str(token).strip().lower()
        for token in getattr(config.spawn, "animation_name_allowlist_substrings", ()) or ()
        if str(token).strip()
    )
    blocklist_tokens = tuple(
        str(token).strip().lower()
        for token in getattr(config.spawn, "animation_name_blocklist_substrings", ()) or ()
        if str(token).strip()
    )
    if not allowlist_tokens and not blocklist_tokens:
        return candidate_animations

    filtered_animations = []
    for animation_asset in candidate_animations:
        animation_name = ""
        try:
            animation_name = str(animation_asset.get_name()).lower()
        except Exception:
            animation_name = ""

        if allowlist_tokens and not any(token in animation_name for token in allowlist_tokens):
            continue
        if blocklist_tokens and any(token in animation_name for token in blocklist_tokens):
            continue
        filtered_animations.append(animation_asset)

    return filtered_animations if filtered_animations else candidate_animations


def _align_actor_for_animation_preview(
    world,
    actor,
    mesh_component,
    animation_asset,
    config: EngineConfig,
    trusted_ground_height_z: Optional[float] = None,
) -> dict:
    return normalize_spawned_humanoid_actor(
        world=world,
        actor=actor,
        mesh_component=mesh_component,
        animation_asset=animation_asset,
        config=config,
        trusted_ground_height_z=trusted_ground_height_z,
        debug_label=f"{_actor_debug_label(actor)}:{animation_asset.get_name()}",
    )


def _ground_alignment_compensation_failure(normalization_result, config: EngineConfig) -> Optional[str]:
    if (
        bool(getattr(config.spawn, "reject_initial_floor_trace_failure", False))
        and normalization_result
        and not bool(normalization_result.get("floor_trace_ok", False))
    ):
        return "floor trace failed during initial ground alignment"
    if not bool(getattr(config.spawn, "reject_actor_ground_snap_without_mesh_support", True)):
        return None
    if not normalization_result:
        return None
    if bool(normalization_result.get("mesh_bounds_grounded", False)):
        return None
    if not bool(normalization_result.get("preserve_fixed_spawn_z", False)):
        return None
    actor_snap_delta_z = abs(float(normalization_result.get("actor_snap_delta_z", 0.0)))
    mesh_snap_delta_z = abs(float(normalization_result.get("mesh_snap_delta_z", 0.0)))
    minimum_actor_snap_cm = max(
        0.0,
        float(getattr(config.spawn, "actor_ground_snap_without_mesh_support_min_cm", 1.0)),
    )
    if actor_snap_delta_z < minimum_actor_snap_cm or mesh_snap_delta_z > 1e-3:
        return None
    support_source = str(normalization_result.get("support_source", "unknown"))
    return (
        f"fixed spawn Z preserved despite {actor_snap_delta_z:.1f} cm required ground snap "
        f"from {support_source} without mesh compensation"
    )


def _missing_initial_pose_landmarks(pose_landmarks) -> List[str]:
    missing_landmarks = []
    if pose_landmarks.get("head") is None:
        missing_landmarks.append("head")
    if pose_landmarks.get("pelvis") is None:
        missing_landmarks.append("pelvis")
    if pose_landmarks.get("left_foot") is None and pose_landmarks.get("right_foot") is None:
        missing_landmarks.append("left_foot/right_foot")
    return missing_landmarks


def _beta_try_auto_drop_initial_floating_pose(
    world,
    actor,
    mesh_component,
    animation_asset,
    config: EngineConfig,
    floating_cm: float,
    trusted_ground_height_z: Optional[float] = None,
):
    if not bool(getattr(config.spawn, "beta_auto_drop_floating_pose_enabled", False)):
        return {"applied": False, "reason": "disabled"}

    drop_cm = float(floating_cm)
    max_drop_cm = max(0.0, float(getattr(config.spawn, "beta_auto_drop_max_cm", 30.0)))
    if drop_cm <= 0.1:
        return {"applied": False, "reason": "too_small", "drop_cm": drop_cm}
    if max_drop_cm > 0.0 and drop_cm > max_drop_cm:
        return {"applied": False, "reason": "too_large", "drop_cm": drop_cm}

    try:
        original_location = actor.get_actor_location()
    except Exception:
        return {"applied": False, "reason": "missing_actor_location", "drop_cm": drop_cm}

    dropped_location = unreal.Vector(
        float(original_location.x),
        float(original_location.y),
        float(original_location.z) - drop_cm,
    )
    try:
        actor.set_actor_location(dropped_location, False, False)
    except Exception:
        try:
            actor.set_actor_location(dropped_location, False)
        except Exception:
            return {"applied": False, "reason": "set_actor_location_failed", "drop_cm": drop_cm}

    _refresh_preview_pose(mesh_component, animation_asset)
    pose_landmarks = _extract_pose_landmarks(mesh_component)
    try:
        bounds_origin, bounds_extent = actor.get_actor_bounds(False)
    except Exception:
        bounds_origin = actor.get_actor_location()
        bounds_extent = unreal.Vector(0.0, 0.0, 0.0)

    ground_probe_location = _foot_contact_bottom_location(pose_landmarks, config=config) or bounds_origin
    ground_height_z = _resolve_ground_height_for_pose(
        world=world,
        probe_location=ground_probe_location,
        actor=actor,
        config=config,
        trusted_ground_height_z=trusted_ground_height_z,
        min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
    )

    character_bottom_z = None
    hover_after_cm = None
    if ground_height_z is not None:
        character_bottom_z = _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config=config)
        hover_after_cm = float(character_bottom_z) - float(ground_height_z)

    animation_name = "<unknown>"
    try:
        animation_name = animation_asset.get_name()
    except Exception:
        pass
    unreal.log(
        "[DatasetEngine][BetaAutoDrop] Dropped initial floating pose "
        f"for {_actor_debug_label(actor)}:{animation_name} by {drop_cm:.1f} cm "
        f"(max={max_drop_cm:.1f}, hover_after="
        f"{_format_optional_float(hover_after_cm) if ground_height_z is not None else 'None'})."
    )

    return {
        "applied": True,
        "drop_cm": drop_cm,
        "pose_landmarks": pose_landmarks,
        "bounds_origin": bounds_origin,
        "bounds_extent": bounds_extent,
        "ground_height_z": ground_height_z,
        "character_bottom_z": character_bottom_z,
        "hover_after_cm": hover_after_cm,
    }


def _beta_try_auto_lift_initial_penetrating_pose(
    world,
    actor,
    mesh_component,
    animation_asset,
    config: EngineConfig,
    penetration_cm: float,
    reason: str,
    trusted_ground_height_z: Optional[float] = None,
):
    if not bool(getattr(config.spawn, "beta_auto_lift_penetrating_pose_enabled", False)):
        return {"applied": False, "reason": "disabled"}

    lift_cm = float(penetration_cm)
    max_lift_cm = max(0.0, float(getattr(config.spawn, "beta_auto_lift_max_cm", 30.0)))
    if lift_cm <= 0.1:
        return {"applied": False, "reason": "too_small", "lift_cm": lift_cm}
    if max_lift_cm > 0.0 and lift_cm > max_lift_cm:
        return {"applied": False, "reason": "too_large", "lift_cm": lift_cm}

    try:
        original_location = actor.get_actor_location()
    except Exception:
        return {"applied": False, "reason": "missing_actor_location", "lift_cm": lift_cm}

    lifted_location = unreal.Vector(
        float(original_location.x),
        float(original_location.y),
        float(original_location.z) + lift_cm,
    )
    try:
        actor.set_actor_location(lifted_location, False, False)
    except Exception:
        try:
            actor.set_actor_location(lifted_location, False)
        except Exception:
            return {"applied": False, "reason": "set_actor_location_failed", "lift_cm": lift_cm}

    _refresh_preview_pose(mesh_component, animation_asset)
    pose_landmarks = _extract_pose_landmarks(mesh_component)
    try:
        bounds_origin, bounds_extent = actor.get_actor_bounds(False)
    except Exception:
        bounds_origin = actor.get_actor_location()
        bounds_extent = unreal.Vector(0.0, 0.0, 0.0)

    ground_probe_location = _foot_contact_bottom_location(pose_landmarks, config=config) or bounds_origin
    ground_height_z = _resolve_ground_height_for_pose(
        world=world,
        probe_location=ground_probe_location,
        actor=actor,
        config=config,
        trusted_ground_height_z=trusted_ground_height_z,
        min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
    )

    character_bottom_z = None
    penetration_after_cm = None
    hover_after_cm = None
    if ground_height_z is not None:
        character_bottom_z = _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config=config)
        bottom_delta_cm = float(character_bottom_z) - float(ground_height_z)
        penetration_after_cm = max(0.0, -bottom_delta_cm)
        hover_after_cm = bottom_delta_cm

    animation_name = "<unknown>"
    try:
        animation_name = animation_asset.get_name()
    except Exception:
        pass
    unreal.log(
        "[DatasetEngine][BetaAutoLift] Lifted initial penetrating pose "
        f"for {_actor_debug_label(actor)}:{animation_name} by {lift_cm:.1f} cm "
        f"(reason={reason}, max={max_lift_cm:.1f}, penetration_after="
        f"{_format_optional_float(penetration_after_cm) if ground_height_z is not None else 'None'}, "
        f"hover_after={_format_optional_float(hover_after_cm) if ground_height_z is not None else 'None'})."
    )

    return {
        "applied": True,
        "lift_cm": lift_cm,
        "pose_landmarks": pose_landmarks,
        "bounds_origin": bounds_origin,
        "bounds_extent": bounds_extent,
        "ground_height_z": ground_height_z,
        "character_bottom_z": character_bottom_z,
        "penetration_after_cm": penetration_after_cm,
        "hover_after_cm": hover_after_cm,
    }


def _beta_should_allow_support_foot_penetration_debug(
    support_foot_state,
    support_patch_state,
    sample_time_seconds: float,
    config: EngineConfig,
) -> bool:
    if not bool(getattr(config.spawn, "beta_allow_support_foot_penetration_debug", False)):
        return False
    if not bool(support_patch_state.get("is_supported", True)):
        return False

    max_penetration_cm = float(support_foot_state.get("max_penetration_cm", 0.0) or 0.0)
    max_allowed_cm = max(
        0.0,
        float(getattr(config.spawn, "beta_support_foot_penetration_debug_max_cm", 15.0)),
    )
    if max_penetration_cm <= 0.1:
        return False
    if max_allowed_cm > 0.0 and max_penetration_cm > max_allowed_cm:
        return False

    diagnostics = ", ".join(list(support_foot_state.get("diagnostics", [])))
    patch_diagnostics = ", ".join(list(support_patch_state.get("diagnostics", [])))
    unreal.log_warning(
        "[DatasetEngine][BetaPenetrationDebug] Allowing support-foot penetration diagnostic "
        f"at t={sample_time_seconds:.2f}s (max_penetration={max_penetration_cm:.1f} cm, "
        f"limit={max_allowed_cm:.1f} cm, feet=[{diagnostics}], patch=[{patch_diagnostics}])."
    )
    return True


def _validate_animation_start_pose(
    world,
    actor,
    mesh_component,
    animation_asset,
    config: EngineConfig,
    trusted_ground_height_z: Optional[float] = None,
):
    _apply_preview_animation_pose(mesh_component, animation_asset, 0.0)
    pose_landmarks = _extract_pose_landmarks(mesh_component)

    if not pose_landmarks:
        try:
            mesh_component.tick_animation(0.0, True)
            mesh_component.refresh_bone_transforms()
        except Exception:
            pass
        pose_landmarks = _extract_pose_landmarks(mesh_component)

    if bool(getattr(config.spawn, "require_initial_pose_landmarks", True)):
        missing_landmarks = _missing_initial_pose_landmarks(pose_landmarks)
        if missing_landmarks:
            return (
                "missing initial pose landmarks at t=0.00s "
                f"({', '.join(missing_landmarks)})"
            )

    upright_error = _validate_upright_pose_landmarks(pose_landmarks, config, 0.0)
    if upright_error is not None:
        return upright_error

    if not bool(getattr(config.spawn, "require_standing_pose_at_animation_start", True)):
        return None
    if not bool(getattr(config.spawn, "validate_ground_contact", True)):
        return None

    bounds_origin, bounds_extent = actor.get_actor_bounds(False)
    ground_probe_location = _foot_contact_bottom_location(pose_landmarks, config=config) or bounds_origin
    ground_height_z = _resolve_ground_height_for_pose(
        world=world,
        probe_location=ground_probe_location,
        actor=actor,
        config=config,
        trusted_ground_height_z=trusted_ground_height_z,
        min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
    )
    if ground_height_z is None:
        return "missing ground under initial pose at t=0.00s"

    character_bottom_z = _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config=config)
    if character_bottom_z < (ground_height_z - config.spawn.max_ground_penetration_cm):
        penetration_cm = float(ground_height_z) - float(character_bottom_z)
        auto_lift_result = _beta_try_auto_lift_initial_penetrating_pose(
            world=world,
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=animation_asset,
            config=config,
            penetration_cm=penetration_cm,
            reason="bounds_bottom",
            trusted_ground_height_z=trusted_ground_height_z,
        )
        if not bool(auto_lift_result.get("applied", False)):
            return f"ground penetration {penetration_cm:.1f} cm at t=0.00s"

        pose_landmarks = auto_lift_result.get("pose_landmarks") or {}
        bounds_origin = auto_lift_result.get("bounds_origin")
        bounds_extent = auto_lift_result.get("bounds_extent")
        ground_height_z = auto_lift_result.get("ground_height_z")
        if ground_height_z is None or bounds_origin is None or bounds_extent is None:
            return (
                f"ground penetration {penetration_cm:.1f} cm at t=0.00s "
                "after beta auto-lift lost ground trace"
            )
        character_bottom_z = _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config=config)
        if character_bottom_z < (ground_height_z - config.spawn.max_ground_penetration_cm):
            return (
                f"ground penetration {(ground_height_z - character_bottom_z):.1f} cm "
                f"at t=0.00s after beta auto-lift {float(auto_lift_result.get('lift_cm', 0.0)):.1f} cm"
            )
        if character_bottom_z > (ground_height_z + config.spawn.max_ground_hover_cm):
            return (
                f"floating {character_bottom_z - ground_height_z:.1f} cm at t=0.00s "
                f"after beta auto-lift {float(auto_lift_result.get('lift_cm', 0.0)):.1f} cm"
            )
    if character_bottom_z > (ground_height_z + config.spawn.max_ground_hover_cm):
        floating_cm = float(character_bottom_z) - float(ground_height_z)
        auto_drop_result = _beta_try_auto_drop_initial_floating_pose(
            world=world,
            actor=actor,
            mesh_component=mesh_component,
            animation_asset=animation_asset,
            config=config,
            floating_cm=floating_cm,
            trusted_ground_height_z=trusted_ground_height_z,
        )
        if not bool(auto_drop_result.get("applied", False)):
            return f"floating {floating_cm:.1f} cm at t=0.00s"

        pose_landmarks = auto_drop_result.get("pose_landmarks") or {}
        bounds_origin = auto_drop_result.get("bounds_origin")
        bounds_extent = auto_drop_result.get("bounds_extent")
        ground_height_z = auto_drop_result.get("ground_height_z")
        if ground_height_z is None or bounds_origin is None or bounds_extent is None:
            return (
                f"floating {floating_cm:.1f} cm at t=0.00s "
                "after beta auto-drop lost ground trace"
            )
        character_bottom_z = _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config=config)
        if character_bottom_z < (ground_height_z - config.spawn.max_ground_penetration_cm):
            return (
                f"ground penetration {(ground_height_z - character_bottom_z):.1f} cm "
                f"at t=0.00s after beta auto-drop {float(auto_drop_result.get('drop_cm', 0.0)):.1f} cm"
            )
        if character_bottom_z > (ground_height_z + config.spawn.max_ground_hover_cm):
            return (
                f"floating {character_bottom_z - ground_height_z:.1f} cm at t=0.00s "
                f"after beta auto-drop {float(auto_drop_result.get('drop_cm', 0.0)):.1f} cm"
            )

    support_foot_state = _evaluate_support_foot_state(
        world=world,
        actor=actor,
        pose_landmarks=pose_landmarks,
        config=config,
        trusted_ground_height_z=trusted_ground_height_z,
    )
    support_patch_state = _evaluate_support_patch_state(
        world=world,
        actor=actor,
        pose_landmarks=pose_landmarks,
        config=config,
        trusted_ground_height_z=trusted_ground_height_z,
    )
    required_grounded_feet = int(
        support_foot_state.get(
            "required_grounded_feet",
            max(1, int(getattr(config.spawn, "min_grounded_feet_count", 1))),
        )
    )
    grounded_feet = int(support_foot_state.get("grounded_feet", 0))
    if grounded_feet < required_grounded_feet or not bool(support_patch_state.get("is_supported", True)):
        support_penetration_cm = float(support_foot_state.get("max_penetration_cm", 0.0) or 0.0)
        if support_penetration_cm > 0.1:
            auto_lift_result = _beta_try_auto_lift_initial_penetrating_pose(
                world=world,
                actor=actor,
                mesh_component=mesh_component,
                animation_asset=animation_asset,
                config=config,
                penetration_cm=support_penetration_cm,
                reason="support_foot",
                trusted_ground_height_z=trusted_ground_height_z,
            )
            if bool(auto_lift_result.get("applied", False)):
                pose_landmarks = auto_lift_result.get("pose_landmarks") or {}
                bounds_origin = auto_lift_result.get("bounds_origin")
                bounds_extent = auto_lift_result.get("bounds_extent")
                ground_height_z = auto_lift_result.get("ground_height_z")
                if ground_height_z is None or bounds_origin is None or bounds_extent is None:
                    return (
                        _format_support_failure(support_foot_state, support_patch_state, 0.0)
                        + " after beta auto-lift lost ground trace"
                    )

                character_bottom_z = _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config=config)
                if character_bottom_z < (ground_height_z - config.spawn.max_ground_penetration_cm):
                    return (
                        f"ground penetration {(ground_height_z - character_bottom_z):.1f} cm "
                        f"at t=0.00s after beta support auto-lift "
                        f"{float(auto_lift_result.get('lift_cm', 0.0)):.1f} cm"
                    )
                if character_bottom_z > (ground_height_z + config.spawn.max_ground_hover_cm):
                    return (
                        f"floating {character_bottom_z - ground_height_z:.1f} cm at t=0.00s "
                        f"after beta support auto-lift "
                        f"{float(auto_lift_result.get('lift_cm', 0.0)):.1f} cm"
                    )

                support_foot_state = _evaluate_support_foot_state(
                    world=world,
                    actor=actor,
                    pose_landmarks=pose_landmarks,
                    config=config,
                    trusted_ground_height_z=trusted_ground_height_z,
                )
                support_patch_state = _evaluate_support_patch_state(
                    world=world,
                    actor=actor,
                    pose_landmarks=pose_landmarks,
                    config=config,
                    trusted_ground_height_z=trusted_ground_height_z,
                )
                required_grounded_feet = int(
                    support_foot_state.get(
                        "required_grounded_feet",
                        max(1, int(getattr(config.spawn, "min_grounded_feet_count", 1))),
                    )
                )
                grounded_feet = int(support_foot_state.get("grounded_feet", 0))
                if grounded_feet >= required_grounded_feet and bool(support_patch_state.get("is_supported", True)):
                    return None

        if _beta_should_allow_support_foot_penetration_debug(
            support_foot_state=support_foot_state,
            support_patch_state=support_patch_state,
            sample_time_seconds=0.0,
            config=config,
        ):
            return None

        return _format_support_failure(support_foot_state, support_patch_state, 0.0)

    return None


def _validate_animation_for_actor(
    world,
    actor,
    mesh_component,
    animation_asset,
    animation_play_length_seconds: float,
    playback_mode: str,
    config: EngineConfig,
    trusted_ground_height_z: Optional[float] = None,
):
    validation_points = _sample_animation_validation_points(animation_play_length_seconds, playback_mode, config)
    default_section_end_frame_exclusive = _default_animation_section_end_frame_exclusive(
        animation_play_length_seconds,
        playback_mode,
        config,
    )
    airborne_state = None
    saw_grounded_support_frame = False
    allow_short_airborne_motion = bool(getattr(config.spawn, "allow_short_airborne_motion", True))
    previous_temporal_state = None

    for sample_frame, sample_time_seconds in validation_points:
        # Sample the clip at a few evenly spaced timestamps before accepting it. This rejects
        # actions whose body drops into the floor, rotates into a lying pose, or expands into
        # nearby geometry even if the initial spawn point itself was legal.
        _apply_preview_animation_pose(mesh_component, animation_asset, sample_time_seconds)

        pose_landmarks = _extract_pose_landmarks(mesh_component)
        bounds_origin, bounds_extent = actor.get_actor_bounds(False)
        full_height_cm = bounds_extent.z * 2.0

        temporal_error, previous_temporal_state = _validate_animation_temporal_continuity(
            previous_temporal_state=previous_temporal_state,
            pose_landmarks=pose_landmarks,
            bounds_origin=bounds_origin,
            sample_frame=sample_frame,
            sample_time_seconds=sample_time_seconds,
            config=config,
        )
        if temporal_error is not None:
            return _resolve_animation_sample_failure(
                temporal_error,
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

        if full_height_cm < config.spawn.min_character_height_cm:
            return _resolve_animation_sample_failure(
                f"collapsed height {full_height_cm:.1f} cm at t={sample_time_seconds:.2f}s",
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

        upright_error = _validate_upright_pose_landmarks(pose_landmarks, config, sample_time_seconds)
        if upright_error is not None:
            return _resolve_animation_sample_failure(
                upright_error,
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

        if _pose_intersects_forbidden_xy_region(bounds_origin, bounds_extent, pose_landmarks, config):
            return _resolve_animation_sample_failure(
                f"entered forbidden region at t={sample_time_seconds:.2f}s",
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

        if _pose_leaves_allowed_xy_region(bounds_origin, bounds_extent, pose_landmarks, config):
            return _resolve_animation_sample_failure(
                f"left allowed region at t={sample_time_seconds:.2f}s",
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

        if not bool(getattr(config.spawn, "validate_ground_contact", True)):
            continue

        ground_probe_location = _foot_contact_bottom_location(pose_landmarks, config=config) or bounds_origin
        ground_height_z = _resolve_ground_height_for_pose(
            world=world,
            probe_location=ground_probe_location,
            actor=actor,
            config=config,
            trusted_ground_height_z=trusted_ground_height_z,
            min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
        )
        if ground_height_z is None:
            return _resolve_animation_sample_failure(
                f"missing ground under character bounds at t={sample_time_seconds:.2f}s",
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

        character_bottom_z = _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config=config)
        if character_bottom_z < (ground_height_z - config.spawn.max_ground_penetration_cm):
            return _resolve_animation_sample_failure(
                (
                    f"ground penetration {(ground_height_z - character_bottom_z):.1f} cm "
                    f"at t={sample_time_seconds:.2f}s"
                ),
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

        support_foot_state = _evaluate_support_foot_state(
            world=world,
            actor=actor,
            pose_landmarks=pose_landmarks,
            config=config,
            trusted_ground_height_z=trusted_ground_height_z,
        )
        support_patch_state = _evaluate_support_patch_state(
            world=world,
            actor=actor,
            pose_landmarks=pose_landmarks,
            config=config,
            trusted_ground_height_z=trusted_ground_height_z,
        )
        required_grounded_feet = int(
            support_foot_state.get("required_grounded_feet", max(1, int(getattr(config.spawn, "min_grounded_feet_count", 1))))
        )
        grounded_feet = int(support_foot_state.get("grounded_feet", 0))
        is_grounded_support_frame = (
            grounded_feet >= required_grounded_feet
            and bool(support_patch_state.get("is_supported", True))
        )
        if not is_grounded_support_frame and _beta_should_allow_support_foot_penetration_debug(
            support_foot_state=support_foot_state,
            support_patch_state=support_patch_state,
            sample_time_seconds=sample_time_seconds,
            config=config,
        ):
            is_grounded_support_frame = True
        if not is_grounded_support_frame:
            body_grounded_surrogate_state = _evaluate_body_ground_contact_surrogate(
                character_bottom_z=character_bottom_z,
                ground_height_z=ground_height_z,
                support_patch_state=support_patch_state,
                config=config,
            )
            if bool(body_grounded_surrogate_state.get("is_grounded", False)):
                is_grounded_support_frame = True
                surrogate_diagnostics = list(support_foot_state.get("diagnostics", []))
                surrogate_diagnostics.append(str(body_grounded_surrogate_state.get("diagnostic", "body surrogate grounded")))
                support_foot_state["diagnostics"] = surrogate_diagnostics

        if is_grounded_support_frame:
            saw_grounded_support_frame = True
            airborne_state = None
            if character_bottom_z > (ground_height_z + config.spawn.max_ground_hover_cm):
                return _resolve_animation_sample_failure(
                    f"floating {character_bottom_z - ground_height_z:.1f} cm at t={sample_time_seconds:.2f}s",
                    sample_frame,
                    config,
                    default_section_end_frame_exclusive,
                )
        else:
            if not allow_short_airborne_motion:
                return _resolve_animation_sample_failure(
                    _format_support_failure(
                        support_foot_state,
                        support_patch_state,
                        sample_time_seconds,
                    ),
                    sample_frame,
                    config,
                    default_section_end_frame_exclusive,
                )

            airborne_probe_location = _airborne_probe_location(bounds_origin, pose_landmarks)
            airborne_ground_height_z = _resolve_ground_height_for_pose(
                world=world,
                probe_location=airborne_probe_location,
                actor=actor,
                config=config,
                trusted_ground_height_z=trusted_ground_height_z,
                min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
            )
            if airborne_ground_height_z is None:
                return _resolve_animation_sample_failure(
                    f"missing ground below airborne character at t={sample_time_seconds:.2f}s",
                    sample_frame,
                    config,
                    default_section_end_frame_exclusive,
                )

            airborne_height_cm = max(0.0, character_bottom_z - airborne_ground_height_z)
            surrogate_ground_contact_tolerance_cm = max(
                0.0,
                float(getattr(config.spawn, "initial_ground_contact_surrogate_max_hover_cm", 3.0)),
            )
            surrogate_window_seconds = max(
                0.0,
                float(getattr(config.spawn, "initial_ground_contact_surrogate_window_seconds", 0.12)),
            )
            if (
                not saw_grounded_support_frame
                and bool(getattr(config.spawn, "allow_initial_ground_contact_surrogate", True))
                and sample_time_seconds <= surrogate_window_seconds
                and airborne_height_cm <= surrogate_ground_contact_tolerance_cm
            ):
                saw_grounded_support_frame = True
                airborne_state = None
                continue

            if not saw_grounded_support_frame:
                return _resolve_animation_sample_failure(
                    (
                        f"airborne before grounding ({airborne_height_cm:.1f} cm) "
                        f"at t={sample_time_seconds:.2f}s"
                    ),
                    sample_frame,
                    config,
                    default_section_end_frame_exclusive,
                )

            if airborne_state is None:
                airborne_state = {
                    "start_frame": int(sample_frame),
                    "start_time_seconds": float(sample_time_seconds),
                    "frame_count": 1,
                    "max_height_cm": float(airborne_height_cm),
                }
            else:
                airborne_state["frame_count"] = int(airborne_state["frame_count"]) + 1
                airborne_state["max_height_cm"] = max(
                    float(airborne_state["max_height_cm"]),
                    float(airborne_height_cm),
                )

            max_consecutive_airborne_frames = max(
                1,
                int(getattr(config.spawn, "max_consecutive_airborne_frames", 8)),
            )
            if int(airborne_state["frame_count"]) > max_consecutive_airborne_frames:
                return _resolve_animation_sample_failure(
                    (
                        f"airborne too long ({int(airborne_state['frame_count'])} frames > "
                        f"{max_consecutive_airborne_frames}) at t={sample_time_seconds:.2f}s"
                    ),
                    sample_frame,
                    config,
                    default_section_end_frame_exclusive,
                )

            max_airborne_height_cm = max(
                0.0,
                float(getattr(config.spawn, "max_airborne_height_cm", 50.0)),
            )
            if float(airborne_height_cm) > max_airborne_height_cm:
                return _resolve_animation_sample_failure(
                    (
                        f"airborne too high ({airborne_height_cm:.1f} cm > "
                        f"{max_airborne_height_cm:.1f} cm) at t={sample_time_seconds:.2f}s"
                    ),
                    sample_frame,
                    config,
                    default_section_end_frame_exclusive,
                )

        if _pose_overlaps_environment(world, actor, bounds_origin, bounds_extent, pose_landmarks, config):
            return _resolve_animation_sample_failure(
                f"environment overlap at t={sample_time_seconds:.2f}s",
                sample_frame,
                config,
                default_section_end_frame_exclusive,
            )

    if airborne_state is not None and bool(getattr(config.spawn, "require_airborne_landing", True)):
        return _resolve_animation_sample_failure(
            (
                f"airborne segment never lands before sequence end "
                f"(start t={float(airborne_state['start_time_seconds']):.2f}s, "
                f"max height {float(airborne_state['max_height_cm']):.1f} cm)"
            ),
            int(airborne_state["start_frame"]),
            config,
            default_section_end_frame_exclusive,
        )

    return None, default_section_end_frame_exclusive


def _validate_animation_temporal_continuity(
    previous_temporal_state,
    pose_landmarks,
    bounds_origin,
    sample_frame: int,
    sample_time_seconds: float,
    config: EngineConfig,
):
    anchor_location = pose_landmarks.get("pelvis") or pose_landmarks.get("spine_02") or bounds_origin
    current_state = {
        "frame": int(sample_frame),
        "anchor": anchor_location,
        "bounds_origin": bounds_origin,
    }

    if (
        previous_temporal_state is None
        or not bool(getattr(config.spawn, "validate_animation_temporal_continuity", True))
    ):
        return None, current_state

    frame_delta = max(1, int(sample_frame) - int(previous_temporal_state["frame"]))
    anchor_step_cm = _vector_distance_cm(previous_temporal_state["anchor"], anchor_location) / float(frame_delta)
    bounds_step_cm = _vector_distance_cm(previous_temporal_state["bounds_origin"], bounds_origin) / float(frame_delta)
    vertical_step_cm = abs(float(anchor_location.z) - float(previous_temporal_state["anchor"].z)) / float(frame_delta)

    max_anchor_step_cm = max(
        1.0,
        float(getattr(config.spawn, "max_animation_anchor_step_per_frame_cm", 28.0)),
    )
    if anchor_step_cm > max_anchor_step_cm:
        return (
            f"temporal discontinuity: anchor step {anchor_step_cm:.1f} cm/frame "
            f"> {max_anchor_step_cm:.1f} at t={sample_time_seconds:.2f}s"
        ), current_state

    max_bounds_step_cm = max(
        1.0,
        float(getattr(config.spawn, "max_animation_bounds_step_per_frame_cm", 32.0)),
    )
    if bounds_step_cm > max_bounds_step_cm:
        return (
            f"temporal discontinuity: bounds step {bounds_step_cm:.1f} cm/frame "
            f"> {max_bounds_step_cm:.1f} at t={sample_time_seconds:.2f}s"
        ), current_state

    max_vertical_step_cm = max(
        1.0,
        float(getattr(config.spawn, "max_animation_vertical_step_per_frame_cm", 18.0)),
    )
    if vertical_step_cm > max_vertical_step_cm:
        return (
            f"temporal discontinuity: vertical step {vertical_step_cm:.1f} cm/frame "
            f"> {max_vertical_step_cm:.1f} at t={sample_time_seconds:.2f}s"
        ), current_state

    return None, current_state


def _vector_distance_cm(a, b) -> float:
    return math.sqrt(
        math.pow(float(a.x) - float(b.x), 2.0)
        + math.pow(float(a.y) - float(b.y), 2.0)
        + math.pow(float(a.z) - float(b.z), 2.0)
    )


def _sample_animation_validation_points(
    animation_play_length_seconds: float,
    playback_mode: str,
    config: EngineConfig,
) -> List[Tuple[int, float]]:
    if animation_play_length_seconds <= 0.0:
        return [(config.sequence.start_frame, 0.0)]

    if playback_mode == "loop":
        return _sample_looped_animation_validation_points(animation_play_length_seconds, config)

    if playback_mode == "once_hold":
        return _sample_once_hold_animation_validation_points(animation_play_length_seconds, config)

    if getattr(config.sequence, "fit_animation_to_sequence", False):
        return _sample_fitted_animation_validation_points(animation_play_length_seconds, config)

    sequence_duration_seconds = float(config.sequence.frame_count) / float(config.sequence.fps)
    validation_duration_seconds = max(
        0.0,
        min(animation_play_length_seconds, sequence_duration_seconds),
    )

    if validation_duration_seconds <= 0.0:
        return [(config.sequence.start_frame, 0.0)]

    if config.spawn.validate_animation_every_frame:
        frame_interval_seconds = 1.0 / float(config.sequence.fps)
        validation_frame_count = max(
            1,
            min(
                config.sequence.frame_count,
                int(math.ceil(validation_duration_seconds * float(config.sequence.fps))),
            ),
        )
        sample_points = []
        for frame_index in range(validation_frame_count):
            sample_time = min(
                animation_play_length_seconds,
                frame_index * frame_interval_seconds,
            )
            sample_frame = config.sequence.start_frame + frame_index
            if not sample_points or abs(sample_time - sample_points[-1][1]) > 1e-4:
                sample_points.append((sample_frame, sample_time))

        terminal_sample_time = min(
            animation_play_length_seconds,
            max(0.0, validation_duration_seconds - frame_interval_seconds),
        )
        terminal_frame = config.sequence.start_frame + max(0, validation_frame_count - 1)
        if not sample_points or abs(terminal_sample_time - sample_points[-1][1]) > 1e-4:
            sample_points.append((terminal_frame, terminal_sample_time))
        return sample_points

    sample_count = max(2, config.spawn.animation_validation_sample_count)
    sample_points = []
    for sample_index in range(sample_count):
        alpha = float(sample_index) / float(sample_count - 1)
        sample_time = validation_duration_seconds * alpha
        if sample_index == sample_count - 1:
            sample_time = min(sample_time, max(0.0, validation_duration_seconds - (1.0 / config.sequence.fps)))
        sample_time = max(0.0, min(sample_time, animation_play_length_seconds))
        sample_frame = config.sequence.start_frame + int(round(alpha * max(0, config.sequence.frame_count - 1)))
        if not sample_points or abs(sample_time - sample_points[-1][1]) > 1e-4:
            sample_points.append((sample_frame, sample_time))

    if not sample_points:
        sample_points.append((config.sequence.start_frame, 0.0))
    return sample_points


def _sample_fitted_animation_validation_points(animation_play_length_seconds: float, config: EngineConfig) -> List[Tuple[int, float]]:
    frame_count = max(1, int(config.sequence.frame_count))
    fps = max(1.0, float(config.sequence.fps))
    last_valid_sample_time = max(0.0, animation_play_length_seconds - (1.0 / fps))

    sample_points = []
    for frame_index in range(frame_count):
        if frame_count == 1:
            sample_time = 0.0
        else:
            alpha = float(frame_index) / float(frame_count - 1)
            sample_time = alpha * animation_play_length_seconds
        if frame_index == frame_count - 1:
            sample_time = min(sample_time, last_valid_sample_time)
        sample_time = max(0.0, min(sample_time, animation_play_length_seconds))
        sample_frame = config.sequence.start_frame + frame_index
        if not sample_points or abs(sample_time - sample_points[-1][1]) > 1e-4:
            sample_points.append((sample_frame, sample_time))

    if not sample_points:
        sample_points.append((config.sequence.start_frame, 0.0))
    return sample_points


def _sample_looped_animation_validation_points(animation_play_length_seconds: float, config: EngineConfig) -> List[Tuple[int, float]]:
    frame_count = max(1, int(config.sequence.frame_count))
    fps = max(1.0, float(config.sequence.fps))
    loop_duration_seconds = max(animation_play_length_seconds, 1.0 / fps)
    last_valid_sample_time = max(0.0, animation_play_length_seconds - (1.0 / fps))

    sample_points = []
    for frame_index in range(frame_count):
        sample_frame = config.sequence.start_frame + frame_index
        sequence_time_seconds = float(frame_index) / fps
        sample_time = math.fmod(sequence_time_seconds, loop_duration_seconds)
        if sample_time > last_valid_sample_time:
            sample_time = last_valid_sample_time
        sample_time = max(0.0, min(sample_time, animation_play_length_seconds))
        sample_points.append((sample_frame, sample_time))

    if not sample_points:
        sample_points.append((config.sequence.start_frame, 0.0))
    return sample_points


def _sample_once_hold_animation_validation_points(
    animation_play_length_seconds: float,
    config: EngineConfig,
) -> List[Tuple[int, float]]:
    frame_count = max(1, int(config.sequence.frame_count))
    fps = max(1.0, float(config.sequence.fps))
    last_valid_sample_time = max(0.0, animation_play_length_seconds - (1.0 / fps))

    sample_points = []
    for frame_index in range(frame_count):
        sample_frame = config.sequence.start_frame + frame_index
        sample_time = min(float(frame_index) / fps, last_valid_sample_time)
        sample_time = max(0.0, min(sample_time, animation_play_length_seconds))
        sample_points.append((sample_frame, sample_time))

    if not sample_points:
        sample_points.append((config.sequence.start_frame, 0.0))
    return sample_points


def _default_animation_section_end_frame_exclusive(
    animation_play_length_seconds: float,
    playback_mode: str,
    config: EngineConfig,
) -> int:
    if playback_mode == "fit" and getattr(config.sequence, "fit_animation_to_sequence", False):
        return config.sequence.section_end_frame_exclusive

    animation_duration_frames = max(
        1,
        int(math.ceil(animation_play_length_seconds * config.sequence.fps)),
    )
    return min(
        config.sequence.section_end_frame_exclusive,
        config.sequence.start_frame + animation_duration_frames,
    )


def _resolve_animation_sample_failure(
    validation_error: str,
    sample_frame: int,
    config: EngineConfig,
    default_section_end_frame_exclusive: int,
):
    if sample_frame <= int(config.sequence.start_frame):
        return validation_error, default_section_end_frame_exclusive
    if not getattr(config.spawn, "pause_animation_before_future_validation_failure", True):
        return validation_error, default_section_end_frame_exclusive

    pause_lead_frames = max(1, int(getattr(config.spawn, "pause_animation_lead_frames", 1)))
    paused_section_end_frame_exclusive = max(
        int(config.sequence.start_frame) + 1,
        int(sample_frame) - pause_lead_frames + 1,
    )
    paused_section_end_frame_exclusive = min(
        int(default_section_end_frame_exclusive),
        int(paused_section_end_frame_exclusive),
    )
    if paused_section_end_frame_exclusive <= int(config.sequence.start_frame):
        return validation_error, default_section_end_frame_exclusive
    if (paused_section_end_frame_exclusive - int(config.sequence.start_frame)) < int(
        max(1, getattr(config.spawn, "min_motion_frames_before_pause", 8))
    ):
        return validation_error, default_section_end_frame_exclusive

    return None, paused_section_end_frame_exclusive


def _get_animation_play_length_seconds(animation_asset, config: EngineConfig) -> float:
    try:
        play_length_seconds = float(animation_asset.get_play_length())
    except Exception:
        play_length_seconds = 0.0
    return max(play_length_seconds, 1.0 / float(config.sequence.fps))


def _apply_preview_animation_pose(mesh_component, animation_asset, sample_time_seconds: float) -> None:
    mesh_component.override_animation_data(
        animation_asset,
        False,
        False,
        sample_time_seconds,
        1.0,
    )
    try:
        mesh_component.set_position(sample_time_seconds, False)
    except Exception:
        pass
    try:
        mesh_component.tick_animation(0.0, False)
    except Exception:
        pass
    try:
        mesh_component.refresh_bone_transforms()
    except Exception:
        pass
    try:
        mesh_component.refresh_bounds()
    except Exception:
        pass


def _extract_pose_landmarks(mesh_component):
    landmark_bones = _resolve_landmark_bones(mesh_component)
    if not landmark_bones:
        return {}

    landmarks = {}
    for landmark_name, bone_name in landmark_bones.items():
        location = _get_bone_world_location(mesh_component, bone_name)
        if location is not None:
            landmarks[landmark_name] = location
    return landmarks


def _resolve_landmark_bones(mesh_component):
    skinned_asset = None
    try:
        skinned_asset = mesh_component.get_skinned_asset()
    except Exception:
        pass

    cache_key = ""
    if skinned_asset is not None:
        try:
            cache_key = skinned_asset.get_path_name()
        except Exception:
            cache_key = ""

    if cache_key and cache_key in _LANDMARK_CACHE:
        return _LANDMARK_CACHE[cache_key]

    try:
        num_bones = mesh_component.get_num_bones()
        bone_names = [mesh_component.get_bone_name(i) for i in range(num_bones)]
    except Exception:
        bone_names = []

    if not bone_names:
        unreal.log_warning(
            f"[DatasetEngine] _resolve_landmark_bones: bone_names empty "
            f"(skinned_asset={'present' if skinned_asset else 'None'}, "
            f"cache_key={cache_key!r})"
        )
        return {}

    normalized_bone_names = [(str(bone_name), str(bone_name).lower()) for bone_name in bone_names]

    landmarks = {
        "head": _find_best_bone_name(normalized_bone_names, ["head", "headtop", "head_end"]),
        "pelvis": _find_best_bone_name(normalized_bone_names, ["pelvis", "hips", "hip", "spine_01", "spine"]),
        "chest": _find_best_bone_name(normalized_bone_names, ["spine_03", "spine_02", "chest", "upperchest"]),
        "neck": _find_best_bone_name(normalized_bone_names, ["neck", "neck_01", "neck1"]),
        "left_shoulder": _find_best_bone_name(
            normalized_bone_names,
            ["leftclavicle", "left_shoulder", "clavicle_l", "shoulder_l", "l_clavicle", "mixamorig:leftshoulder"],
        ),
        "right_shoulder": _find_best_bone_name(
            normalized_bone_names,
            ["rightclavicle", "right_shoulder", "clavicle_r", "shoulder_r", "r_clavicle", "mixamorig:rightshoulder"],
        ),
        "left_upperarm": _find_best_bone_name(
            normalized_bone_names,
            ["leftarm", "left_upperarm", "upperarm_l", "arm_l", "l_upperarm", "mixamorig:leftarm"],
        ),
        "right_upperarm": _find_best_bone_name(
            normalized_bone_names,
            ["rightarm", "right_upperarm", "upperarm_r", "arm_r", "r_upperarm", "mixamorig:rightarm"],
        ),
        "left_hand": _find_best_bone_name(
            normalized_bone_names,
            ["lefthand", "left_hand", "hand_l", "l_hand", "mixamorig:lefthand"],
        ),
        "right_hand": _find_best_bone_name(
            normalized_bone_names,
            ["righthand", "right_hand", "hand_r", "r_hand", "mixamorig:righthand"],
        ),
        "left_elbow": _find_best_bone_name(
            normalized_bone_names,
            ["leftforearm", "left_lowerarm", "lowerarm_l", "forearm_l", "l_forearm", "mixamorig:leftforearm"],
        ),
        "right_elbow": _find_best_bone_name(
            normalized_bone_names,
            ["rightforearm", "right_lowerarm", "lowerarm_r", "forearm_r", "r_forearm", "mixamorig:rightforearm"],
        ),
        "left_knee": _find_best_bone_name(
            normalized_bone_names,
            ["leftleg", "left_lowerleg", "calf_l", "leg_l", "l_calf", "mixamorig:leftleg"],
        ),
        "right_knee": _find_best_bone_name(
            normalized_bone_names,
            ["rightleg", "right_lowerleg", "calf_r", "leg_r", "r_calf", "mixamorig:rightleg"],
        ),
        "left_thigh": _find_best_bone_name(
            normalized_bone_names,
            ["leftupleg", "left_thigh", "thigh_l", "upleg_l", "l_thigh", "mixamorig:leftupleg"],
        ),
        "right_thigh": _find_best_bone_name(
            normalized_bone_names,
            ["rightupleg", "right_thigh", "thigh_r", "upleg_r", "r_thigh", "mixamorig:rightupleg"],
        ),
        "left_foot": _find_best_bone_name(
            normalized_bone_names,
            ["leftfoot", "left_foot", "foot_l", "l_foot", "mixamorig:leftfoot", "ball_l"],
        ),
        "right_foot": _find_best_bone_name(
            normalized_bone_names,
            ["rightfoot", "right_foot", "foot_r", "r_foot", "mixamorig:rightfoot", "ball_r"],
        ),
        "left_ball": _find_best_bone_name(
            normalized_bone_names,
            [
                "ball_l",
                "leftball",
                "lefttoebase",
                "left_toe",
                "toebase_l",
                "toe_l",
                "l_toe",
                "mixamorig:lefttoebase",
                "mixamorig:lefttoe_end",
            ],
        ),
        "right_ball": _find_best_bone_name(
            normalized_bone_names,
            [
                "ball_r",
                "rightball",
                "righttoebase",
                "right_toe",
                "toebase_r",
                "toe_r",
                "r_toe",
                "mixamorig:righttoebase",
                "mixamorig:righttoe_end",
            ],
        ),
        "left_heel": _find_best_bone_name(
            normalized_bone_names,
            ["heel_l", "leftheel", "left_heel", "l_heel", "mixamorig:leftheel"],
        ),
        "right_heel": _find_best_bone_name(
            normalized_bone_names,
            ["heel_r", "rightheel", "right_heel", "r_heel", "mixamorig:rightheel"],
        ),
    }
    landmarks = {key: value for key, value in landmarks.items() if value}

    if cache_key:
        _LANDMARK_CACHE[cache_key] = landmarks
    return landmarks


def _find_best_bone_name(normalized_bone_names, keywords):
    for keyword in keywords:
        keyword = keyword.lower()
        for original_name, lower_name in normalized_bone_names:
            if lower_name == keyword or lower_name.endswith(keyword):
                return original_name
        for original_name, lower_name in normalized_bone_names:
            if keyword in lower_name:
                return original_name
    return None


def _get_bone_world_location(mesh_component, bone_name: str):
    try:
        return mesh_component.get_bone_location(bone_name, unreal.BoneSpaces.WORLD_SPACE)
    except Exception:
        pass
    try:
        return mesh_component.get_socket_location(bone_name)
    except Exception:
        pass
    return None


def _validate_upright_pose_landmarks(pose_landmarks, config: EngineConfig, sample_time_seconds: float):
    head_location = pose_landmarks.get("head")
    pelvis_location = pose_landmarks.get("pelvis")
    left_foot_location = pose_landmarks.get("left_foot")
    right_foot_location = pose_landmarks.get("right_foot")

    foot_candidates = [location for location in (left_foot_location, right_foot_location) if location is not None]
    if head_location is None or pelvis_location is None or not foot_candidates:
        missing = []
        if head_location is None:
            missing.append("head")
        if pelvis_location is None:
            missing.append("pelvis")
        if not foot_candidates:
            missing.append("feet")
        return f"missing critical upright landmarks ({', '.join(missing)}) at t={sample_time_seconds:.2f}s"

    foot_z = min(location.z for location in foot_candidates)
    head_to_feet_cm = head_location.z - foot_z
    pelvis_to_feet_cm = pelvis_location.z - foot_z
    head_to_pelvis_cm = head_location.z - pelvis_location.z

    if head_to_feet_cm < max(config.spawn.min_character_height_cm * 0.55, 70.0):
        return f"head-to-foot height {head_to_feet_cm:.1f} cm at t={sample_time_seconds:.2f}s"
    if pelvis_to_feet_cm < 18.0:
        return f"pelvis too close to floor ({pelvis_to_feet_cm:.1f} cm) at t={sample_time_seconds:.2f}s"
    if head_to_pelvis_cm < 20.0:
        return f"head collapsed toward pelvis ({head_to_pelvis_cm:.1f} cm) at t={sample_time_seconds:.2f}s"

    foot_center = unreal.Vector(
        sum(float(location.x) for location in foot_candidates) / float(len(foot_candidates)),
        sum(float(location.y) for location in foot_candidates) / float(len(foot_candidates)),
        sum(float(location.z) for location in foot_candidates) / float(len(foot_candidates)),
    )
    body_vector = unreal.Vector(
        float(head_location.x) - float(pelvis_location.x),
        float(head_location.y) - float(pelvis_location.y),
        float(head_location.z) - float(pelvis_location.z),
    )
    support_vector = unreal.Vector(
        float(pelvis_location.x) - float(foot_center.x),
        float(pelvis_location.y) - float(foot_center.y),
        float(pelvis_location.z) - float(foot_center.z),
    )
    body_length_cm = _vector_length(body_vector)
    support_length_cm = _vector_length(support_vector)
    if body_length_cm <= 1e-3 or support_length_cm <= 1e-3:
        return f"degenerate upright landmarks at t={sample_time_seconds:.2f}s"

    base_upright_ratio = max(float(getattr(config.spawn, "min_upright_height_ratio", 1.2)), 0.35)
    strict_window_seconds = max(float(getattr(config.spawn, "initial_pose_validation_window_seconds", 0.15)), 0.0)
    if sample_time_seconds <= strict_window_seconds:
        required_upright_ratio = base_upright_ratio * max(
            float(getattr(config.spawn, "initial_pose_upright_ratio_multiplier", 1.4)),
            1.0,
        )
    else:
        required_upright_ratio = base_upright_ratio

    max_body_horizontal_cm = max(head_to_pelvis_cm / required_upright_ratio, 1e-3)
    max_support_horizontal_cm = max(pelvis_to_feet_cm / required_upright_ratio, 1e-3)
    body_horizontal_cm = math.hypot(float(body_vector.x), float(body_vector.y))
    support_horizontal_cm = math.hypot(float(support_vector.x), float(support_vector.y))
    if body_horizontal_cm > max_body_horizontal_cm:
        return (
            f"upper body tilt too large ({body_horizontal_cm:.1f} cm horizontal vs "
            f"{head_to_pelvis_cm:.1f} cm vertical) at t={sample_time_seconds:.2f}s"
        )
    if support_horizontal_cm > max_support_horizontal_cm:
        return (
            f"pelvis tilt too large ({support_horizontal_cm:.1f} cm horizontal vs "
            f"{pelvis_to_feet_cm:.1f} cm vertical) at t={sample_time_seconds:.2f}s"
        )

    min_up_dot = _minimum_up_dot_from_height_ratio(required_upright_ratio)
    body_up_dot = float(body_vector.z) / body_length_cm
    support_up_dot = float(support_vector.z) / support_length_cm
    if body_up_dot < min_up_dot:
        return f"upper body not upright enough (up-dot {body_up_dot:.2f}) at t={sample_time_seconds:.2f}s"
    if support_up_dot < min_up_dot:
        return f"lower body not upright enough (up-dot {support_up_dot:.2f}) at t={sample_time_seconds:.2f}s"

    return None


def _character_bottom_z(bounds_origin, bounds_extent, pose_landmarks, config: Optional[EngineConfig] = None) -> float:
    use_canonical_contacts = True
    if config is not None:
        use_canonical_contacts = bool(getattr(config.spawn, "use_canonical_foot_contact_bottom", True))
    if use_canonical_contacts:
        foot_contact_bottom_z = _foot_bottom_z(pose_landmarks, config=config)
        if foot_contact_bottom_z is not None:
            return float(foot_contact_bottom_z)

    foot_candidates = [
        location.z
        for location in (pose_landmarks.get("left_foot"), pose_landmarks.get("right_foot"))
        if location is not None
    ]
    if foot_candidates:
        return min(foot_candidates)
    return bounds_origin.z - bounds_extent.z


def _evaluate_support_foot_state(
    world,
    actor,
    pose_landmarks,
    config: EngineConfig,
    trusted_ground_height_z: Optional[float] = None,
):
    if not getattr(config.spawn, "require_grounded_support_foot", True):
        return {
            "grounded_feet": max(1, int(getattr(config.spawn, "min_grounded_feet_count", 1))),
            "required_grounded_feet": max(1, int(getattr(config.spawn, "min_grounded_feet_count", 1))),
            "diagnostics": [],
            "max_penetration_cm": 0.0,
        }

    foot_sides = ("left", "right")
    foot_contact_groups = [
        (foot_side, _foot_contact_landmarks(pose_landmarks, foot_side, config=config))
        for foot_side in foot_sides
    ]
    foot_contact_groups = [
        (foot_side, contact_landmarks)
        for foot_side, contact_landmarks in foot_contact_groups
        if contact_landmarks
    ]
    if not foot_contact_groups:
        return {
            "grounded_feet": 0,
            "required_grounded_feet": max(1, int(getattr(config.spawn, "min_grounded_feet_count", 1))),
            "diagnostics": ["no foot landmarks"],
            "max_penetration_cm": 0.0,
        }

    max_penetration_cm = max(
        0.0,
        float(
            getattr(
                config.spawn,
                "max_support_foot_penetration_cm",
                getattr(config.spawn, "max_ground_penetration_cm", 4.0),
            )
        ),
    )
    max_hover_cm = max(
        0.0,
        float(
            getattr(
                config.spawn,
                "max_support_foot_hover_cm",
                getattr(config.spawn, "max_ground_hover_cm", 8.0),
            )
        ),
    )

    grounded_feet = 0
    diagnostics = []
    max_penetration_observed_cm = 0.0
    for foot_side, contact_landmarks in foot_contact_groups:
        contact_deltas = []
        for _landmark_name, landmark_location in contact_landmarks:
            foot_ground_height_z = _resolve_ground_height_for_pose(
                world=world,
                probe_location=landmark_location,
                actor=actor,
                config=config,
                trusted_ground_height_z=trusted_ground_height_z,
                min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
            )
            if foot_ground_height_z is None:
                continue
            contact_deltas.append(float(landmark_location.z) - float(foot_ground_height_z))

        if not contact_deltas:
            diagnostics.append(f"{foot_side}_foot: no ground")
            continue

        foot_delta_z = min(contact_deltas)
        if foot_delta_z < -max_penetration_cm:
            penetration_observed_cm = abs(float(foot_delta_z))
            max_penetration_observed_cm = max(max_penetration_observed_cm, penetration_observed_cm)
            diagnostics.append(f"{foot_side}_foot: penetrating {penetration_observed_cm:.1f} cm")
            continue
        if foot_delta_z <= max_hover_cm:
            grounded_feet += 1
            diagnostics.append(f"{foot_side}_foot: grounded ({foot_delta_z:.1f} cm)")
            continue

        diagnostics.append(f"{foot_side}_foot: hovering {foot_delta_z:.1f} cm")

    required_grounded_feet = min(
        len(foot_contact_groups),
        max(1, int(getattr(config.spawn, "min_grounded_feet_count", 1))),
    )
    return {
        "grounded_feet": grounded_feet,
        "required_grounded_feet": required_grounded_feet,
        "diagnostics": diagnostics,
        "max_penetration_cm": max_penetration_observed_cm,
    }


def _evaluate_support_patch_state(
    world,
    actor,
    pose_landmarks,
    config: EngineConfig,
    trusted_ground_height_z: Optional[float] = None,
):
    if not bool(getattr(config.spawn, "require_flat_support_patch", True)):
        return {
            "is_supported": True,
            "diagnostics": [],
        }

    support_center = _support_patch_center(actor, pose_landmarks, config=config)
    probe_radius_cm = _support_patch_probe_radius_cm(actor, config)
    probe_offsets = (
        (0.0, 0.0, "center"),
        (probe_radius_cm, 0.0, "+x"),
        (-probe_radius_cm, 0.0, "-x"),
        (0.0, probe_radius_cm, "+y"),
        (0.0, -probe_radius_cm, "-y"),
    )

    hit_heights_z = []
    diagnostics = []
    center_hit = False
    for offset_x, offset_y, label in probe_offsets:
        probe_location = unreal.Vector(
            float(support_center.x) + float(offset_x),
            float(support_center.y) + float(offset_y),
            float(support_center.z),
        )
        probe_ground_height_z = _resolve_ground_height_for_pose(
            world=world,
            probe_location=probe_location,
            actor=actor,
            config=config,
            trusted_ground_height_z=trusted_ground_height_z,
            min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
        )
        if probe_ground_height_z is None:
            diagnostics.append(f"{label}: no flat support")
            continue
        if label == "center":
            center_hit = True
        hit_heights_z.append(float(probe_ground_height_z))
        diagnostics.append(f"{label}: z={float(probe_ground_height_z):.1f}")

    if bool(getattr(config.spawn, "support_patch_require_center_hit", True)) and not center_hit:
        return {
            "is_supported": False,
            "diagnostics": diagnostics + ["center: missing"],
        }

    required_hit_count = max(1, int(getattr(config.spawn, "support_patch_required_hit_count", 3)))
    if len(hit_heights_z) < required_hit_count:
        return {
            "is_supported": False,
            "diagnostics": diagnostics + [f"hit_count={len(hit_heights_z)}/{required_hit_count}"],
        }

    max_height_delta_cm = max(0.0, float(getattr(config.spawn, "support_patch_max_height_delta_cm", 8.0)))
    support_height_delta_cm = max(hit_heights_z) - min(hit_heights_z)
    if support_height_delta_cm > max_height_delta_cm:
        return {
            "is_supported": False,
            "diagnostics": diagnostics + [f"height_delta={support_height_delta_cm:.1f}>{max_height_delta_cm:.1f}"],
        }

    return {
        "is_supported": True,
        "diagnostics": diagnostics,
    }


def _evaluate_body_ground_contact_surrogate(
    character_bottom_z: float,
    ground_height_z: float,
    support_patch_state,
    config: EngineConfig,
):
    if not bool(getattr(config.spawn, "allow_body_ground_contact_surrogate", True)):
        return {"is_grounded": False}
    if not bool(support_patch_state.get("is_supported", False)):
        return {"is_grounded": False}

    max_hover_cm = max(
        0.0,
        float(getattr(config.spawn, "body_ground_contact_surrogate_max_hover_cm", 12.0)),
    )
    hover_cm = float(character_bottom_z) - float(ground_height_z)
    if hover_cm < -float(getattr(config.spawn, "max_ground_penetration_cm", 4.0)):
        return {"is_grounded": False}
    if hover_cm <= max_hover_cm:
        return {
            "is_grounded": True,
            "diagnostic": f"body surrogate grounded ({hover_cm:.1f} cm)",
        }
    return {
        "is_grounded": False,
        "diagnostic": f"body surrogate hovering {hover_cm:.1f} cm",
    }


def _support_patch_center(actor, pose_landmarks, config: Optional[EngineConfig] = None):
    capsule_component = _resolve_capsule_component(actor)
    capsule_location = _component_world_location(capsule_component) if capsule_component is not None else None
    if capsule_location is not None:
        capsule_bottom_z = _capsule_bottom_z(actor)
        if capsule_bottom_z is not None:
            return unreal.Vector(
                float(capsule_location.x),
                float(capsule_location.y),
                float(capsule_bottom_z) + 2.0,
            )
        return capsule_location

    pelvis_location = pose_landmarks.get("pelvis")
    if pelvis_location is not None:
        foot_bottom_z = _foot_bottom_z(pose_landmarks, config=config)
        return unreal.Vector(
            float(pelvis_location.x),
            float(pelvis_location.y),
            float(foot_bottom_z if foot_bottom_z is not None else pelvis_location.z) + 2.0,
        )

    return actor.get_actor_location()


def _support_patch_probe_radius_cm(actor, config: EngineConfig) -> float:
    configured_radius_cm = max(4.0, float(getattr(config.spawn, "support_patch_probe_radius_cm", 18.0)))
    capsule_component = _resolve_capsule_component(actor)
    if capsule_component is not None:
        try:
            capsule_radius_cm = float(capsule_component.get_scaled_capsule_radius())
            return min(configured_radius_cm, max(6.0, capsule_radius_cm * 0.6))
        except Exception:
            pass

    bounds_origin, bounds_extent = actor.get_actor_bounds(False)
    horizontal_extent_cm = max(float(bounds_extent.x), float(bounds_extent.y), 1.0)
    return min(configured_radius_cm, max(6.0, horizontal_extent_cm * 0.35))


def _format_support_failure(support_foot_state, support_patch_state, sample_time_seconds: float) -> str:
    grounded_feet = int(support_foot_state.get("grounded_feet", 0))
    required_grounded_feet = int(support_foot_state.get("required_grounded_feet", 1))
    foot_diagnostics = ", ".join(list(support_foot_state.get("diagnostics", [])))
    patch_diagnostics = ", ".join(list(support_patch_state.get("diagnostics", [])))
    diagnostic_segments = []
    if foot_diagnostics:
        diagnostic_segments.append(f"feet=[{foot_diagnostics}]")
    if patch_diagnostics:
        diagnostic_segments.append(f"patch=[{patch_diagnostics}]")
    diagnostic_summary = "; ".join(diagnostic_segments)
    return (
        f"no grounded support foot at t={sample_time_seconds:.2f}s "
        f"({grounded_feet}/{required_grounded_feet}; {diagnostic_summary})"
    )


def _airborne_probe_location(bounds_origin, pose_landmarks):
    pelvis_location = pose_landmarks.get("pelvis")
    if pelvis_location is not None:
        return pelvis_location
    return bounds_origin


def _trusted_ground_height_for_spawn_location(spawn_location, config: EngineConfig) -> Optional[float]:
    if not bool(getattr(config.spawn, "trust_fixed_spawn_ground_height", False)):
        return None
    if not getattr(config.spawn, "fixed_spawn_locations_cm", ()):
        return None
    return float(spawn_location.z) - float(getattr(config.spawn, "character_ground_offset_cm", 6.0))


def _vector_length(vector) -> float:
    return math.sqrt(
        (float(vector.x) * float(vector.x))
        + (float(vector.y) * float(vector.y))
        + (float(vector.z) * float(vector.z))
    )


def _minimum_up_dot_from_height_ratio(height_ratio: float) -> float:
    clamped_ratio = max(float(height_ratio), 1e-3)
    return clamped_ratio / math.sqrt((clamped_ratio * clamped_ratio) + 1.0)


def _trace_ground_height(world, location, ignore_actors, config: EngineConfig, min_normal_z: Optional[float] = None):
    trace_channel = _visibility_trace_channel()
    ground_candidate = _project_point_to_ground(
        world,
        location,
        trace_channel,
        ignore_actors,
        config,
        min_normal_z=min_normal_z,
    )
    if ground_candidate is None:
        return None
    return ground_candidate.z - config.spawn.character_ground_offset_cm


def _trace_ground_height_near_reference(
    world,
    location,
    ignore_actors,
    config: EngineConfig,
    reference_ground_height_z: float,
    min_normal_z: Optional[float] = None,
):
    trace_channel = _visibility_trace_channel()
    start = unreal.Vector(
        float(location.x),
        float(location.y),
        float(reference_ground_height_z) + float(getattr(config.spawn, "trusted_ground_trace_above_cm", 45.0)),
    )
    end = unreal.Vector(
        float(location.x),
        float(location.y),
        float(reference_ground_height_z) - float(getattr(config.spawn, "trusted_ground_trace_below_cm", 90.0)),
    )
    ground_hit = unreal.SystemLibrary.line_trace_single(
        world,
        start,
        end,
        trace_channel,
        True,
        ignore_actors,
        unreal.DrawDebugTrace.NONE,
        True,
    )
    if not _is_blocking_hit(ground_hit):
        return None

    impact_normal = _hit_result_vector(ground_hit, "impact_normal", "normal")
    required_ground_normal_z = float(
        config.spawn.min_ground_normal_z if min_normal_z is None else min_normal_z
    )
    if impact_normal.z < required_ground_normal_z:
        return None

    impact_point = _hit_result_vector(ground_hit, "impact_point", "location")
    return float(impact_point.z)


def _resolve_ground_height_for_pose(
    world,
    probe_location,
    actor,
    config: EngineConfig,
    trusted_ground_height_z: Optional[float] = None,
    min_normal_z: Optional[float] = None,
):
    if trusted_ground_height_z is not None:
        local_ground_height_z = _trace_ground_height_near_reference(
            world,
            probe_location,
            [actor],
            config,
            reference_ground_height_z=float(trusted_ground_height_z),
            min_normal_z=min_normal_z,
        )
        if local_ground_height_z is not None:
            return local_ground_height_z
        return None

    return _trace_ground_height(
        world,
        probe_location,
        [actor],
        config,
        min_normal_z=min_normal_z,
    )


def _trace_ground_hit_location_for_actor(
    world,
    actor,
    config: EngineConfig,
    ignore_actors=None,
    min_normal_z: Optional[float] = None,
):
    if world is None or actor is None:
        return None

    ignore_actors = list(ignore_actors or ())
    if actor not in ignore_actors:
        ignore_actors.append(actor)

    actor_location = actor.get_actor_location()
    try:
        _bounds_origin, bounds_extent = actor.get_actor_bounds(False)
        bounds_height_cm = max(float(bounds_extent.z), 0.0)
    except Exception:
        bounds_height_cm = 0.0

    trace_start_height_cm = max(
        500.0,
        bounds_height_cm + 120.0,
        float(getattr(config.spawn, "ground_trace_start_height_cm", 2500.0)) * 0.35,
    )
    trace_end_depth_cm = max(
        500.0,
        bounds_height_cm + 120.0,
        float(getattr(config.spawn, "ground_trace_end_depth_cm", 3000.0)) * 0.35,
    )

    start = unreal.Vector(
        float(actor_location.x),
        float(actor_location.y),
        float(actor_location.z) + trace_start_height_cm,
    )
    end = unreal.Vector(
        float(actor_location.x),
        float(actor_location.y),
        float(actor_location.z) - trace_end_depth_cm,
    )
    ground_hit = unreal.SystemLibrary.line_trace_single(
        world,
        start,
        end,
        _visibility_trace_channel(),
        True,
        ignore_actors,
        unreal.DrawDebugTrace.NONE,
        True,
    )
    if not _is_blocking_hit(ground_hit):
        return None

    impact_normal = _hit_result_vector(ground_hit, "impact_normal", "normal")
    required_ground_normal_z = float(
        config.spawn.min_ground_normal_z if min_normal_z is None else min_normal_z
    )
    if impact_normal.z < required_ground_normal_z:
        return None

    return _hit_result_vector(ground_hit, "impact_point", "location")


def _mesh_bottom_offset_relative_to_actor(mesh_component) -> Optional[float]:
    if mesh_component is None:
        return None

    try:
        local_bounds = mesh_component.get_local_bounds()
    except Exception:
        local_bounds = None
    if not isinstance(local_bounds, (tuple, list)) or len(local_bounds) < 2:
        return None

    box_min = local_bounds[0]
    if box_min is None:
        return None

    relative_location = _get_component_relative_location(mesh_component)
    relative_scale = _get_component_relative_scale(mesh_component)
    relative_z = float(relative_location.z) if relative_location is not None else 0.0
    scale_z = abs(float(relative_scale.z)) if relative_scale is not None else 1.0
    return relative_z + (float(box_min.z) * scale_z)


def _precise_ground_align_actor_with_mesh_bounds(
    world,
    actor,
    mesh_component,
    config: EngineConfig,
    animation_asset=None,
    debug_label: str = "",
):
    if actor is None or mesh_component is None:
        return {
            "trace_ok": False,
            "applied": False,
            "ground_z": None,
            "bottom_offset_z": None,
            "actor_delta_z": 0.0,
        }

    try:
        mesh_component.set_simulate_physics(False)
    except Exception:
        pass

    _refresh_preview_pose(mesh_component, animation_asset)
    ground_hit_location = _trace_ground_hit_location_for_actor(
        world,
        actor,
        config,
        ignore_actors=[actor],
        min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
    )
    if ground_hit_location is None:
        return {
            "trace_ok": False,
            "applied": False,
            "ground_z": None,
            "bottom_offset_z": None,
            "actor_delta_z": 0.0,
        }

    bottom_offset_z = _mesh_bottom_offset_relative_to_actor(mesh_component)
    if bottom_offset_z is None:
        return {
            "trace_ok": True,
            "applied": False,
            "ground_z": float(ground_hit_location.z),
            "bottom_offset_z": None,
            "actor_delta_z": 0.0,
        }

    actor_location = actor.get_actor_location()
    desired_clearance_cm = _effective_ground_contact_clearance_cm(config)
    target_actor_z = float(ground_hit_location.z) - float(bottom_offset_z) + desired_clearance_cm
    actor_delta_z = float(target_actor_z) - float(actor_location.z)
    max_alignment_cm = max(0.0, float(getattr(config.spawn, "max_initial_ground_alignment_cm", 180.0)))
    if max_alignment_cm > 0.0 and abs(actor_delta_z) > max_alignment_cm:
        unreal.log_warning(
            f"[DatasetEngine] Skipping precise ground alignment for {debug_label or _actor_debug_label(actor)} "
            f"because required delta {actor_delta_z:.1f} cm exceeded limit {max_alignment_cm:.1f} cm."
        )
        return {
            "trace_ok": True,
            "applied": False,
            "ground_z": float(ground_hit_location.z),
            "bottom_offset_z": float(bottom_offset_z),
            "actor_delta_z": float(actor_delta_z),
        }

    if abs(actor_delta_z) <= 1e-3:
        return {
            "trace_ok": True,
            "applied": False,
            "ground_z": float(ground_hit_location.z),
            "bottom_offset_z": float(bottom_offset_z),
            "actor_delta_z": 0.0,
        }

    aligned_location = unreal.Vector(
        float(actor_location.x),
        float(actor_location.y),
        float(target_actor_z),
    )
    try:
        actor.set_actor_location(aligned_location, False, False)
    except Exception:
        return {
            "trace_ok": True,
            "applied": False,
            "ground_z": float(ground_hit_location.z),
            "bottom_offset_z": float(bottom_offset_z),
            "actor_delta_z": 0.0,
        }

    _refresh_preview_pose(mesh_component, animation_asset)
    return {
        "trace_ok": True,
        "applied": True,
        "ground_z": float(ground_hit_location.z),
        "bottom_offset_z": float(bottom_offset_z),
        "actor_delta_z": float(actor_delta_z),
    }


def _is_ground_surface_overlap_hit(
    hit_result,
    ground_height_z: Optional[float],
    config: EngineConfig,
    probe_bottom_z: Optional[float] = None,
) -> bool:
    if ground_height_z is None:
        return False
    if not bool(getattr(config.spawn, "ignore_ground_in_environment_overlap", True)):
        return False

    ground_tolerance_cm = max(
        0.0,
        float(
            getattr(
                config.spawn,
                "environment_overlap_ground_tolerance_cm",
                max(
                    float(getattr(config.spawn, "ground_contact_clearance_cm", 0.0)) + 2.0,
                    float(getattr(config.spawn, "max_ground_hover_cm", 8.0)),
                ),
            )
        ),
    )

    # Treat probes that already reach the resolved ground plane as floor contact,
    # even when Unreal's overlap hit does not expose a reliable impact point/normal.
    if probe_bottom_z is not None:
        if float(probe_bottom_z) <= (float(ground_height_z) + ground_tolerance_cm):
            return True

    try:
        impact_point = _hit_result_vector(hit_result, "impact_point", "location")
        impact_normal = _hit_result_vector(hit_result, "impact_normal", "normal")
    except Exception:
        return False

    min_ground_normal_z = float(
        getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)
    )
    if float(impact_normal.z) < min_ground_normal_z:
        return False

    return float(impact_point.z) <= (float(ground_height_z) + ground_tolerance_cm)


def _pose_overlaps_environment(world, actor, bounds_origin, bounds_extent, pose_landmarks, config: EngineConfig) -> bool:
    if not bool(getattr(config.spawn, "validate_environment_overlap", True)):
        return False

    trace_channel = _visibility_trace_channel()
    ground_reference_location = pose_landmarks.get("pelvis") if pose_landmarks else None
    if ground_reference_location is None:
        ground_reference_location = bounds_origin
    ground_height_z = _resolve_ground_height_for_pose(
        world=world,
        probe_location=ground_reference_location,
        actor=actor,
        config=config,
        trusted_ground_height_z=None,
        min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
    )

    slice_vertical_offsets = tuple(
        float(vertical_offset_ratio)
        for vertical_offset_ratio in getattr(config.spawn, "overlap_slice_vertical_offsets", (-0.28, 0.0, 0.32))
    )
    if not slice_vertical_offsets:
        slice_vertical_offsets = (-0.28, 0.0, 0.32)

    overlap_half_size = unreal.Vector(
        max(bounds_extent.x - config.spawn.overlap_box_inset_cm, 8.0),
        max(bounds_extent.y - config.spawn.overlap_box_inset_cm, 8.0),
        max((bounds_extent.z * config.spawn.overlap_slice_height_fraction), 12.0),
    )
    overlap_centers = []
    for vertical_offset_ratio in slice_vertical_offsets:
        overlap_centers.append(
            unreal.Vector(
                bounds_origin.x,
                bounds_origin.y,
                bounds_origin.z + (bounds_extent.z * float(vertical_offset_ratio)),
            )
        )

    # Check a denser stack of body slices instead of only a few torso-centered slabs so the
    # validation can catch limb/head intersections and wall clipping over more of the body height.
    for slice_idx, overlap_center in enumerate(overlap_centers):
        overlap_hit = unreal.SystemLibrary.box_trace_single(
            world,
            overlap_center,
            overlap_center,
            overlap_half_size,
            unreal.Rotator(0.0, 0.0, 0.0),
            trace_channel,
            True,
            [actor],
            unreal.DrawDebugTrace.NONE,
            True,
        )
        if _is_blocking_hit(overlap_hit):
            if _is_ground_surface_overlap_hit(
                overlap_hit,
                ground_height_z,
                config,
                probe_bottom_z=float(overlap_center.z) - float(overlap_half_size.z),
            ):
                continue
            _hit_comp = None
            try:
                _hit_comp = overlap_hit.get("component") or overlap_hit.get("hit_component")
            except Exception:
                pass
            if _hit_comp is None:
                try:
                    _hit_comp = getattr(overlap_hit, "component", None) or getattr(overlap_hit, "hit_component", None)
                except Exception:
                    pass
            _hit_name = "unknown"
            try:
                _hit_name = str(_hit_comp.get_name()) if _hit_comp else str(overlap_hit)
            except Exception:
                _hit_name = str(type(overlap_hit))
            unreal.log_warning(
                f"[DatasetEngine] OVERLAP_DIAG box_slice={slice_idx} "
                f"center=({overlap_center.x:.1f},{overlap_center.y:.1f},{overlap_center.z:.1f}) "
                f"half=({overlap_half_size.x:.1f},{overlap_half_size.y:.1f},{overlap_half_size.z:.1f}) "
                f"hit={_hit_name}"
            )
            return True

    if not bool(getattr(config.spawn, "use_landmark_environment_overlap", True)):
        return False

    landmark_probe_radius_cm = max(
        2.0,
        float(getattr(config.spawn, "landmark_overlap_probe_radius_cm", 10.0)),
    )
    limb_trace_radius_cm = max(
        1.0,
        float(getattr(config.spawn, "limb_overlap_trace_radius_cm", 8.0)),
    )
    ignore_actors = [actor]

    landmark_probe_names = (
        "head",
        "chest",
        "pelvis",
        "left_elbow",
        "right_elbow",
        "left_hand",
        "right_hand",
        "left_knee",
        "right_knee",
    )
    for landmark_name in landmark_probe_names:
        landmark_location = pose_landmarks.get(landmark_name) if pose_landmarks else None
        if landmark_location is None:
            continue
        overlap_hit = unreal.SystemLibrary.sphere_trace_single(
            world,
            landmark_location,
            landmark_location,
            landmark_probe_radius_cm,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )
        if _is_blocking_hit(overlap_hit):
            if _is_ground_surface_overlap_hit(
                overlap_hit,
                ground_height_z,
                config,
                probe_bottom_z=float(landmark_location.z) - float(landmark_probe_radius_cm),
            ):
                continue
            unreal.log_warning(
                f"[DatasetEngine] OVERLAP_DIAG landmark={landmark_name} "
                f"loc=({landmark_location.x:.1f},{landmark_location.y:.1f},{landmark_location.z:.1f}) "
                f"radius={landmark_probe_radius_cm:.1f}"
            )
            return True

    # Exclude knee->foot segments: feet naturally touch the ground surface,
    # which is not a meaningful penetration. Keeping them causes 100% false
    # positives on flat terrain.
    limb_segments = (
        ("head", "chest"),
        ("chest", "pelvis"),
        ("chest", "left_elbow"),
        ("left_elbow", "left_hand"),
        ("chest", "right_elbow"),
        ("right_elbow", "right_hand"),
        ("pelvis", "left_knee"),
        ("pelvis", "right_knee"),
    )
    for start_name, end_name in limb_segments:
        start_location = pose_landmarks.get(start_name) if pose_landmarks else None
        end_location = pose_landmarks.get(end_name) if pose_landmarks else None
        if start_location is None or end_location is None:
            continue
        sweep_hit = unreal.SystemLibrary.sphere_trace_single(
            world,
            start_location,
            end_location,
            limb_trace_radius_cm,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )
        if _is_blocking_hit(sweep_hit):
            if _is_ground_surface_overlap_hit(
                sweep_hit,
                ground_height_z,
                config,
                probe_bottom_z=min(float(start_location.z), float(end_location.z)) - float(limb_trace_radius_cm),
            ):
                continue
            unreal.log_warning(
                f"[DatasetEngine] OVERLAP_DIAG limb_segment=({start_name}->{end_name}) "
                f"radius={limb_trace_radius_cm:.1f}"
            )
            return True

    return False


def _trajectory_bank_enabled(rig_cfg) -> bool:
    return bool(getattr(rig_cfg, "enable_spawn_point_trajectory_bank", False))


def _default_trajectory_bank_registry_dir() -> str:
    return os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "trajectory_bank_registry")
    ).replace("\\", "/")


def _global_camera_trajectory_library_enabled(rig_cfg) -> bool:
    return bool(getattr(rig_cfg, "enable_global_camera_trajectory_library", False))


def _global_camera_trajectory_library_path(rig_cfg) -> str:
    configured_path = str(getattr(rig_cfg, "global_camera_trajectory_library_path", "") or "").strip()
    if not configured_path:
        return ""
    return os.path.abspath(configured_path).replace("\\", "/")


def _load_global_camera_trajectory_library(rig_cfg) -> Tuple[Optional[dict], Tuple[Tuple[str, str], ...]]:
    global _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE
    global _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE_PATH
    global _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_INDEX

    library_path = _global_camera_trajectory_library_path(rig_cfg)
    if not library_path or not os.path.isfile(library_path):
        return None, ()

    if (
        _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE is not None
        and _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE_PATH == library_path
    ):
        return _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE, _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_INDEX

    try:
        with open(library_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        unreal.log_warning(
            "[DatasetEngine] Failed to load global camera trajectory library "
            f"from {library_path}: {exc}"
        )
        return None, ()

    scenes_section = payload.get("scenes", {}) if isinstance(payload, dict) else {}
    if not isinstance(scenes_section, dict):
        unreal.log_warning(
            "[DatasetEngine] Global camera trajectory library did not contain a valid "
            f"'scenes' section: {library_path}"
        )
        return None, ()

    trajectory_index = []
    for source_scene_key, raw_scene in scenes_section.items():
        if not isinstance(raw_scene, dict):
            continue
        raw_trajectories = raw_scene.get("trajectories", {}) or {}
        if not isinstance(raw_trajectories, dict):
            continue
        for camera_id, raw_sequence in raw_trajectories.items():
            if isinstance(raw_sequence, list) and len(raw_sequence) >= 2:
                trajectory_index.append((str(source_scene_key), str(camera_id)))

    _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE = payload
    _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE_PATH = library_path
    _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_INDEX = tuple(trajectory_index)
    return _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_CACHE, _GLOBAL_CAMERA_TRAJECTORY_LIBRARY_INDEX


def _trajectory_bank_registry_root_dir(rig_cfg) -> str:
    configured_dir = str(getattr(rig_cfg, "trajectory_bank_registry_dir", "") or "").strip()
    root_dir = configured_dir or _default_trajectory_bank_registry_dir()
    return os.path.abspath(root_dir).replace("\\", "/")


def _sanitize_trajectory_bank_token(raw_value: str) -> str:
    sanitized_value = "".join(
        character if (character.isalnum() or character in ("-", "_")) else "_"
        for character in str(raw_value or "").strip()
    )
    sanitized_value = sanitized_value.strip("_")
    return sanitized_value or "unknown"


def _signed_trajectory_bank_bucket(bucket_value: int) -> str:
    prefix = "m" if int(bucket_value) < 0 else "p"
    return f"{prefix}{abs(int(bucket_value)):05d}"


def _trajectory_key_from_rank(rank: int) -> str:
    return f"trajectory_{max(0, int(rank)):02d}"


def _global_trajectory_key(source_scene_key: str, camera_id: str) -> str:
    return f"global::{str(source_scene_key or '').strip()}::{str(camera_id or '').strip()}"


def _filesystem_safe_output_component(raw_value: str, fallback: str = "unknown") -> str:
    sanitized_value = sanitize_identifier(str(raw_value or "").strip())
    return sanitized_value or fallback


def _parse_ue_camera_extrinsic_matrix(raw_matrix_text: str):
    if not isinstance(raw_matrix_text, str):
        return None
    try:
        values = [
            float(token)
            for token in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw_matrix_text)
        ]
    except Exception:
        return None
    if len(values) != 16:
        return None
    return unreal.Matrix(
        unreal.Plane(values[0], values[1], values[2], values[3]),
        unreal.Plane(values[4], values[5], values[6], values[7]),
        unreal.Plane(values[8], values[9], values[10], values[11]),
        unreal.Plane(values[12], values[13], values[14], values[15]),
    )


def _solve_linear_system_3x3(
    coefficients: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]],
    values: Tuple[float, float, float],
) -> Optional[Tuple[float, float, float]]:
    augmented_rows = [
        [float(coefficients[row_index][0]), float(coefficients[row_index][1]), float(coefficients[row_index][2]), float(values[row_index])]
        for row_index in range(3)
    ]

    for pivot_index in range(3):
        pivot_row_index = max(
            range(pivot_index, 3),
            key=lambda row_index: abs(float(augmented_rows[row_index][pivot_index])),
        )
        pivot_value = float(augmented_rows[pivot_row_index][pivot_index])
        if abs(pivot_value) <= 1e-8:
            return None
        if pivot_row_index != pivot_index:
            augmented_rows[pivot_index], augmented_rows[pivot_row_index] = (
                augmented_rows[pivot_row_index],
                augmented_rows[pivot_index],
            )

        pivot_value = float(augmented_rows[pivot_index][pivot_index])
        augmented_rows[pivot_index] = [
            float(entry) / pivot_value
            for entry in augmented_rows[pivot_index]
        ]
        for row_index in range(3):
            if row_index == pivot_index:
                continue
            scale = float(augmented_rows[row_index][pivot_index])
            if abs(scale) <= 1e-8:
                continue
            augmented_rows[row_index] = [
                float(entry) - (scale * float(augmented_rows[pivot_index][column_index]))
                for column_index, entry in enumerate(augmented_rows[row_index])
            ]

    return (
        float(augmented_rows[0][3]),
        float(augmented_rows[1][3]),
        float(augmented_rows[2][3]),
    )


def _best_fit_focus_point_from_camera_rays(camera_locations, forward_vectors):
    if len(camera_locations) < 2 or len(forward_vectors) < 2:
        return None

    normal_matrix = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    rhs = [0.0, 0.0, 0.0]
    valid_ray_count = 0

    for location, forward_vector in zip(camera_locations, forward_vectors):
        direction_x = float(forward_vector.x)
        direction_y = float(forward_vector.y)
        direction_z = float(forward_vector.z)
        direction_length = math.sqrt(
            (direction_x * direction_x)
            + (direction_y * direction_y)
            + (direction_z * direction_z)
        )
        if direction_length <= 1e-6:
            continue
        direction_x /= direction_length
        direction_y /= direction_length
        direction_z /= direction_length

        projector = (
            (1.0 - (direction_x * direction_x), -(direction_x * direction_y), -(direction_x * direction_z)),
            (-(direction_y * direction_x), 1.0 - (direction_y * direction_y), -(direction_y * direction_z)),
            (-(direction_z * direction_x), -(direction_z * direction_y), 1.0 - (direction_z * direction_z)),
        )
        origin_x = float(location.x)
        origin_y = float(location.y)
        origin_z = float(location.z)
        projected_origin = (
            (projector[0][0] * origin_x) + (projector[0][1] * origin_y) + (projector[0][2] * origin_z),
            (projector[1][0] * origin_x) + (projector[1][1] * origin_y) + (projector[1][2] * origin_z),
            (projector[2][0] * origin_x) + (projector[2][1] * origin_y) + (projector[2][2] * origin_z),
        )
        for row_index in range(3):
            for column_index in range(3):
                normal_matrix[row_index][column_index] += float(projector[row_index][column_index])
            rhs[row_index] += float(projected_origin[row_index])
        valid_ray_count += 1

    if valid_ray_count < 2:
        return None

    solution = _solve_linear_system_3x3(
        (
            (float(normal_matrix[0][0]), float(normal_matrix[0][1]), float(normal_matrix[0][2])),
            (float(normal_matrix[1][0]), float(normal_matrix[1][1]), float(normal_matrix[1][2])),
            (float(normal_matrix[2][0]), float(normal_matrix[2][1]), float(normal_matrix[2][2])),
        ),
        (float(rhs[0]), float(rhs[1]), float(rhs[2])),
    )
    if solution is None:
        return None
    return unreal.Vector(float(solution[0]), float(solution[1]), float(solution[2]))


def _fallback_focus_point_from_camera_rays(
    camera_locations,
    forward_vectors,
    default_distance_cm: float = 250.0,
):
    if not camera_locations:
        return None

    average_origin = unreal.Vector(0.0, 0.0, 0.0)
    average_direction = unreal.Vector(0.0, 0.0, 0.0)
    for location in camera_locations:
        average_origin = unreal.Vector(
            float(average_origin.x) + float(location.x),
            float(average_origin.y) + float(location.y),
            float(average_origin.z) + float(location.z),
        )
    for forward_vector in forward_vectors:
        average_direction = unreal.Vector(
            float(average_direction.x) + float(forward_vector.x),
            float(average_direction.y) + float(forward_vector.y),
            float(average_direction.z) + float(forward_vector.z),
        )

    location_count = max(1, len(camera_locations))
    average_origin = unreal.Vector(
        float(average_origin.x) / float(location_count),
        float(average_origin.y) / float(location_count),
        float(average_origin.z) / float(location_count),
    )

    direction_length = _vector_magnitude(average_direction)
    if direction_length <= 1e-6:
        return average_origin
    scale = float(default_distance_cm) / float(direction_length)
    return unreal.Vector(
        float(average_origin.x) + (float(average_direction.x) * scale),
        float(average_origin.y) + (float(average_direction.y) * scale),
        float(average_origin.z) + (float(average_direction.z) * scale),
    )


def _global_library_anchor_frames(config: EngineConfig) -> List[int]:
    start_frame = int(config.sequence.start_frame)
    end_frame = int(config.sequence.end_frame)
    key_frames = sorted(
        {
            int(frame)
            for frame in (getattr(config.sequence, "key_frames", ()) or ())
            if start_frame <= int(frame) <= end_frame
        }
    )
    if start_frame not in key_frames:
        key_frames.insert(0, start_frame)
    if end_frame not in key_frames:
        key_frames.append(end_frame)
    return sorted(set(key_frames))


def _trajectory_bank_entry_from_global_camera_sequence(
    raw_sequence,
    config: EngineConfig,
    rank: int,
) -> Optional[_TrajectoryBankEntry]:
    if not isinstance(raw_sequence, list) or len(raw_sequence) < 2:
        return None

    camera_locations = []
    forward_vectors = []
    for raw_matrix_text in raw_sequence:
        matrix = _parse_ue_camera_extrinsic_matrix(raw_matrix_text)
        if matrix is None:
            continue
        location = matrix.get_origin()
        rotation = matrix.rotator()
        forward_vector = rotation.get_forward_vector()
        camera_locations.append(location)
        forward_vectors.append(forward_vector)

    if len(camera_locations) < 2:
        return None

    focus_point = _best_fit_focus_point_from_camera_rays(camera_locations, forward_vectors)
    if focus_point is None:
        focus_point = _fallback_focus_point_from_camera_rays(camera_locations, forward_vectors)
    if focus_point is None:
        return None

    anchor_frames = _global_library_anchor_frames(config)
    if len(anchor_frames) < 2:
        return None

    start_frame = int(config.sequence.start_frame)
    end_frame = int(config.sequence.end_frame)
    sequence_span = max(1, end_frame - start_frame)
    max_source_index = len(camera_locations) - 1
    anchors: List[_TrajectoryBankAnchor] = []
    previous_azimuth_deg = 0.0

    for output_frame in anchor_frames:
        frame_alpha = (float(output_frame) - float(start_frame)) / float(sequence_span)
        source_index = int(round(frame_alpha * float(max_source_index)))
        source_index = max(0, min(max_source_index, source_index))
        location = camera_locations[source_index]

        offset_x = float(location.x) - float(focus_point.x)
        offset_y = float(location.y) - float(focus_point.y)
        offset_z = float(location.z) - float(focus_point.z)
        horizontal_distance_cm = math.hypot(offset_x, offset_y)
        distance_cm = math.sqrt(
            (offset_x * offset_x)
            + (offset_y * offset_y)
            + (offset_z * offset_z)
        )
        if distance_cm <= 1e-3:
            return None

        if horizontal_distance_cm > 1e-3:
            previous_azimuth_deg = _wrap_degrees(
                math.degrees(math.atan2(-offset_y, -offset_x))
            )
        elevation_deg = math.degrees(
            math.asin(max(-1.0, min(1.0, offset_z / distance_cm)))
        )
        anchors.append(
            _TrajectoryBankAnchor(
                source_frame=int(output_frame),
                output_frame=int(output_frame),
                azimuth_deg=float(previous_azimuth_deg),
                elevation_deg=float(elevation_deg),
                distance_cm=float(distance_cm),
            )
        )

    if len(anchors) < 2:
        return None

    return _TrajectoryBankEntry(
        anchors=anchors,
        generation_focal_length_mm=0.0,
        rank=int(rank),
    )

def _trajectory_bank_scene_label_map_key(scene_label: str) -> str:
    if "_scene_" in str(scene_label or ""):
        map_key = str(scene_label).rsplit("_scene_", 1)[0]
    else:
        map_key = str(scene_label or "")
    return str(map_key or "").strip()


def _trajectory_bank_map_keys(
    scene_label: str = "",
    map_name: str = "",
    map_path: str = "",
) -> List[str]:
    map_keys = []
    seen = set()
    for raw_map_key in (
        str(map_name or "").strip(),
        _trajectory_bank_scene_label_map_key(scene_label),
        *map_name_aliases(map_path, map_name),
    ):
        sanitized_map_key = _sanitize_trajectory_bank_token(raw_map_key or "UnknownMap")
        if not sanitized_map_key or sanitized_map_key in seen:
            continue
        seen.add(sanitized_map_key)
        map_keys.append(sanitized_map_key)
    return map_keys or ["UnknownMap"]


def _trajectory_bank_map_key(
    scene_label: str = "",
    map_name: str = "",
    map_path: str = "",
) -> str:
    return _trajectory_bank_map_keys(scene_label=scene_label, map_name=map_name, map_path=map_path)[0]


def _trajectory_bank_spawn_key(character: SpawnedCharacter, rig_cfg) -> str:
    actor_location = character.actor.get_actor_location()
    actor_rotation = character.actor.get_actor_rotation()
    position_quantization_cm = max(
        1.0,
        float(getattr(rig_cfg, "trajectory_bank_spawn_position_quantization_cm", 50.0)),
    )
    yaw_quantization_deg = max(
        1.0,
        float(getattr(rig_cfg, "trajectory_bank_spawn_yaw_quantization_deg", 15.0)),
    )
    quantized_x = int(round(float(actor_location.x) / position_quantization_cm))
    quantized_y = int(round(float(actor_location.y) / position_quantization_cm))
    quantized_z = int(round(float(actor_location.z) / position_quantization_cm))
    quantized_yaw = int(round(_wrap_degrees(float(actor_rotation.yaw)) / yaw_quantization_deg))
    return (
        f"spawn_x{_signed_trajectory_bank_bucket(quantized_x)}"
        f"_y{_signed_trajectory_bank_bucket(quantized_y)}"
        f"_z{_signed_trajectory_bank_bucket(quantized_z)}"
        f"_yaw{_signed_trajectory_bank_bucket(quantized_yaw)}"
    )


def trajectory_spawn_key_for_character(character: SpawnedCharacter, rig_cfg) -> str:
    return _trajectory_bank_spawn_key(character, rig_cfg)


def _trajectory_bank_file_path(
    scene_label: str,
    character: SpawnedCharacter,
    rig_cfg,
    map_name: str = "",
    map_path: str = "",
) -> str:
    map_key = _trajectory_bank_map_key(scene_label=scene_label, map_name=map_name, map_path=map_path)
    spawn_key = _trajectory_bank_spawn_key(character, rig_cfg)
    return _trajectory_bank_file_path_for_keys(map_key, spawn_key, rig_cfg)


def _trajectory_bank_candidate_file_paths(
    scene_label: str,
    character: SpawnedCharacter,
    rig_cfg,
    map_name: str = "",
    map_path: str = "",
) -> List[str]:
    spawn_key = _trajectory_bank_spawn_key(character, rig_cfg)
    return [
        _trajectory_bank_file_path_for_keys(map_key, spawn_key, rig_cfg)
        for map_key in _trajectory_bank_map_keys(
            scene_label=scene_label,
            map_name=map_name,
            map_path=map_path,
        )
    ]


def _trajectory_bank_file_path_for_keys(map_key: str, spawn_key: str, rig_cfg) -> str:
    return os.path.join(
        _trajectory_bank_registry_root_dir(rig_cfg),
        _sanitize_trajectory_bank_token(map_key),
        f"{_sanitize_trajectory_bank_token(spawn_key)}.json",
    ).replace("\\", "/")


def count_banked_trajectory_entries_for_spawn(
    map_name: str,
    spawn_key: str,
    rig_cfg,
    map_path: str = "",
) -> int:
    if not _trajectory_bank_enabled(rig_cfg):
        return 0
    bank_file_paths = [
        _trajectory_bank_file_path_for_keys(map_key, spawn_key, rig_cfg)
        for map_key in _trajectory_bank_map_keys(map_name=map_name, map_path=map_path)
    ]
    return len(_read_trajectory_bank_entries_from_paths(bank_file_paths))


def _trajectory_bank_entry_signature(bank_entry: _TrajectoryBankEntry) -> tuple:
    return tuple(
        (
            int(anchor.source_frame),
            int(anchor.output_frame),
            int(round(_wrap_degrees(anchor.azimuth_deg) / 6.0)),
            int(round(float(anchor.elevation_deg) / 4.0)),
            int(round(float(anchor.distance_cm) / 20.0)),
        )
        for anchor in bank_entry.anchors
    )


def _trajectory_bank_entry_from_variant(
    trajectory_variant: _TrajectoryVariant,
    focal_length_mm: float,
    rank: int,
) -> Optional[_TrajectoryBankEntry]:
    if not trajectory_variant.candidate_path:
        return None

    anchors = [
        _TrajectoryBankAnchor(
            source_frame=int(candidate.source_frame),
            output_frame=int(candidate.frame),
            azimuth_deg=float(candidate.azimuth_deg),
            elevation_deg=float(candidate.elevation_deg),
            distance_cm=float(candidate.distance_cm),
        )
        for candidate in trajectory_variant.candidate_path
    ]
    if len(anchors) < 2:
        return None

    return _TrajectoryBankEntry(
        anchors=anchors,
        generation_focal_length_mm=float(focal_length_mm),
        rank=int(trajectory_variant.rank if trajectory_variant.rank >= 0 else rank),
    )


def _serialize_trajectory_bank_entry(bank_entry: _TrajectoryBankEntry) -> dict:
    return {
        "rank": int(bank_entry.rank),
        "generation_focal_length_mm": float(bank_entry.generation_focal_length_mm),
        "anchors": [
            {
                "source_frame": int(anchor.source_frame),
                "output_frame": int(anchor.output_frame),
                "azimuth_deg": float(anchor.azimuth_deg),
                "elevation_deg": float(anchor.elevation_deg),
                "distance_cm": float(anchor.distance_cm),
            }
            for anchor in bank_entry.anchors
        ],
    }


def _deserialize_trajectory_bank_entry(raw_entry) -> Optional[_TrajectoryBankEntry]:
    if not isinstance(raw_entry, dict):
        return None

    raw_anchors = raw_entry.get("anchors", []) or []
    anchors = []
    for raw_anchor in raw_anchors:
        if not isinstance(raw_anchor, dict):
            continue
        try:
            anchors.append(
                _TrajectoryBankAnchor(
                    source_frame=int(raw_anchor["source_frame"]),
                    output_frame=int(raw_anchor["output_frame"]),
                    azimuth_deg=float(raw_anchor["azimuth_deg"]),
                    elevation_deg=float(raw_anchor["elevation_deg"]),
                    distance_cm=float(raw_anchor["distance_cm"]),
                )
            )
        except Exception:
            continue

    if len(anchors) < 2:
        return None

    return _TrajectoryBankEntry(
        anchors=anchors,
        generation_focal_length_mm=float(raw_entry.get("generation_focal_length_mm", 0.0)),
        rank=int(raw_entry.get("rank", 0)),
    )


def _read_trajectory_bank_entries(bank_file_path: str) -> List[_TrajectoryBankEntry]:
    if not bank_file_path or not os.path.isfile(bank_file_path):
        return []

    try:
        with open(bank_file_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return []

    if not isinstance(payload, dict):
        return []
    if int(payload.get("version", 0)) != _TRAJECTORY_BANK_VERSION:
        return []

    bank_entries = []
    for raw_entry in payload.get("entries", []) or []:
        bank_entry = _deserialize_trajectory_bank_entry(raw_entry)
        if bank_entry is not None:
            bank_entries.append(bank_entry)
    return bank_entries


def _read_trajectory_bank_entries_from_paths(bank_file_paths: List[str]) -> List[_TrajectoryBankEntry]:
    merged_entries = []
    seen_signatures = set()
    for bank_file_path in bank_file_paths:
        for bank_entry in _read_trajectory_bank_entries(bank_file_path):
            signature = _trajectory_bank_entry_signature(bank_entry)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            merged_entries.append(bank_entry)
    return merged_entries


def _merge_trajectory_bank_entries(
    fresh_entries: List[_TrajectoryBankEntry],
    existing_entries: List[_TrajectoryBankEntry],
    max_entry_count: int,
) -> List[_TrajectoryBankEntry]:
    merged_entries = []
    seen_signatures = set()

    for bank_entry in list(fresh_entries) + list(existing_entries):
        signature = _trajectory_bank_entry_signature(bank_entry)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        merged_entries.append(bank_entry)
        if len(merged_entries) >= max_entry_count:
            break

    for rank, bank_entry in enumerate(merged_entries):
        bank_entry.rank = rank
    return merged_entries


def _trajectory_bank_lock_acquire(bank_file_path: str, timeout_seconds: float = 3.0) -> Optional[int]:
    lock_path = bank_file_path + ".lock"
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            return fd
        except (FileExistsError, OSError):
            time.sleep(0.02)
    return None


def _trajectory_bank_lock_release(bank_file_path: str, lock_fd: Optional[int]) -> None:
    if lock_fd is not None:
        try:
            os.close(lock_fd)
        except Exception:
            pass
    lock_path = bank_file_path + ".lock"
    try:
        os.remove(lock_path)
    except Exception:
        pass


def _write_trajectory_bank_entries(
    scene_label: str,
    character: SpawnedCharacter,
    rig_cfg,
    bank_entries: List[_TrajectoryBankEntry],
    map_name: str = "",
    map_path: str = "",
) -> None:
    if not bank_entries:
        return

    bank_file_path = _trajectory_bank_file_path(
        scene_label,
        character,
        rig_cfg,
        map_name=map_name,
        map_path=map_path,
    )
    actor_location = character.actor.get_actor_location()
    actor_rotation = character.actor.get_actor_rotation()
    payload = {
        "version": _TRAJECTORY_BANK_VERSION,
        "scene_label": scene_label,
        "map_key": _trajectory_bank_map_key(
            scene_label=scene_label,
            map_name=map_name,
            map_path=map_path,
        ),
        "spawn_key": _trajectory_bank_spawn_key(character, rig_cfg),
        "spawn_location_cm": {
            "x": float(actor_location.x),
            "y": float(actor_location.y),
            "z": float(actor_location.z),
        },
        "spawn_rotation_deg": {
            "yaw": float(actor_rotation.yaw),
            "pitch": float(actor_rotation.pitch),
            "roll": float(actor_rotation.roll),
        },
        "entries": [
            _serialize_trajectory_bank_entry(bank_entry)
            for bank_entry in bank_entries
        ],
    }

    os.makedirs(os.path.dirname(bank_file_path), exist_ok=True)
    temporary_file_path = f"{bank_file_path}.tmp"
    with open(temporary_file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary_file_path, bank_file_path)


def _save_trajectory_bank_variants(
    scene_label: str,
    character: SpawnedCharacter,
    rig_cfg,
    focal_length_mm: float,
    trajectory_variants: List[_TrajectoryVariant],
    map_name: str = "",
    map_path: str = "",
) -> None:
    if not _trajectory_bank_enabled(rig_cfg):
        return

    max_entry_count = max(
        1,
        int(getattr(rig_cfg, "trajectory_bank_max_entries_per_spawn", 20)),
    )
    fresh_entries = []
    for rank, trajectory_variant in enumerate(trajectory_variants[:max_entry_count]):
        bank_entry = _trajectory_bank_entry_from_variant(
            trajectory_variant,
            focal_length_mm,
            rank,
        )
        if bank_entry is not None:
            fresh_entries.append(bank_entry)

    if not fresh_entries:
        return

    bank_file_paths = _trajectory_bank_candidate_file_paths(
        scene_label,
        character,
        rig_cfg,
        map_name=map_name,
        map_path=map_path,
    )
    primary_bank_path = _trajectory_bank_file_path(
        scene_label,
        character,
        rig_cfg,
        map_name=map_name,
        map_path=map_path,
    )
    lock_fd = _trajectory_bank_lock_acquire(primary_bank_path)
    try:
        existing_entries = _read_trajectory_bank_entries_from_paths(bank_file_paths)
        merged_entries = _merge_trajectory_bank_entries(
            fresh_entries,
            existing_entries,
            max_entry_count,
        )
        _write_trajectory_bank_entries(
            scene_label,
            character,
            rig_cfg,
            merged_entries,
            map_name=map_name,
            map_path=map_path,
        )
    finally:
        _trajectory_bank_lock_release(primary_bank_path, lock_fd)


def _trajectory_output_usage_count(
    scene_label: str,
    character: SpawnedCharacter,
    trajectory_key: str,
    config: EngineConfig,
    map_name: str = "",
    map_path: str = "",
) -> int:
    map_keys = _trajectory_bank_map_keys(
        scene_label=scene_label,
        map_name=map_name,
        map_path=map_path,
    )
    spawn_key = _trajectory_bank_spawn_key(character, config.camera_rig)
    safe_spawn_key = _filesystem_safe_output_component(spawn_key, "spawn")
    safe_trajectory_key = _filesystem_safe_output_component(str(trajectory_key), "trajectory")
    candidate_roots = [
        str(config.render.base_output_dir),
        *list(config.render.output_fallback_dirs),
    ]
    usage_count = 0
    seen_scene_dirs = set()

    for root_dir in candidate_roots:
        for map_key in map_keys:
            trajectory_dir = os.path.join(
                os.path.abspath(root_dir),
                map_key,
                safe_spawn_key,
                safe_trajectory_key,
            )
            if not os.path.isdir(trajectory_dir):
                continue
            try:
                for child_entry in os.scandir(trajectory_dir):
                    if not child_entry.is_dir():
                        continue
                    child_name = str(child_entry.name)
                    if not child_name.lower().startswith("scene_"):
                        continue
                    scene_dir = os.path.abspath(child_entry.path)
                    if scene_dir in seen_scene_dirs:
                        continue
                    seen_scene_dirs.add(scene_dir)
                    usage_count += 1
            except Exception:
                continue

    return usage_count


def _batch_trajectory_output_usage_counts(
    scene_label: str,
    character: SpawnedCharacter,
    trajectory_keys: List[str],
    config: EngineConfig,
    map_name: str = "",
    map_path: str = "",
) -> dict:
    if not trajectory_keys:
        return {}

    map_keys = _trajectory_bank_map_keys(
        scene_label=scene_label,
        map_name=map_name,
        map_path=map_path,
    )
    spawn_key = _trajectory_bank_spawn_key(character, config.camera_rig)
    safe_spawn_key = _filesystem_safe_output_component(spawn_key, "spawn")
    candidate_roots = [
        str(config.render.base_output_dir),
        *list(config.render.output_fallback_dirs),
    ]
    usage_counts = {key: 0 for key in trajectory_keys}
    output_dir_name_to_trajectory_key = {
        _filesystem_safe_output_component(str(trajectory_key), "trajectory"): trajectory_key
        for trajectory_key in trajectory_keys
    }
    seen_scene_dirs = set()

    for root_dir in candidate_roots:
        for map_key in map_keys:
            parent_dir = os.path.join(os.path.abspath(root_dir), map_key, safe_spawn_key)
            if not os.path.isdir(parent_dir):
                continue
            try:
                for traj_entry in os.scandir(parent_dir):
                    if not traj_entry.is_dir():
                        continue
                    raw_trajectory_key = output_dir_name_to_trajectory_key.get(str(traj_entry.name))
                    if raw_trajectory_key is None:
                        continue
                    try:
                        for child_entry in os.scandir(traj_entry.path):
                            if not child_entry.is_dir():
                                continue
                            if not str(child_entry.name).lower().startswith("scene_"):
                                continue
                            scene_dir = os.path.abspath(child_entry.path)
                            if scene_dir in seen_scene_dirs:
                                continue
                            seen_scene_dirs.add(scene_dir)
                            usage_counts[raw_trajectory_key] = usage_counts.get(raw_trajectory_key, 0) + 1
                    except Exception:
                        continue
            except Exception:
                continue

    return usage_counts


def _sort_trajectory_bank_entries_for_reuse(
    bank_entries: List[_TrajectoryBankEntry],
    scene_label: str,
    character: SpawnedCharacter,
    config: EngineConfig,
    map_name: str = "",
    map_path: str = "",
) -> List[_TrajectoryBankEntry]:
    trajectory_keys = [_trajectory_key_from_rank(bank_entry.rank) for bank_entry in bank_entries]
    usage_counts = _batch_trajectory_output_usage_counts(
        scene_label,
        character,
        trajectory_keys,
        config,
        map_name=map_name,
        map_path=map_path,
    )
    ranked_entries = []
    for bank_entry, trajectory_key in zip(bank_entries, trajectory_keys):
        ranked_entries.append((usage_counts.get(trajectory_key, 0), int(bank_entry.rank), bank_entry))

    ranked_entries.sort(key=lambda entry: (int(entry[0]), int(entry[1])))
    return [bank_entry for _usage_count, _rank, bank_entry in ranked_entries]


def _trajectory_variant_from_bank_entry(
    world,
    character: SpawnedCharacter,
    bank_entry: _TrajectoryBankEntry,
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
) -> Optional[_TrajectoryVariant]:
    if world is None or len(bank_entry.anchors) < 2:
        return None

    ignore_actors = [character.actor]
    candidate_path: List[_HemisphereCameraCandidate] = []

    try:
        for anchor in bank_entry.anchors:
            sample_time_seconds = _animation_time_for_sequence_frame(
                character,
                int(anchor.source_frame),
                config,
            )
            _apply_preview_animation_pose(
                character.skeletal_mesh_component,
                character.animation_asset,
                sample_time_seconds,
            )
            focus_point = _compute_focus_point(character.actor)
            sampling_center = _compute_camera_sampling_center(character.actor, rig_cfg)
            subject_points, core_subject_points = _collect_subject_projection_point_sets(
                character.actor,
                character.skeletal_mesh_component,
                rig_cfg,
            )
            location = _position_on_orbit(
                sampling_center,
                float(anchor.azimuth_deg),
                float(anchor.distance_cm),
                float(anchor.elevation_deg),
            )
            if _camera_x_range_error(location, rig_cfg) is not None:
                return None
            absolute_camera_z_max_cm = _resolve_absolute_camera_z_limit_cm(character.actor, rig_cfg)
            if (
                absolute_camera_z_max_cm is not None
                and float(location.z) > float(absolute_camera_z_max_cm)
            ):
                return None

            rotation = unreal.MathLibrary.find_look_at_rotation(location, focus_point)
            camera_pose = CameraRigPose(
                frame=int(anchor.output_frame),
                location=location,
                rotation=rotation,
                focus_point=focus_point,
            )
            safety_error = _camera_pose_safety_error(
                world,
                focus_point,
                location,
                None,
                ignore_actors,
                rig_cfg,
            )
            if safety_error is not None:
                return None

            if bool(getattr(rig_cfg, "require_subject_framing_for_keyframe_candidates", False)):
                framing_error = _validate_subject_points_in_camera_frame(
                    subject_points,
                    camera_pose,
                    focal_length_mm,
                    rig_cfg,
                    core_subject_points=core_subject_points,
                )
                if framing_error is not None:
                    return None

            visibility_error = _validate_subject_visibility_in_camera_frame(
                world,
                subject_points,
                camera_pose,
                rig_cfg,
                ignore_actors,
            )
            if visibility_error is not None:
                return None

            subject_facing_vector = _estimate_subject_facing_vector(
                character.actor,
                character.skeletal_mesh_component,
            )
            frontal_alignment = _camera_frontal_alignment_score(
                character.actor,
                focus_point,
                location,
                subject_facing_vector=subject_facing_vector,
            )
            eye_level_score = _camera_eye_level_score(float(anchor.elevation_deg), rig_cfg)
            candidate_path.append(
                _HemisphereCameraCandidate(
                    frame=int(anchor.output_frame),
                    source_frame=int(anchor.source_frame),
                    location=location,
                    rotation=rotation,
                    focus_point=focus_point,
                    azimuth_deg=float(anchor.azimuth_deg),
                    elevation_deg=float(anchor.elevation_deg),
                    distance_cm=float(anchor.distance_cm),
                    height_cm=float(anchor.distance_cm) * math.sin(math.radians(float(anchor.elevation_deg))),
                    frontal_alignment=float(frontal_alignment),
                    eye_level_score=float(eye_level_score),
                )
            )
    finally:
        _apply_preview_animation_pose(
            character.skeletal_mesh_component,
            character.animation_asset,
            0.0,
        )

    candidate_path.sort(key=lambda candidate: int(candidate.frame))
    candidate_base_poses = [
        CameraRigPose(
            frame=int(candidate.frame),
            location=candidate.location,
            rotation=candidate.rotation,
            focus_point=candidate.focus_point,
        )
        for candidate in candidate_path
    ]
    trajectory_motion_error = _camera_pose_sequence_motion_validation_error(
        candidate_base_poses,
        rig_cfg,
        validate_min_keyframe_translation=True,
        validate_keyframe_similarity=True,
    )
    if trajectory_motion_error is not None:
        return None

    return _TrajectoryVariant(
        base_poses=candidate_base_poses,
        candidate_path=candidate_path,
        source="bank",
        rank=int(bank_entry.rank),
        trajectory_key=_trajectory_key_from_rank(bank_entry.rank),
    )


def _load_trajectory_bank_variants(
    world,
    character: SpawnedCharacter,
    scene_label: str,
    config: EngineConfig,
    focal_length_mm: float,
    excluded_trajectory_keys=None,
    existing_trajectory_pose_sets=None,
    map_name: str = "",
    map_path: str = "",
) -> List[_TrajectoryVariant]:
    rig_cfg = config.camera_rig
    if not _trajectory_bank_enabled(rig_cfg):
        return []

    bank_file_paths = _trajectory_bank_candidate_file_paths(
        scene_label,
        character,
        rig_cfg,
        map_name=map_name,
        map_path=map_path,
    )
    bank_entries = _read_trajectory_bank_entries_from_paths(bank_file_paths)
    if not bank_entries:
        return []

    bank_entries = _sort_trajectory_bank_entries_for_reuse(
        bank_entries,
        scene_label,
        character,
        config,
        map_name=map_name,
        map_path=map_path,
    )
    excluded_trajectory_keys = {
        str(trajectory_key)
        for trajectory_key in (excluded_trajectory_keys or ())
        if str(trajectory_key).strip()
    }
    existing_trajectory_pose_sets = tuple(pose_set for pose_set in (existing_trajectory_pose_sets or ()) if pose_set)
    diversity_filter_enabled = bool(
        existing_trajectory_pose_sets
        and getattr(rig_cfg, "enable_spawn_batch_trajectory_diversity_filter", True)
    )
    max_focal_length_delta_mm = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_bank_reuse_max_focal_length_delta_mm", 0.0)),
    )

    reuse_limit = max(
        1,
        int(getattr(rig_cfg, "trajectory_bank_reuse_limit_per_build", 20)),
    )
    trajectory_variants = []
    focal_length_rejection_count = 0
    similarity_rejection_count = 0
    for bank_entry in bank_entries[:reuse_limit]:
        if _trajectory_key_from_rank(bank_entry.rank) in excluded_trajectory_keys:
            continue
        if (
            max_focal_length_delta_mm > 0.0
            and float(bank_entry.generation_focal_length_mm) > 0.0
            and abs(float(bank_entry.generation_focal_length_mm) - float(focal_length_mm)) > max_focal_length_delta_mm
        ):
            focal_length_rejection_count += 1
            continue
        trajectory_variant = _trajectory_variant_from_bank_entry(
            world,
            character,
            bank_entry,
            rig_cfg,
            config,
            focal_length_mm,
        )
        if trajectory_variant is not None:
            if diversity_filter_enabled and _trajectory_pose_set_conflicts_with_existing_batch(
                trajectory_variant.base_poses,
                existing_trajectory_pose_sets,
                rig_cfg,
            ):
                similarity_rejection_count += 1
                continue
            trajectory_variants.append(trajectory_variant)

    if focal_length_rejection_count:
        unreal.log(
            "[DatasetEngine] Skipped "
            f"{focal_length_rejection_count} banked trajectory candidate(s) for {scene_label} at "
            f"{focal_length_mm:.1f}mm because the source focal length differed by more than "
            f"{max_focal_length_delta_mm:.1f}mm."
        )
    if similarity_rejection_count:
        unreal.log(
            "[DatasetEngine] Skipped "
            f"{similarity_rejection_count} banked trajectory candidate(s) for {scene_label} at "
            f"{focal_length_mm:.1f}mm because they were too similar to earlier trajectories in the active spawn batch."
        )
    if trajectory_variants:
        unreal.log(
            "[DatasetEngine] Reused "
            f"{len(trajectory_variants)} banked trajectory candidate(s) for {scene_label} "
            f"from {bank_file_paths[0]}"
        )
    return trajectory_variants


def _load_global_camera_trajectory_variants(
    world,
    character: SpawnedCharacter,
    scene_label: str,
    rng,
    config: EngineConfig,
    focal_length_mm: float,
    excluded_trajectory_keys=None,
    existing_trajectory_pose_sets=None,
) -> List[_TrajectoryVariant]:
    rig_cfg = config.camera_rig
    if not _global_camera_trajectory_library_enabled(rig_cfg):
        return []

    payload, trajectory_index = _load_global_camera_trajectory_library(rig_cfg)
    if not payload or not trajectory_index:
        return []

    scenes_section = payload.get("scenes", {}) or {}
    if not isinstance(scenes_section, dict):
        return []

    excluded_trajectory_keys = {
        str(trajectory_key)
        for trajectory_key in (excluded_trajectory_keys or ())
        if str(trajectory_key).strip()
    }
    existing_trajectory_pose_sets = tuple(
        pose_set for pose_set in (existing_trajectory_pose_sets or ()) if pose_set
    )
    diversity_filter_enabled = bool(
        existing_trajectory_pose_sets
        and getattr(rig_cfg, "enable_spawn_batch_trajectory_diversity_filter", True)
    )

    sample_count = max(
        1,
        int(getattr(rig_cfg, "global_camera_trajectory_library_sample_count", 8)),
    )
    candidate_index = list(trajectory_index)
    try:
        rng.shuffle(candidate_index)
    except Exception:
        pass

    max_attempts = min(len(candidate_index), max(sample_count * 4, sample_count))
    conversion_rejection_count = 0
    validation_rejection_count = 0
    similarity_rejection_count = 0
    trajectory_variants = []

    for rank, (source_scene_key, camera_id) in enumerate(candidate_index[:max_attempts], start=1):
        trajectory_key = _global_trajectory_key(source_scene_key, camera_id)
        if trajectory_key in excluded_trajectory_keys:
            continue

        raw_scene = scenes_section.get(source_scene_key, {}) or {}
        raw_trajectories = raw_scene.get("trajectories", {}) or {}
        raw_sequence = raw_trajectories.get(camera_id)
        bank_entry = _trajectory_bank_entry_from_global_camera_sequence(
            raw_sequence,
            config,
            rank=rank,
        )
        if bank_entry is None:
            conversion_rejection_count += 1
            continue

        trajectory_variant = _trajectory_variant_from_bank_entry(
            world,
            character,
            bank_entry,
            rig_cfg,
            config,
            focal_length_mm,
        )
        if trajectory_variant is None:
            validation_rejection_count += 1
            continue

        trajectory_variant = replace(
            trajectory_variant,
            source="global",
            rank=int(rank),
            trajectory_key=trajectory_key,
        )
        if diversity_filter_enabled and _trajectory_pose_set_conflicts_with_existing_batch(
            trajectory_variant.base_poses,
            existing_trajectory_pose_sets,
            rig_cfg,
        ):
            similarity_rejection_count += 1
            continue

        trajectory_variants.append(trajectory_variant)
        if len(trajectory_variants) >= sample_count:
            break

    if conversion_rejection_count:
        unreal.log(
            "[DatasetEngine] Skipped "
            f"{conversion_rejection_count} global trajectory template(s) for {scene_label} "
            "because they could not be converted into reusable orbit anchors."
        )
    if validation_rejection_count:
        unreal.log(
            "[DatasetEngine] Skipped "
            f"{validation_rejection_count} global trajectory template(s) for {scene_label} "
            "because they did not validate against the active subject placement."
        )
    if similarity_rejection_count:
        unreal.log(
            "[DatasetEngine] Skipped "
            f"{similarity_rejection_count} global trajectory template(s) for {scene_label} "
            "because they were too similar to earlier trajectories in the active spawn batch."
        )
    if trajectory_variants:
        unreal.log(
            "[DatasetEngine] Reused "
            f"{len(trajectory_variants)} global trajectory template(s) for {scene_label} "
            f"from {_global_camera_trajectory_library_path(rig_cfg)}"
        )
    return trajectory_variants


def _validate_candidate_trajectory_variants(
    world: object,
    character: SpawnedCharacter,
    scene_label: str,
    trajectory_variants: List[_TrajectoryVariant],
    rng,
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
    existing_trajectory_pose_sets=None,
) -> Tuple[Optional[_TrajectoryVariantValidationResult], List[str]]:
    variant_errors = []
    existing_trajectory_pose_sets = tuple(pose_set for pose_set in (existing_trajectory_pose_sets or ()) if pose_set)
    diversity_filter_enabled = bool(
        existing_trajectory_pose_sets
        and getattr(rig_cfg, "enable_spawn_batch_trajectory_diversity_filter", True)
    )

    for trajectory_index, trajectory_variant in enumerate(trajectory_variants, start=1):
        if diversity_filter_enabled and _trajectory_pose_set_conflicts_with_existing_batch(
            trajectory_variant.base_poses,
            existing_trajectory_pose_sets,
            rig_cfg,
        ):
            variant_errors.append("rejected by active spawn batch diversity before dense validation")
            continue
        try:
            adjacent_baselines_cm = _sample_adjacent_baselines_cm(rng, rig_cfg)
            cumulative_offsets_cm = [0.0]
            for offset_cm in adjacent_baselines_cm:
                cumulative_offsets_cm.append(cumulative_offsets_cm[-1] + offset_cm)

            anchor_precheck_error = _validate_multicamera_anchor_precheck(
                world,
                character,
                trajectory_variant,
                cumulative_offsets_cm,
                rig_cfg,
                config,
                focal_length_mm,
            )
            if anchor_precheck_error is not None:
                raise RuntimeError(anchor_precheck_error)

            (
                candidate_base_poses,
                _dense_base_poses,
                dense_camera_pose_sets,
            ) = _repair_edge_camera_key_poses_if_needed(
                world,
                character,
                scene_label,
                trajectory_variant.base_poses,
                cumulative_offsets_cm,
                rig_cfg,
                    config,
                    focal_length_mm,
                )
            if diversity_filter_enabled and _trajectory_pose_set_conflicts_with_existing_batch(
                candidate_base_poses,
                existing_trajectory_pose_sets,
                rig_cfg,
            ):
                variant_errors.append("rejected by active spawn batch diversity after edge-window repair")
                continue
            _validate_dense_camera_pose_sets(
                world,
                character,
                dense_camera_pose_sets,
                rig_cfg,
                config,
                focal_length_mm,
            )
            return (
                _TrajectoryVariantValidationResult(
                    selected_variant=trajectory_variant,
                    base_poses=candidate_base_poses,
                    dense_camera_pose_sets=dense_camera_pose_sets,
                    adjacent_baselines_cm=adjacent_baselines_cm,
                    cumulative_offsets_cm=cumulative_offsets_cm,
                ),
                variant_errors,
            )
        except Exception as exc:
            variant_errors.append(str(exc))
            if trajectory_index < len(trajectory_variants):
                unreal.log_warning(
                    "[DatasetEngine] Camera trajectory candidate "
                    f"{trajectory_index} ({trajectory_variant.source}) failed for {scene_label} at "
                    f"{focal_length_mm:.1f}mm: {exc}"
                )

    return None, variant_errors


def _filter_trajectory_variants_for_spawn_batch(
    trajectory_variants: List[_TrajectoryVariant],
    existing_trajectory_pose_sets,
    rig_cfg,
) -> Tuple[List[_TrajectoryVariant], int]:
    existing_trajectory_pose_sets = tuple(pose_set for pose_set in (existing_trajectory_pose_sets or ()) if pose_set)
    if not existing_trajectory_pose_sets:
        return trajectory_variants, 0
    if not bool(getattr(rig_cfg, "enable_spawn_batch_trajectory_diversity_filter", True)):
        return trajectory_variants, 0

    filtered_variants = []
    rejected_count = 0
    for trajectory_variant in trajectory_variants:
        if _trajectory_pose_set_conflicts_with_existing_batch(
            trajectory_variant.base_poses,
            existing_trajectory_pose_sets,
            rig_cfg,
        ):
            rejected_count += 1
            continue
        filtered_variants.append(trajectory_variant)
    return filtered_variants, rejected_count


def _trajectory_comparison_poses_from_camera_poses(
    camera_poses: List[CameraRigPose],
) -> List[TrajectoryComparisonPose]:
    comparison_poses: List[TrajectoryComparisonPose] = []
    for camera_pose in camera_poses:
        comparison_poses.append(
            TrajectoryComparisonPose(
                frame=int(camera_pose.frame),
                x_cm=float(camera_pose.location.x),
                y_cm=float(camera_pose.location.y),
                z_cm=float(camera_pose.location.z),
                yaw_deg=float(camera_pose.rotation.yaw),
                pitch_deg=float(camera_pose.rotation.pitch),
            )
        )
    return comparison_poses


def build_camera_rig(
    world: object,
    character: SpawnedCharacter,
    scene_label: str,
    rng,
    config: EngineConfig,
    excluded_trajectory_keys=None,
    existing_trajectory_pose_sets=None,
    prefer_live_generation: bool = False,
    map_path: str = "",
    map_name: str = "",
) -> SpawnedCameraRig:
    rig_cfg = config.camera_rig
    base_poses = None
    adjacent_baselines_cm = None
    cumulative_offsets_cm = None
    dense_camera_pose_sets = None
    rig_build_errors = []
    selected_focal_length_mm = None
    selected_aperture_fstop = None
    selected_max_aperture_fstop = None
    excluded_trajectory_keys = {
        str(trajectory_key)
        for trajectory_key in (excluded_trajectory_keys or ())
        if str(trajectory_key).strip()
    }
    existing_trajectory_pose_sets = tuple(pose_set for pose_set in (existing_trajectory_pose_sets or ()) if pose_set)
    prefer_live_generation = bool(
        prefer_live_generation
        and existing_trajectory_pose_sets
        and bool(getattr(rig_cfg, "prefer_live_generation_for_additional_spawn_trajectories", True))
    )

    intrinsics_candidates = _iter_camera_intrinsics_candidates(rng, rig_cfg)
    for intrinsics_index, intrinsics in enumerate(intrinsics_candidates, start=1):
        candidate_focal_length_mm, candidate_aperture_fstop, candidate_max_aperture_fstop = intrinsics
        intrinsics_errors = []
        validation_result = None
        banked_trajectory_variants = None
        global_trajectory_variants = None
        live_trajectory_variants = None
        source_order = ("live", "bank", "global") if prefer_live_generation else ("bank", "global", "live")
        if not bool(getattr(rig_cfg, "allow_live_camera_trajectory_generation", True)):
            source_order = tuple(source_name for source_name in source_order if source_name != "live")
        selected_source_name = ""

        for source_name in source_order:
            if source_name == "bank":
                if banked_trajectory_variants is None:
                    banked_trajectory_variants = _load_trajectory_bank_variants(
                        world,
                        character,
                        scene_label,
                        config,
                        candidate_focal_length_mm,
                        excluded_trajectory_keys,
                        existing_trajectory_pose_sets=existing_trajectory_pose_sets,
                        map_name=map_name,
                        map_path=map_path,
                    )
                source_variants = banked_trajectory_variants
            elif source_name == "global":
                if global_trajectory_variants is None:
                    global_trajectory_variants = _load_global_camera_trajectory_variants(
                        world,
                        character,
                        scene_label,
                        rng,
                        config,
                        candidate_focal_length_mm,
                        excluded_trajectory_keys,
                        existing_trajectory_pose_sets=existing_trajectory_pose_sets,
                    )
                source_variants = global_trajectory_variants
            else:
                if live_trajectory_variants is None:
                    try:
                        live_trajectory_variants = _generate_base_camera_trajectories(
                            world,
                            character,
                            scene_label,
                            rng,
                            config,
                            candidate_focal_length_mm,
                        )
                    except Exception as exc:
                        intrinsics_errors.append(f"live generation: {exc}")
                        live_trajectory_variants = []

                    if excluded_trajectory_keys:
                        live_trajectory_variants = [
                            trajectory_variant
                            for trajectory_variant in live_trajectory_variants
                            if str(trajectory_variant.trajectory_key or "").strip() not in excluded_trajectory_keys
                        ]

                    if live_trajectory_variants:
                        live_trajectory_variants, live_similarity_rejection_count = _filter_trajectory_variants_for_spawn_batch(
                            live_trajectory_variants,
                            existing_trajectory_pose_sets,
                            rig_cfg,
                        )
                        if live_similarity_rejection_count:
                            unreal.log(
                                "[DatasetEngine] Skipped "
                                f"{live_similarity_rejection_count} live trajectory candidate(s) for {scene_label} at "
                                f"{candidate_focal_length_mm:.1f}mm because they were too similar to earlier trajectories in the active spawn batch."
                            )
                source_variants = live_trajectory_variants

            if not source_variants:
                if source_name == "live":
                    intrinsics_errors.append("live: no sphere-sampled camera trajectory candidates")
                elif source_name == "global":
                    intrinsics_errors.append("global: no reusable global trajectory candidates")
                else:
                    intrinsics_errors.append("bank: no reusable banked trajectory candidates")
                continue

            validation_result, source_errors = _validate_candidate_trajectory_variants(
                world,
                character,
                scene_label,
                source_variants,
                rng,
                rig_cfg,
                config,
                candidate_focal_length_mm,
                existing_trajectory_pose_sets=existing_trajectory_pose_sets,
            )
            intrinsics_errors.extend([f"{source_name}: {error}" for error in source_errors[-5:]])
            if validation_result is None:
                continue

            selected_source_name = source_name
            if source_name == "live" and _trajectory_bank_enabled(rig_cfg):
                selected_variant = validation_result.selected_variant
                ordered_bank_variants = [selected_variant] + [
                    trajectory_variant
                    for trajectory_variant in live_trajectory_variants
                    if trajectory_variant is not selected_variant
                ]
                _save_trajectory_bank_variants(
                    scene_label,
                    character,
                    rig_cfg,
                    candidate_focal_length_mm,
                    ordered_bank_variants,
                    map_name=map_name,
                    map_path=map_path,
                )
            break

        if validation_result is None:
            rig_build_errors.extend(
                [
                    f"focal={candidate_focal_length_mm:.1f}mm: {error}"
                    for error in intrinsics_errors[-5:]
                ]
            )
            continue

        base_poses = validation_result.base_poses
        adjacent_baselines_cm = validation_result.adjacent_baselines_cm
        cumulative_offsets_cm = validation_result.cumulative_offsets_cm
        dense_camera_pose_sets = validation_result.dense_camera_pose_sets
        selected_focal_length_mm = candidate_focal_length_mm
        selected_aperture_fstop = candidate_aperture_fstop
        selected_max_aperture_fstop = candidate_max_aperture_fstop
        if intrinsics_index > 1:
            unreal.log_warning(
                "[DatasetEngine] Camera rig for "
                f"{scene_label} succeeded after retrying shorter focal length "
                f"{candidate_focal_length_mm:.1f}mm."
            )
        if prefer_live_generation and selected_source_name == "bank":
            unreal.log_warning(
                "[DatasetEngine] Camera rig for "
                f"{scene_label} fell back to a banked trajectory at {candidate_focal_length_mm:.1f}mm "
                "after live candidates were exhausted, filtered, or failed validation."
            )
        else:
            unreal.log(
                "[DatasetEngine] Camera rig for "
                f"{scene_label} selected a {validation_result.selected_variant.source} trajectory at "
                f"{candidate_focal_length_mm:.1f}mm."
            )
        if validation_result.selected_variant.source == "bank" and not prefer_live_generation:
            unreal.log(
                "[DatasetEngine] Camera rig for "
                f"{scene_label} reused a banked trajectory at {candidate_focal_length_mm:.1f}mm."
            )
        break

    if base_poses is None:
        raise RuntimeError(
            "[DatasetEngine] Failed to generate a valid dense camera trajectory "
            f"for {scene_label} after {len(intrinsics_candidates)} focal-length candidate(s). "
            f"Last errors: {rig_build_errors[-5:]}"
        )

    cameras: List[object] = []
    camera_names: List[str] = []
    poses_by_camera = {}

    try:
        for camera_index in range(rig_cfg.camera_count):
            camera_name = f"{scene_label}_Cam_{camera_index:02d}"
            camera_names.append(camera_name)
            camera_poses = dense_camera_pose_sets[camera_index]
            poses_by_camera[camera_name] = camera_poses

            camera_actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
                unreal.CineCameraActor.static_class(),
                camera_poses[0].location,
                camera_poses[0].rotation,
            )
            camera_actor.set_actor_label(camera_name)
            _configure_cine_camera(
                camera_actor,
                rig_cfg,
                selected_focal_length_mm,
                selected_aperture_fstop,
            )
            cameras.append(camera_actor)
    except Exception:
        for camera_actor in cameras:
            try:
                unreal.EditorLevelLibrary.destroy_actor(camera_actor)
            except Exception:
                pass
        raise

    return SpawnedCameraRig(
        cameras=cameras,
        camera_names=camera_names,
        adjacent_baselines_cm=adjacent_baselines_cm,
        cumulative_offsets_cm=cumulative_offsets_cm,
        focal_length_mm=selected_focal_length_mm,
        aperture_fstop=selected_aperture_fstop,
        max_aperture_fstop=selected_max_aperture_fstop,
        sensor_width_mm=rig_cfg.sensor_width_mm,
        sensor_height_mm=rig_cfg.sensor_height_mm,
        base_poses=base_poses,
        poses_by_camera=poses_by_camera,
        trajectory_comparison_poses=_trajectory_comparison_poses_from_camera_poses(base_poses),
        spawn_key=_trajectory_bank_spawn_key(character, rig_cfg),
        trajectory_key=validation_result.selected_variant.trajectory_key
        or _trajectory_key_from_rank(validation_result.selected_variant.rank),
        trajectory_source=validation_result.selected_variant.source,
    )


def _collect_seed_locations(config: EngineConfig) -> List[object]:
    actor_subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    preferred_actor_classes = {
        "PlayerStart",
        "TargetPoint",
        "NavMeshBoundsVolume",
    }
    fallback_excluded_actor_classes = {
        "WorldSettings",
        "DefaultPhysicsVolume",
        "Brush",
        "AbstractNavData",
        "NavMeshBoundsVolume",
        "LandscapeGizmoActiveActor",
        "LandscapeGizmoActor",
    }

    preferred_locations = []
    fallback_locations = []
    for actor in actor_subsystem.get_all_level_actors():
        try:
            class_name = actor.get_class().get_name()
            actor_location = actor.get_actor_location()
        except Exception:
            continue

        if not _is_reasonable_seed_location(actor_location):
            continue

        if class_name in preferred_actor_classes:
            preferred_locations.append(actor_location)
            continue

        if class_name in fallback_excluded_actor_classes:
            continue

        fallback_locations.append(actor_location)

    raw_seed_locations = list(preferred_locations) + list(fallback_locations)
    config._central_spawn_xy_bounds = _resolve_central_spawn_xy_bounds(raw_seed_locations, config)

    seed_locations = _dedupe_seed_locations(preferred_locations)
    fallback_seed_budget = max(0, 96 - len(seed_locations))
    if fallback_seed_budget > 0 and fallback_locations:
        seed_locations.extend(_dedupe_seed_locations(fallback_locations, max_count=fallback_seed_budget))

    seed_locations.extend(_derive_bbox_seed_locations(seed_locations, config))
    seed_locations = _dedupe_seed_locations(seed_locations, max_count=128)

    if getattr(config, "_central_spawn_xy_bounds", None):
        seed_locations = [
            location
            for location in seed_locations
            if _point_is_inside_central_spawn_area(location, config)
        ]

    if not seed_locations:
        seed_locations.append(unreal.Vector(0.0, 0.0, 0.0))

    return seed_locations


def _spawn_search_radius_for_attempt(config: EngineConfig, attempt_index: int) -> float:
    base_radius_cm = float(config.spawn.nav_search_radius_cm)
    if attempt_index < 12:
        return base_radius_cm
    if attempt_index < 24:
        return base_radius_cm * 1.75
    if attempt_index < 40:
        return base_radius_cm * 2.5
    return base_radius_cm * 3.5


def _sample_candidate_near_origin(origin, rng, search_radius_cm: float):
    angle = rng.uniform(0.0, math.tau)
    radius = rng.uniform(150.0, max(150.0, search_radius_cm))
    return unreal.Vector(
        origin.x + (math.cos(angle) * radius),
        origin.y + (math.sin(angle) * radius),
        origin.z,
    )


def _is_reasonable_seed_location(location) -> bool:
    try:
        return all(math.isfinite(float(value)) for value in (location.x, location.y, location.z))
    except Exception:
        return False


def _dedupe_seed_locations(locations, max_count: Optional[int] = None) -> List[object]:
    deduped_locations = []
    seen_bins = set()

    for location in locations:
        key = (
            int(round(float(location.x) / 200.0)),
            int(round(float(location.y) / 200.0)),
            int(round(float(location.z) / 200.0)),
        )
        if key in seen_bins:
            continue
        seen_bins.add(key)
        deduped_locations.append(location)
        if max_count is not None and len(deduped_locations) >= max_count:
            break

    return deduped_locations


def _derive_bbox_seed_locations(locations, config: EngineConfig) -> List[object]:
    if not locations:
        return []

    xs = [float(location.x) for location in locations]
    ys = [float(location.y) for location in locations]
    zs = [float(location.z) for location in locations]
    center_z = _quantile(zs, float(getattr(config.spawn, "seed_bbox_z_quantile", 0.25)))
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5
    inset_ratio = min(max(float(config.spawn.seed_bbox_inset_ratio), 0.0), 0.45)
    min_inset_cm = max(0.0, float(config.spawn.seed_bbox_min_inset_cm))
    min_x_inset, max_x_inset = _inset_bounds(min_x, max_x, inset_ratio, min_inset_cm)
    min_y_inset, max_y_inset = _inset_bounds(min_y, max_y, inset_ratio, min_inset_cm)
    seed_locations = [
        unreal.Vector(center_x, center_y, center_z),
        unreal.Vector(min_x_inset, min_y_inset, center_z),
        unreal.Vector(min_x_inset, max_y_inset, center_z),
        unreal.Vector(max_x_inset, min_y_inset, center_z),
        unreal.Vector(max_x_inset, max_y_inset, center_z),
    ]

    grid_divisions = max(0, int(getattr(config.spawn, "seed_bbox_grid_divisions", 5)))
    if grid_divisions >= 2:
        for grid_y_index in range(grid_divisions):
            alpha_y = float(grid_y_index) / float(grid_divisions - 1)
            y_value = _lerp_float(min_y_inset, max_y_inset, alpha_y)
            for grid_x_index in range(grid_divisions):
                alpha_x = float(grid_x_index) / float(grid_divisions - 1)
                x_value = _lerp_float(min_x_inset, max_x_inset, alpha_x)
                seed_locations.append(unreal.Vector(x_value, y_value, center_z))

    return seed_locations


def _inset_bounds(min_value: float, max_value: float, inset_ratio: float, min_inset_cm: float):
    span = max(0.0, float(max_value) - float(min_value))
    if span <= 0.0:
        return float(min_value), float(max_value)

    inset_cm = min(max(span * inset_ratio, min_inset_cm), span * 0.4)
    return float(min_value) + inset_cm, float(max_value) - inset_cm


def _quantile(values: List[float], fraction: float) -> float:
    if not values:
        return 0.0

    clamped_fraction = min(max(float(fraction), 0.0), 1.0)
    sorted_values = sorted(float(value) for value in values)
    if len(sorted_values) == 1:
        return sorted_values[0]

    position = clamped_fraction * float(len(sorted_values) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return sorted_values[lower_index]
    alpha = position - float(lower_index)
    return _lerp_float(sorted_values[lower_index], sorted_values[upper_index], alpha)


def _lerp_float(start_value: float, end_value: float, alpha: float) -> float:
    return float(start_value) + ((float(end_value) - float(start_value)) * float(alpha))


def _has_spawn_edge_clearance(world, grounded, trace_channel, ignore_actors, config: EngineConfig) -> bool:
    probe_radius_cm = max(0.0, float(config.spawn.edge_rejection_radius_cm))
    sample_count = max(0, int(config.spawn.edge_rejection_sample_count))
    max_drop_cm = max(0.0, float(config.spawn.edge_rejection_max_drop_cm))
    if probe_radius_cm <= 0.0 or sample_count <= 0:
        return True

    center_ground_z = float(grounded.z) - float(config.spawn.character_ground_offset_cm)

    for sample_index in range(sample_count):
        angle = (math.tau * float(sample_index)) / float(sample_count)
        probe_candidate = unreal.Vector(
            grounded.x + (math.cos(angle) * probe_radius_cm),
            grounded.y + (math.sin(angle) * probe_radius_cm),
            grounded.z,
        )
        probe_ground = _project_point_to_ground(world, probe_candidate, trace_channel, ignore_actors, config)
        if probe_ground is None:
            return False

        probe_ground_z = float(probe_ground.z) - float(config.spawn.character_ground_offset_cm)
        if probe_ground_z < (center_ground_z - max_drop_cm):
            return False

    return True


def _has_spawn_support_patch(world, grounded, ignore_actors, config: EngineConfig) -> bool:
    if not bool(getattr(config.spawn, "require_flat_support_patch", True)):
        return True

    probe_radius_cm = max(4.0, float(getattr(config.spawn, "support_patch_probe_radius_cm", 18.0)))
    probe_offsets = (
        (0.0, 0.0),
        (probe_radius_cm, 0.0),
        (-probe_radius_cm, 0.0),
        (0.0, probe_radius_cm),
        (0.0, -probe_radius_cm),
    )
    trace_channel = _visibility_trace_channel()
    hit_heights_z = []
    center_hit = False

    for offset_x, offset_y in probe_offsets:
        probe_candidate = unreal.Vector(
            float(grounded.x) + float(offset_x),
            float(grounded.y) + float(offset_y),
            float(grounded.z),
        )
        probe_ground = _project_point_to_ground(
            world,
            probe_candidate,
            trace_channel,
            ignore_actors,
            config,
            min_normal_z=float(getattr(config.spawn, "support_ground_normal_z", config.spawn.min_ground_normal_z)),
        )
        if probe_ground is None:
            continue
        if abs(float(offset_x)) <= 1e-3 and abs(float(offset_y)) <= 1e-3:
            center_hit = True
        hit_heights_z.append(float(probe_ground.z))

    if bool(getattr(config.spawn, "support_patch_require_center_hit", True)) and not center_hit:
        return False

    required_hit_count = max(1, int(getattr(config.spawn, "support_patch_required_hit_count", 3)))
    if len(hit_heights_z) < required_hit_count:
        return False

    max_height_delta_cm = max(0.0, float(getattr(config.spawn, "support_patch_max_height_delta_cm", 8.0)))
    support_height_delta_cm = max(hit_heights_z) - min(hit_heights_z)
    if support_height_delta_cm > max_height_delta_cm:
        return False

    return True


def _grounded_location_from_hit(ground_hit, config: EngineConfig, min_normal_z: Optional[float] = None):
    if not _is_blocking_hit(ground_hit):
        return None

    impact_normal = _hit_result_vector(ground_hit, "impact_normal", "normal")
    required_ground_normal_z = float(
        config.spawn.min_ground_normal_z if min_normal_z is None else min_normal_z
    )
    if impact_normal.z < required_ground_normal_z:
        return None

    impact_point = _hit_result_vector(ground_hit, "impact_point", "location")
    return unreal.Vector(
        impact_point.x,
        impact_point.y,
        impact_point.z + config.spawn.character_ground_offset_cm,
    )


def _prefer_ground_hit_nearest_candidate_z(config: EngineConfig) -> bool:
    return bool(getattr(config.spawn, "prefer_ground_hit_nearest_candidate_z", True))


def _trace_hits_as_list(trace_result) -> List[object]:
    if trace_result is None:
        return []
    if isinstance(trace_result, (tuple, list)):
        if len(trace_result) == 2 and isinstance(trace_result[0], bool):
            if not bool(trace_result[0]):
                return []
            return _trace_hits_as_list(trace_result[1])
        return list(trace_result)
    return [trace_result]


def _select_ground_hit_nearest_candidate_z(
    candidate,
    trace_result,
    ignore_actors,
    config: EngineConfig,
    min_normal_z: Optional[float] = None,
):
    required_ground_normal_z = float(
        config.spawn.min_ground_normal_z if min_normal_z is None else min_normal_z
    )
    above_tolerance_cm = max(
        0.0,
        float(getattr(config.spawn, "ground_hit_above_candidate_tolerance_cm", 150.0)),
    )
    candidate_z = float(candidate.z)
    valid_hits = []

    for hit_result in _trace_hits_as_list(trace_result):
        if not _is_blocking_hit(hit_result):
            continue
        hit_actor = _hit_result_value(hit_result, "actor", "hit_actor", "HitActor", default=None)
        if _hit_actor_is_ignored(hit_actor, ignore_actors):
            continue
        impact_normal = _hit_result_value(hit_result, "impact_normal", "normal", default=None)
        impact_point = _hit_result_value(hit_result, "impact_point", "location", default=None)
        if impact_normal is None or impact_point is None:
            continue
        if float(impact_normal.z) < required_ground_normal_z:
            continue

        impact_z = float(impact_point.z)
        above_candidate = impact_z > candidate_z + above_tolerance_cm
        valid_hits.append(
            (
                1 if above_candidate else 0,
                abs(impact_z - candidate_z),
                -impact_z,
                hit_result,
            )
        )

    if not valid_hits:
        return None

    valid_hits.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return valid_hits[0][3]


def _grounded_location_from_best_trace_hits(
    candidate,
    trace_result,
    ignore_actors,
    config: EngineConfig,
    min_normal_z: Optional[float] = None,
):
    best_hit = _select_ground_hit_nearest_candidate_z(
        candidate,
        trace_result,
        ignore_actors,
        config,
        min_normal_z,
    )
    if best_hit is None:
        return None
    return _grounded_location_from_hit(best_hit, config, min_normal_z)


def _project_point_to_ground(world, candidate, trace_channel, ignore_actors, config: EngineConfig, min_normal_z: Optional[float] = None):
    def _trace_ground_hit(start, end):
        return unreal.SystemLibrary.line_trace_single(
            world,
            start,
            end,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    multi_trace = getattr(unreal.SystemLibrary, "line_trace_multi", None)

    def _trace_ground_hits(start, end):
        if multi_trace is None:
            return None
        return multi_trace(
            world,
            start,
            end,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    start = candidate + unreal.Vector(0.0, 0.0, config.spawn.ground_trace_start_height_cm)
    end = candidate - unreal.Vector(0.0, 0.0, config.spawn.ground_trace_end_depth_cm)
    if _prefer_ground_hit_nearest_candidate_z(config):
        grounded = _grounded_location_from_best_trace_hits(
            candidate,
            _trace_ground_hits(start, end),
            ignore_actors,
            config,
            min_normal_z,
        )
        if grounded is not None:
            return grounded

    ground_hit = _trace_ground_hit(start, end)
    if not _is_blocking_hit(ground_hit):
        candidate_abs_z = abs(float(candidate.z))
        world_span_cm = max(
            candidate_abs_z + float(config.spawn.ground_trace_start_height_cm) + float(config.spawn.ground_trace_end_depth_cm),
            20000.0,
        )
        wide_start = unreal.Vector(float(candidate.x), float(candidate.y), float(world_span_cm))
        wide_end = unreal.Vector(float(candidate.x), float(candidate.y), -float(world_span_cm))
        if _prefer_ground_hit_nearest_candidate_z(config):
            grounded = _grounded_location_from_best_trace_hits(
                candidate,
                _trace_ground_hits(wide_start, wide_end),
                ignore_actors,
                config,
                min_normal_z,
            )
            if grounded is not None:
                return grounded
        ground_hit = _trace_ground_hit(wide_start, wide_end)
    return _grounded_location_from_hit(ground_hit, config, min_normal_z)


def _project_point_to_ground_for_objects(world, candidate, object_types, ignore_actors, config: EngineConfig, min_normal_z: Optional[float] = None):
    trace_for_objects = getattr(unreal.SystemLibrary, "line_trace_single_for_objects", None)
    if trace_for_objects is None:
        return None

    def _trace_ground_hit(start, end):
        return trace_for_objects(
            world,
            start,
            end,
            object_types,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    trace_multi_for_objects = getattr(unreal.SystemLibrary, "line_trace_multi_for_objects", None)

    def _trace_ground_hits(start, end):
        if trace_multi_for_objects is None:
            return None
        return trace_multi_for_objects(
            world,
            start,
            end,
            object_types,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )

    start = candidate + unreal.Vector(0.0, 0.0, config.spawn.ground_trace_start_height_cm)
    end = candidate - unreal.Vector(0.0, 0.0, config.spawn.ground_trace_end_depth_cm)
    if _prefer_ground_hit_nearest_candidate_z(config):
        grounded = _grounded_location_from_best_trace_hits(
            candidate,
            _trace_ground_hits(start, end),
            ignore_actors,
            config,
            min_normal_z,
        )
        if grounded is not None:
            return grounded

    ground_hit = _trace_ground_hit(start, end)
    if not _is_blocking_hit(ground_hit):
        candidate_abs_z = abs(float(candidate.z))
        world_span_cm = max(
            candidate_abs_z + float(config.spawn.ground_trace_start_height_cm) + float(config.spawn.ground_trace_end_depth_cm),
            20000.0,
        )
        wide_start = unreal.Vector(float(candidate.x), float(candidate.y), float(world_span_cm))
        wide_end = unreal.Vector(float(candidate.x), float(candidate.y), -float(world_span_cm))
        if _prefer_ground_hit_nearest_candidate_z(config):
            grounded = _grounded_location_from_best_trace_hits(
                candidate,
                _trace_ground_hits(wide_start, wide_end),
                ignore_actors,
                config,
                min_normal_z,
            )
            if grounded is not None:
                return grounded
        ground_hit = _trace_ground_hit(wide_start, wide_end)
    return _grounded_location_from_hit(ground_hit, config, min_normal_z)


def _choose_camera_intrinsics(rng, rig_cfg) -> tuple:
    focal_length_min_mm = float(getattr(rig_cfg, "focal_length_min_mm", rig_cfg.focal_length_mm))
    focal_length_max_mm = float(getattr(rig_cfg, "focal_length_max_mm", rig_cfg.focal_length_mm))
    if focal_length_max_mm < focal_length_min_mm:
        focal_length_min_mm, focal_length_max_mm = focal_length_max_mm, focal_length_min_mm

    focal_length_mm = round(rng.uniform(focal_length_min_mm, focal_length_max_mm), 1)
    return _choose_camera_intrinsics_for_focal_length(rng, rig_cfg, focal_length_mm)


def _choose_camera_intrinsics_for_focal_length(rng, rig_cfg, focal_length_mm: float) -> tuple:
    focal_length_min_mm = float(getattr(rig_cfg, "focal_length_min_mm", rig_cfg.focal_length_mm))
    focal_length_max_mm = float(getattr(rig_cfg, "focal_length_max_mm", rig_cfg.focal_length_mm))
    if focal_length_max_mm < focal_length_min_mm:
        focal_length_min_mm, focal_length_max_mm = focal_length_max_mm, focal_length_min_mm

    focal_length_mm = round(
        max(focal_length_min_mm, min(float(focal_length_mm), focal_length_max_mm)),
        1,
    )
    exact_max_aperture_fstop = _interpolate_max_aperture_fstop(focal_length_mm, rig_cfg)
    max_aperture_fstop = round(exact_max_aperture_fstop, 1)
    aperture_fstop_max = max(exact_max_aperture_fstop, float(getattr(rig_cfg, "aperture_fstop_max", 22.0)))

    if getattr(rig_cfg, "use_standard_aperture_fstops", True):
        standard_fstops = [
            float(value)
            for value in tuple(getattr(rig_cfg, "standard_aperture_fstops", ()) or ())
            if exact_max_aperture_fstop <= float(value) <= aperture_fstop_max
        ]
        aperture_fstop = rng.choice(standard_fstops) if standard_fstops else exact_max_aperture_fstop
    else:
        log_min = math.log2(exact_max_aperture_fstop)
        log_max = math.log2(aperture_fstop_max)
        aperture_fstop = round(2 ** rng.uniform(log_min, log_max), 1)

    return float(focal_length_mm), float(aperture_fstop), float(max_aperture_fstop)


def _iter_camera_intrinsics_candidates(rng, rig_cfg) -> List[tuple]:
    primary_intrinsics = _choose_camera_intrinsics(rng, rig_cfg)
    candidate_intrinsics = [primary_intrinsics]
    seen_focal_lengths = {round(float(primary_intrinsics[0]), 1)}

    focal_length_min_mm = float(getattr(rig_cfg, "focal_length_min_mm", rig_cfg.focal_length_mm))
    focal_length_max_mm = float(getattr(rig_cfg, "focal_length_max_mm", rig_cfg.focal_length_mm))
    if focal_length_max_mm < focal_length_min_mm:
        focal_length_min_mm, focal_length_max_mm = focal_length_max_mm, focal_length_min_mm

    fallback_focal_lengths = []
    for focal_length_mm in (
        focal_length_min_mm,
        min(18.0, focal_length_max_mm),
        min(20.0, focal_length_max_mm),
        min(24.0, focal_length_max_mm),
        min(float(getattr(rig_cfg, "focal_length_mm", 24.0)), focal_length_max_mm),
    ):
        focal_length_mm = round(
            max(focal_length_min_mm, min(float(focal_length_mm), focal_length_max_mm)),
            1,
        )
        if focal_length_mm in seen_focal_lengths:
            continue
        seen_focal_lengths.add(focal_length_mm)
        fallback_focal_lengths.append(focal_length_mm)

    for focal_length_mm in sorted(fallback_focal_lengths):
        candidate_intrinsics.append(
            _choose_camera_intrinsics_for_focal_length(rng, rig_cfg, focal_length_mm)
        )

    return candidate_intrinsics


def _interpolate_max_aperture_fstop(focal_length_mm: float, rig_cfg) -> float:
    lens_specs = sorted(
        (float(focal_length), float(max_aperture))
        for focal_length, max_aperture in tuple(getattr(rig_cfg, "max_aperture_by_focal_length", ()) or ())
    )
    if not lens_specs:
        return float(getattr(rig_cfg, "aperture_fstop", 2.8))

    if focal_length_mm <= lens_specs[0][0]:
        return lens_specs[0][1]
    if focal_length_mm >= lens_specs[-1][0]:
        return lens_specs[-1][1]

    for index in range(len(lens_specs) - 1):
        start_focal_length, start_max_aperture = lens_specs[index]
        end_focal_length, end_max_aperture = lens_specs[index + 1]
        if start_focal_length <= focal_length_mm <= end_focal_length:
            alpha = (focal_length_mm - start_focal_length) / (end_focal_length - start_focal_length)
            return start_max_aperture + ((end_max_aperture - start_max_aperture) * alpha)

    return lens_specs[0][1]


def _configure_cine_camera(camera_actor, rig_cfg, focal_length_mm: float, aperture_fstop: float) -> None:
    camera_component = camera_actor.get_cine_camera_component()
    camera_component.set_editor_property("current_focal_length", float(focal_length_mm))
    try:
        camera_component.set_editor_property("current_aperture", float(aperture_fstop))
    except Exception:
        pass

    filmback = camera_component.get_editor_property("filmback")
    filmback.sensor_width = rig_cfg.sensor_width_mm
    filmback.sensor_height = rig_cfg.sensor_height_mm
    camera_component.set_editor_property("filmback", filmback)


def _compute_focus_point(actor: object) -> object:
    bounds_origin, bounds_extent = actor.get_actor_bounds(False)
    return unreal.Vector(
        bounds_origin.x,
        bounds_origin.y,
        bounds_origin.z + (bounds_extent.z * 0.55),
    )


def _compute_camera_sampling_center(actor: object, rig_cfg) -> object:
    if not bool(getattr(rig_cfg, "use_character_bounds_center_for_camera_sampling", True)):
        return actor.get_actor_location()

    bounds_origin, _bounds_extent = actor.get_actor_bounds(False)
    return unreal.Vector(
        bounds_origin.x,
        bounds_origin.y,
        bounds_origin.z,
    )


def _bias_focus_point_for_subject_screen_placement(
    focus_point,
    camera_location,
    focal_length_mm: float,
    rig_cfg,
):
    horizontal_bias_ratio = max(
        -0.45,
        min(0.45, float(getattr(rig_cfg, "subject_horizontal_screen_bias_ratio", 0.0))),
    )
    focal_length_mm = max(1e-4, float(focal_length_mm))
    if abs(horizontal_bias_ratio) <= 1e-4:
        return focus_point

    unbiased_rotation = unreal.MathLibrary.find_look_at_rotation(camera_location, focus_point)
    right_vector = unbiased_rotation.get_right_vector()
    subject_distance_cm = max(
        1.0,
        float(unreal.MathLibrary.vector_distance(camera_location, focus_point)),
    )
    sensor_half_width_mm = max(float(getattr(rig_cfg, "sensor_width_mm", 23.76)) * 0.5, 1e-4)
    desired_subject_offset_mm = horizontal_bias_ratio * sensor_half_width_mm
    focus_shift_cm = subject_distance_cm * (desired_subject_offset_mm / focal_length_mm)

    return unreal.Vector(
        float(focus_point.x) - (float(right_vector.x) * focus_shift_cm),
        float(focus_point.y) - (float(right_vector.y) * focus_shift_cm),
        float(focus_point.z) - (float(right_vector.z) * focus_shift_cm),
    )


def _sample_adjacent_baselines_cm(rng, rig_cfg) -> List[float]:
    baselines = []
    distribution_mode = str(getattr(rig_cfg, "baseline_distribution_mode", "gaussian") or "gaussian").strip().lower()
    distribution_mode = distribution_mode.replace("-", "_")
    uniform_min_cm = float(getattr(rig_cfg, "baseline_uniform_min_cm", 1.0))
    uniform_max_cm = float(getattr(rig_cfg, "baseline_uniform_max_cm", 150.0))
    if uniform_min_cm > uniform_max_cm:
        uniform_min_cm, uniform_max_cm = uniform_max_cm, uniform_min_cm
    if distribution_mode == "pairwise_uniform":
        return _sample_pairwise_uniform_adjacent_baselines_cm(rng, rig_cfg)
    for _ in range(rig_cfg.camera_count - 1):
        if distribution_mode == "uniform":
            baseline_cm = rng.uniform(uniform_min_cm, uniform_max_cm)
        else:
            # Unreal units are centimeters, so the IPD-style baseline statistics can be used directly.
            # Each adjacent camera spacing is sampled independently from N(6.38 cm, 0.5 cm) and then
            # clamped to a plausible interval so one pathological draw cannot collapse or explode the rig.
            baseline_cm = rng.gauss(rig_cfg.baseline_mean_cm, rig_cfg.baseline_std_cm)
            baseline_cm = max(rig_cfg.baseline_min_cm, min(rig_cfg.baseline_max_cm, baseline_cm))
        baselines.append(baseline_cm)
    return baselines


def _pairwise_uniform_mode_enabled(rig_cfg) -> bool:
    distribution_mode = str(
        getattr(rig_cfg, "baseline_distribution_mode", "gaussian") or "gaussian"
    ).strip().lower().replace("-", "_")
    return distribution_mode == "pairwise_uniform"


def _pairwise_uniform_parameters(rig_cfg) -> dict:
    min_cm = float(getattr(rig_cfg, "pairwise_uniform_min_cm", 10.0))
    max_cm = float(getattr(rig_cfg, "pairwise_uniform_max_cm", 200.0))
    if min_cm > max_cm:
        min_cm, max_cm = max_cm, min_cm
    bin_size_cm = max(1e-3, float(getattr(rig_cfg, "pairwise_uniform_bin_size_cm", 10.0)))
    min_adjacent_gap_cm = max(
        1e-3,
        float(getattr(rig_cfg, "pairwise_uniform_min_adjacent_gap_cm", 10.0)),
    )
    max_total_span_cm = float(getattr(rig_cfg, "pairwise_uniform_max_total_span_cm", max_cm))
    max_total_span_cm = max(min(max_total_span_cm, max_cm), min_cm)
    candidate_count = max(1, int(getattr(rig_cfg, "pairwise_uniform_candidate_count", 96)))
    camera_count = max(2, int(getattr(rig_cfg, "camera_count", 6)))
    bin_count = max(1, int(math.ceil((max_cm - min_cm) / bin_size_cm)))
    return {
        "min_cm": min_cm,
        "max_cm": max_cm,
        "bin_size_cm": bin_size_cm,
        "bin_count": bin_count,
        "min_adjacent_gap_cm": min_adjacent_gap_cm,
        "max_total_span_cm": max_total_span_cm,
        "candidate_count": candidate_count,
        "camera_count": camera_count,
    }


def _pairwise_uniform_histogram_path(rig_cfg) -> str:
    return str(getattr(rig_cfg, "pairwise_uniform_histogram_path", "") or "").strip()


def _pairwise_uniform_empty_counts(params: dict) -> List[int]:
    return [0 for _ in range(int(params["bin_count"]))]


def _load_pairwise_uniform_histogram(rig_cfg) -> dict:
    params = _pairwise_uniform_parameters(rig_cfg)
    histogram_path = _pairwise_uniform_histogram_path(rig_cfg)
    histogram = {
        "version": 1,
        "min_cm": float(params["min_cm"]),
        "max_cm": float(params["max_cm"]),
        "bin_size_cm": float(params["bin_size_cm"]),
        "counts": _pairwise_uniform_empty_counts(params),
        "accepted_scene_count": 0,
        "total_pair_count": 0,
        "last_scenes": [],
    }
    if not histogram_path or not os.path.isfile(histogram_path):
        return histogram

    try:
        with open(histogram_path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    except Exception:
        return histogram
    if not isinstance(loaded, dict):
        return histogram

    counts = list(loaded.get("counts") or [])
    bin_count = int(params["bin_count"])
    normalized_counts = []
    for index in range(bin_count):
        try:
            normalized_counts.append(max(0, int(counts[index])))
        except Exception:
            normalized_counts.append(0)
    histogram.update(
        {
            "counts": normalized_counts,
            "accepted_scene_count": max(0, int(loaded.get("accepted_scene_count", 0) or 0)),
            "total_pair_count": max(0, int(loaded.get("total_pair_count", sum(normalized_counts)) or 0)),
            "last_scenes": list(loaded.get("last_scenes") or [])[-50:],
        }
    )
    return histogram


def _write_pairwise_uniform_histogram(rig_cfg, histogram: dict) -> None:
    histogram_path = _pairwise_uniform_histogram_path(rig_cfg)
    if not histogram_path:
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(histogram_path)), exist_ok=True)
        temporary_path = f"{histogram_path}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(histogram, handle, indent=2)
        os.replace(temporary_path, histogram_path)
    except Exception as exc:
        unreal.log_warning(
            "[DatasetEngine] Failed to write pairwise-uniform baseline histogram "
            f"{histogram_path}: {exc}"
        )


def _pairwise_baselines_from_offsets(offsets_cm: List[float]) -> List[float]:
    baselines = []
    for left_index in range(len(offsets_cm) - 1):
        for right_index in range(left_index + 1, len(offsets_cm)):
            baselines.append(abs(float(offsets_cm[right_index]) - float(offsets_cm[left_index])))
    return baselines


def _pairwise_uniform_bin_index(baseline_cm: float, params: dict) -> Optional[int]:
    min_cm = float(params["min_cm"])
    max_cm = float(params["max_cm"])
    if baseline_cm < min_cm or baseline_cm > max_cm:
        return None
    if abs(baseline_cm - max_cm) <= 1e-6:
        return int(params["bin_count"]) - 1
    index = int(math.floor((baseline_cm - min_cm) / float(params["bin_size_cm"])))
    if 0 <= index < int(params["bin_count"]):
        return index
    return None


def _random_pairwise_uniform_candidate(rng, params: dict) -> Optional[List[float]]:
    camera_count = int(params["camera_count"])
    gap_count = camera_count - 1
    min_pairwise_cm = float(params["min_cm"])
    max_pairwise_cm = float(params["max_cm"])
    min_adjacent_gap_cm = float(params["min_adjacent_gap_cm"])
    max_total_span_cm = min(float(params["max_total_span_cm"]), max_pairwise_cm)
    minimum_total_span_cm = max(gap_count * min_adjacent_gap_cm, min_pairwise_cm)
    if minimum_total_span_cm > max_total_span_cm:
        return None

    total_span_cm = rng.uniform(minimum_total_span_cm, max_total_span_cm)
    remaining_span_cm = max(0.0, total_span_cm - (gap_count * min_adjacent_gap_cm))
    weights = [max(1e-6, rng.random()) for _ in range(gap_count)]
    weight_sum = sum(weights) or 1.0
    gaps = [
        min_adjacent_gap_cm + (remaining_span_cm * weight / weight_sum)
        for weight in weights
    ]

    offsets = [0.0]
    for gap_cm in gaps:
        offsets.append(offsets[-1] + float(gap_cm))
    pairwise_baselines = _pairwise_baselines_from_offsets(offsets)
    if not pairwise_baselines:
        return None
    if min(pairwise_baselines) < min_pairwise_cm - 1e-6:
        return None
    if max(pairwise_baselines) > max_pairwise_cm + 1e-6:
        return None
    return gaps


def _score_pairwise_uniform_candidate(gaps: List[float], histogram: dict, params: dict) -> float:
    offsets = [0.0]
    for gap_cm in gaps:
        offsets.append(offsets[-1] + float(gap_cm))
    pairwise_baselines = _pairwise_baselines_from_offsets(offsets)
    counts = [int(value) for value in histogram.get("counts") or _pairwise_uniform_empty_counts(params)]
    candidate_pair_count = len(pairwise_baselines)
    desired_after = (sum(counts) + candidate_pair_count) / max(1, int(params["bin_count"]))
    score = 0.0
    local_counts = list(counts)
    for baseline_cm in pairwise_baselines:
        bin_index = _pairwise_uniform_bin_index(float(baseline_cm), params)
        if bin_index is None:
            score -= 1000000.0
            continue
        deficit = desired_after - float(local_counts[bin_index])
        if deficit >= 0.0:
            score += deficit + 1.0
        else:
            score += deficit * 0.35
        local_counts[bin_index] += 1

    # Keep the rig usable in tight indoor spaces by mildly preferring shorter
    # total spans when two candidates are otherwise similarly helpful.
    score -= 0.001 * sum(float(gap_cm) for gap_cm in gaps)
    return score


def _sample_pairwise_uniform_adjacent_baselines_cm(rng, rig_cfg) -> List[float]:
    params = _pairwise_uniform_parameters(rig_cfg)
    histogram = _load_pairwise_uniform_histogram(rig_cfg)
    best_gaps = None
    best_score = None
    attempts = max(int(params["candidate_count"]) * 4, int(params["candidate_count"]))

    for _ in range(attempts):
        gaps = _random_pairwise_uniform_candidate(rng, params)
        if gaps is None:
            continue
        score = _score_pairwise_uniform_candidate(gaps, histogram, params)
        if best_score is None or score > best_score:
            best_gaps = gaps
            best_score = score

    if best_gaps is not None:
        return [float(value) for value in best_gaps]

    # Conservative fallback for impossible parameter combinations. This keeps
    # the run alive while making the misconfiguration obvious in the logs.
    fallback_gap_cm = max(float(params["min_cm"]), float(params["min_adjacent_gap_cm"]))
    unreal.log_warning(
        "[DatasetEngine] Unable to sample a valid pairwise_uniform baseline candidate; "
        f"falling back to equal adjacent gaps of {fallback_gap_cm:.2f} cm."
    )
    return [fallback_gap_cm for _ in range(int(params["camera_count"]) - 1)]


def record_pairwise_uniform_baseline_usage(
    camera_rig: Optional[SpawnedCameraRig],
    rig_cfg,
    *,
    scene_label: str = "",
    scene_index: Optional[int] = None,
    output_directory: str = "",
) -> None:
    if camera_rig is None or not _pairwise_uniform_mode_enabled(rig_cfg):
        return

    offsets = [float(value) for value in (getattr(camera_rig, "cumulative_offsets_cm", None) or [])]
    if len(offsets) < 2:
        return
    pairwise_baselines = _pairwise_baselines_from_offsets(offsets)
    if not pairwise_baselines:
        return

    params = _pairwise_uniform_parameters(rig_cfg)
    histogram = _load_pairwise_uniform_histogram(rig_cfg)
    counts = list(histogram.get("counts") or _pairwise_uniform_empty_counts(params))
    bin_hits = []
    for baseline_cm in pairwise_baselines:
        bin_index = _pairwise_uniform_bin_index(float(baseline_cm), params)
        if bin_index is None:
            continue
        counts[bin_index] = int(counts[bin_index]) + 1
        bin_hits.append(bin_index)

    histogram.update(
        {
            "version": 1,
            "min_cm": float(params["min_cm"]),
            "max_cm": float(params["max_cm"]),
            "bin_size_cm": float(params["bin_size_cm"]),
            "camera_count": int(params["camera_count"]),
            "counts": counts,
            "accepted_scene_count": int(histogram.get("accepted_scene_count", 0) or 0) + 1,
            "total_pair_count": int(histogram.get("total_pair_count", 0) or 0) + len(bin_hits),
            "updated_at_unix": time.time(),
            "last_scenes": (
                list(histogram.get("last_scenes") or [])[-49:]
                + [
                    {
                        "scene_label": str(scene_label or ""),
                        "scene_index": scene_index,
                        "output_directory": str(output_directory or ""),
                        "adjacent_baselines_cm": [float(value) for value in camera_rig.adjacent_baselines_cm],
                        "pairwise_baselines_cm": [float(value) for value in pairwise_baselines],
                        "bin_hits": [int(value) for value in bin_hits],
                    }
                ]
            ),
        }
    )
    _write_pairwise_uniform_histogram(rig_cfg, histogram)


def _expand_camera_pose_samples(key_poses: List[CameraRigPose], config: EngineConfig) -> List[CameraRigPose]:
    if not key_poses:
        return []

    if len(key_poses) == 1:
        only_pose = key_poses[0]
        return [
            CameraRigPose(
                frame=frame,
                location=only_pose.location,
                rotation=only_pose.rotation,
                focus_point=only_pose.focus_point,
            )
            for frame in range(config.sequence.start_frame, config.sequence.end_frame + 1)
        ]

    dense_poses = _generate_dense_camera_pose_samples(
        key_poses,
        config,
        samples_per_frame=1,
    )
    if not bool(getattr(config.camera_rig, "dense_arc_length_reparameterize", True)):
        return dense_poses

    arc_length_oversample_factor = max(
        2,
        int(getattr(config.camera_rig, "dense_arc_length_oversample_factor", 6)),
    )
    preview_dense_poses = _generate_dense_camera_pose_samples(
        key_poses,
        config,
        samples_per_frame=arc_length_oversample_factor,
    )
    reparameterized_dense_poses = _resample_camera_pose_samples_by_arc_length(
        preview_dense_poses,
        config,
    )
    if len(reparameterized_dense_poses) == len(dense_poses):
        return reparameterized_dense_poses
    return dense_poses


def _generate_dense_camera_pose_samples(
    key_poses: List[CameraRigPose],
    config: EngineConfig,
    *,
    samples_per_frame: int,
) -> List[CameraRigPose]:
    samples_per_frame = max(1, int(samples_per_frame))
    dense_poses: List[CameraRigPose] = []
    for pose_index in range(len(key_poses) - 1):
        start_pose = key_poses[pose_index]
        end_pose = key_poses[pose_index + 1]
        frame_span = int(end_pose.frame) - int(start_pose.frame)
        if frame_span <= 0:
            raise RuntimeError("[DatasetEngine] Camera key poses must use strictly increasing frame numbers.")

        segment_sample_count = max(1, frame_span * samples_per_frame)
        start_sample_index = 0 if not dense_poses else 1
        for sample_index in range(start_sample_index, segment_sample_count + 1):
            alpha = float(sample_index) / float(segment_sample_count)
            interpolated_frame = int(round(_lerp_scalar(start_pose.frame, end_pose.frame, alpha)))
            dense_poses.append(
                _interpolate_camera_pose_sequence(
                    key_poses,
                    pose_index,
                    interpolated_frame,
                    alpha,
                    config.camera_rig,
                )
            )

    return dense_poses


def _resample_camera_pose_samples_by_arc_length(
    dense_preview_poses: List[CameraRigPose],
    config: EngineConfig,
) -> List[CameraRigPose]:
    if not dense_preview_poses:
        return []

    target_frame_count = int(config.sequence.frame_count)
    if target_frame_count <= 1 or len(dense_preview_poses) <= 1:
        return [
            CameraRigPose(
                frame=int(config.sequence.start_frame) + index,
                location=pose.location,
                rotation=pose.rotation,
                focus_point=pose.focus_point,
            )
            for index, pose in enumerate(dense_preview_poses[:target_frame_count])
        ]

    cumulative_lengths_cm = [0.0]
    for pose_index in range(1, len(dense_preview_poses)):
        cumulative_lengths_cm.append(
            cumulative_lengths_cm[-1]
            + float(
                unreal.MathLibrary.vector_distance(
                    dense_preview_poses[pose_index - 1].location,
                    dense_preview_poses[pose_index].location,
                )
            )
        )

    total_length_cm = float(cumulative_lengths_cm[-1])
    if total_length_cm <= 1e-3:
        return [
            CameraRigPose(
                frame=int(config.sequence.start_frame) + frame_offset,
                location=dense_preview_poses[0].location,
                rotation=dense_preview_poses[0].rotation,
                focus_point=dense_preview_poses[0].focus_point,
            )
            for frame_offset in range(target_frame_count)
        ]

    resampled_dense_poses: List[CameraRigPose] = []
    preview_index = 0
    for frame_offset in range(target_frame_count):
        target_length_cm = total_length_cm * (
            float(frame_offset) / float(max(1, target_frame_count - 1))
        )

        while (
            preview_index < (len(cumulative_lengths_cm) - 2)
            and cumulative_lengths_cm[preview_index + 1] < target_length_cm
        ):
            preview_index += 1

        current_pose = dense_preview_poses[preview_index]
        next_pose = dense_preview_poses[min(preview_index + 1, len(dense_preview_poses) - 1)]
        segment_start_length_cm = cumulative_lengths_cm[preview_index]
        segment_end_length_cm = cumulative_lengths_cm[min(preview_index + 1, len(cumulative_lengths_cm) - 1)]
        segment_length_cm = max(1e-4, segment_end_length_cm - segment_start_length_cm)
        local_alpha = (target_length_cm - segment_start_length_cm) / segment_length_cm
        local_alpha = max(0.0, min(1.0, float(local_alpha)))
        location = _lerp_vector(current_pose.location, next_pose.location, local_alpha)
        focus_point = _lerp_vector(current_pose.focus_point, next_pose.focus_point, local_alpha)
        rotation = unreal.MathLibrary.find_look_at_rotation(location, focus_point)
        resampled_dense_poses.append(
            CameraRigPose(
                frame=int(config.sequence.start_frame) + frame_offset,
                location=location,
                rotation=rotation,
                focus_point=focus_point,
            )
        )

    return resampled_dense_poses


def _build_dense_camera_pose_sets(
    dense_base_poses: List[CameraRigPose],
    cumulative_offsets_cm: List[float],
) -> List[List[CameraRigPose]]:
    dense_camera_pose_sets: List[List[CameraRigPose]] = []

    # Centre the shared look-at direction on the geometric midpoint of
    # the camera array so the subject projects symmetrically into the
    # leftmost and rightmost cameras.  Without this the leftmost camera
    # (offset 0) sees the subject dead-centre while every camera further
    # to the right sees it shifted progressively to the left — often
    # beyond the safe-frame margin.
    rig_half_width_cm = max(cumulative_offsets_cm) * 0.5 if cumulative_offsets_cm else 0.0

    centered_base_poses = dense_base_poses
    if abs(rig_half_width_cm) > 1e-4:
        centered_base_poses = []
        for base_pose in dense_base_poses:
            right_vec = base_pose.rotation.get_right_vector()
            shifted_focus = unreal.Vector(
                float(base_pose.focus_point.x) - float(right_vec.x) * rig_half_width_cm,
                float(base_pose.focus_point.y) - float(right_vec.y) * rig_half_width_cm,
                float(base_pose.focus_point.z) - float(right_vec.z) * rig_half_width_cm,
            )
            centered_rotation = unreal.MathLibrary.find_look_at_rotation(
                base_pose.location, shifted_focus,
            )
            centered_base_poses.append(
                CameraRigPose(
                    frame=base_pose.frame,
                    location=base_pose.location,
                    rotation=centered_rotation,
                    focus_point=base_pose.focus_point,
                )
            )

    for local_y_offset_cm in cumulative_offsets_cm:
        camera_poses = []
        for base_pose in centered_base_poses:
            offset_location = _apply_local_y_offset(
                base_pose.location,
                base_pose.rotation,
                local_y_offset_cm,
            )
            camera_poses.append(
                CameraRigPose(
                    frame=base_pose.frame,
                    location=offset_location,
                    rotation=base_pose.rotation,
                    focus_point=base_pose.focus_point,
                )
            )
        dense_camera_pose_sets.append(camera_poses)

    return dense_camera_pose_sets


def _clone_camera_pose_with_frame(source_pose: CameraRigPose, frame: int) -> CameraRigPose:
    return CameraRigPose(
        frame=int(frame),
        location=source_pose.location,
        rotation=source_pose.rotation,
        focus_point=source_pose.focus_point,
    )


def _edge_window_validation_error(
    world,
    dense_camera_pose_sets: List[List[CameraRigPose]],
    character: SpawnedCharacter,
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
    frame_start: int,
    frame_end: int,
) -> Optional[str]:
    if not dense_camera_pose_sets or not dense_camera_pose_sets[0]:
        return None

    ignore_actors = [character.actor]
    frame_start = int(frame_start)
    frame_end = int(frame_end)
    frame_pose_count = min(len(camera_poses) for camera_poses in dense_camera_pose_sets)
    if frame_pose_count <= 0:
        return None

    validate_edge_visibility = bool(
        getattr(
            rig_cfg,
            "repair_edge_windows_validate_subject_visibility",
            getattr(
                rig_cfg,
                "validate_dense_subject_visibility",
                getattr(rig_cfg, "validate_dense_camera_trajectory", True),
            ),
        )
    )
    validate_edge_image_proxy = bool(
        getattr(
            rig_cfg,
            "repair_edge_windows_validate_image_proxy",
            True,
        )
    )
    previous_locations = [None] * len(dense_camera_pose_sets)

    try:
        for pose_index in range(frame_pose_count):
            sample_frame = int(dense_camera_pose_sets[0][pose_index].frame)
            if sample_frame < frame_start or sample_frame > frame_end:
                continue

            subject_points = None
            if validate_edge_visibility:
                sample_time_seconds = _animation_time_for_sequence_frame(character, sample_frame, config)
                _apply_preview_animation_pose(
                    character.skeletal_mesh_component,
                    character.animation_asset,
                    sample_time_seconds,
                )
                subject_points, _ = _collect_subject_projection_point_sets(
                    character.actor,
                    character.skeletal_mesh_component,
                    rig_cfg,
                )

            for camera_index, camera_poses in enumerate(dense_camera_pose_sets):
                pose = camera_poses[pose_index]
                safety_error = _camera_pose_safety_error(
                    world,
                    pose.focus_point,
                    pose.location,
                    previous_locations[camera_index],
                    ignore_actors,
                    rig_cfg,
                )
                if safety_error is not None:
                    return (
                        f"camera {camera_index:02d} frame {sample_frame} "
                        f"during edge window {frame_start}-{frame_end}: {safety_error}"
                    )

                if validate_edge_image_proxy:
                    image_proxy_error = _validate_edge_window_image_proxy(
                        world,
                        pose,
                        rig_cfg,
                        ignore_actors,
                        focal_length_mm,
                    )
                    if image_proxy_error is not None:
                        return (
                            f"camera {camera_index:02d} frame {sample_frame} "
                            f"during edge window {frame_start}-{frame_end}: {image_proxy_error}"
                        )

                if validate_edge_visibility and subject_points:
                    visibility_error = _validate_subject_visibility_in_camera_frame(
                        world,
                        subject_points,
                        pose,
                        rig_cfg,
                        ignore_actors,
                    )
                    if visibility_error is not None:
                        return (
                            f"camera {camera_index:02d} frame {sample_frame} "
                            f"during edge window {frame_start}-{frame_end}: {visibility_error}"
                        )

                previous_locations[camera_index] = pose.location
    finally:
        if validate_edge_visibility:
            _apply_preview_animation_pose(
                character.skeletal_mesh_component,
                character.animation_asset,
                0.0,
            )

    return None


def _validate_multicamera_anchor_precheck(
    world,
    character: SpawnedCharacter,
    trajectory_variant: _TrajectoryVariant,
    cumulative_offsets_cm: List[float],
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
) -> Optional[str]:
    if not bool(getattr(rig_cfg, "enable_multicamera_anchor_precheck", False)):
        return None

    base_poses = list(getattr(trajectory_variant, "base_poses", ()) or ())
    if not base_poses:
        return None

    legacy_dense_validation = bool(getattr(rig_cfg, "validate_dense_camera_trajectory", True))
    validate_safety = bool(
        getattr(rig_cfg, "validate_dense_camera_safety", legacy_dense_validation)
    )
    validate_visibility = bool(
        getattr(rig_cfg, "validate_dense_subject_visibility", legacy_dense_validation)
    )
    validate_framing = bool(
        getattr(
            rig_cfg,
            "validate_dense_subject_framing",
            legacy_dense_validation and bool(getattr(rig_cfg, "validate_subject_framing", True)),
        )
        or getattr(rig_cfg, "require_subject_framing_for_keyframe_candidates", False)
    )
    if not (validate_safety or validate_visibility or validate_framing):
        return None

    source_frame_by_output_frame = {}
    for candidate in list(getattr(trajectory_variant, "candidate_path", ()) or ()):
        output_frame = int(getattr(candidate, "frame", 0))
        source_frame_by_output_frame[output_frame] = int(
            getattr(candidate, "source_frame", output_frame)
        )

    anchor_camera_pose_sets = _build_dense_camera_pose_sets(base_poses, cumulative_offsets_cm)
    ignore_actors = [character.actor]

    try:
        for pose_index, base_pose in enumerate(base_poses):
            sample_frame = int(base_pose.frame)
            source_frame = int(source_frame_by_output_frame.get(sample_frame, sample_frame))
            sample_time_seconds = _animation_time_for_sequence_frame(
                character,
                source_frame,
                config,
            )
            _apply_preview_animation_pose(
                character.skeletal_mesh_component,
                character.animation_asset,
                sample_time_seconds,
            )
            subject_points, core_subject_points = _collect_subject_projection_point_sets(
                character.actor,
                character.skeletal_mesh_component,
                rig_cfg,
            )
            if not subject_points:
                continue

            for camera_index, camera_poses in enumerate(anchor_camera_pose_sets):
                pose = camera_poses[pose_index]
                if validate_safety:
                    safety_error = _camera_pose_safety_error(
                        world,
                        pose.focus_point,
                        pose.location,
                        None,
                        ignore_actors,
                        rig_cfg,
                    )
                    if safety_error is not None:
                        return (
                            "[DatasetEngine] Multicamera anchor precheck safety failed "
                            f"for camera {camera_index:02d} at frame {sample_frame}: {safety_error}"
                        )

                if validate_framing:
                    framing_error = _validate_subject_points_in_camera_frame(
                        subject_points,
                        pose,
                        focal_length_mm,
                        rig_cfg,
                        core_subject_points=core_subject_points,
                    )
                    if framing_error is not None:
                        return (
                            "[DatasetEngine] Multicamera anchor precheck framing failed "
                            f"for camera {camera_index:02d} at frame {sample_frame}: {framing_error}"
                        )

                if validate_visibility:
                    visibility_error = _validate_subject_visibility_in_camera_frame(
                        world,
                        subject_points,
                        pose,
                        rig_cfg,
                        ignore_actors,
                    )
                    if visibility_error is not None:
                        return (
                            "[DatasetEngine] Multicamera anchor precheck visibility failed "
                            f"for camera {camera_index:02d} at frame {sample_frame}: {visibility_error}"
                        )
    finally:
        _apply_preview_animation_pose(
            character.skeletal_mesh_component,
            character.animation_asset,
            0.0,
        )

    return None


def _repair_edge_camera_key_poses_if_needed(
    world,
    character: SpawnedCharacter,
    scene_label: str,
    base_poses: List[CameraRigPose],
    cumulative_offsets_cm: List[float],
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
):
    dense_base_poses = _expand_camera_pose_samples(base_poses, config)
    dense_camera_pose_sets = _build_dense_camera_pose_sets(dense_base_poses, cumulative_offsets_cm)

    if not bool(getattr(rig_cfg, "repair_edge_windows_with_inner_anchor", True)):
        return base_poses, dense_base_poses, dense_camera_pose_sets
    if len(base_poses) < 3:
        return base_poses, dense_base_poses, dense_camera_pose_sets

    edge_window_frame_span = max(1, int(getattr(rig_cfg, "edge_window_frame_span", 20)))
    sequence_start_frame = int(config.sequence.start_frame)
    sequence_end_frame = int(config.sequence.end_frame)
    start_window_end = min(sequence_end_frame, sequence_start_frame + edge_window_frame_span)
    end_window_start = max(sequence_start_frame, sequence_end_frame - edge_window_frame_span)

    start_window_error = _edge_window_validation_error(
        world,
        dense_camera_pose_sets,
        character,
        rig_cfg,
        config,
        focal_length_mm,
        sequence_start_frame,
        start_window_end,
    )
    end_window_error = _edge_window_validation_error(
        world,
        dense_camera_pose_sets,
        character,
        rig_cfg,
        config,
        focal_length_mm,
        end_window_start,
        sequence_end_frame,
    )

    if start_window_error is None and end_window_error is None:
        return base_poses, dense_base_poses, dense_camera_pose_sets

    repaired_base_poses = list(base_poses)
    repaired_edges = []
    if start_window_error is not None:
        (
            repaired_base_poses,
            dense_base_poses,
            dense_camera_pose_sets,
            repair_anchor_index,
        ) = _repair_edge_anchor_with_inner_candidates(
            world=world,
            character=character,
            base_poses=repaired_base_poses,
            cumulative_offsets_cm=cumulative_offsets_cm,
            rig_cfg=rig_cfg,
            config=config,
            focal_length_mm=focal_length_mm,
            replace_index=0,
            candidate_indices=range(1, len(repaired_base_poses)),
            frame_start=sequence_start_frame,
            frame_end=start_window_end,
        )
        repaired_edges.append(f"start->anchor{repair_anchor_index}: {start_window_error}")
        end_window_error = _edge_window_validation_error(
            world,
            dense_camera_pose_sets,
            character,
            rig_cfg,
            config,
            focal_length_mm,
            end_window_start,
            sequence_end_frame,
        )
    if end_window_error is not None:
        (
            repaired_base_poses,
            dense_base_poses,
            dense_camera_pose_sets,
            repair_anchor_index,
        ) = _repair_edge_anchor_with_inner_candidates(
            world=world,
            character=character,
            base_poses=repaired_base_poses,
            cumulative_offsets_cm=cumulative_offsets_cm,
            rig_cfg=rig_cfg,
            config=config,
            focal_length_mm=focal_length_mm,
            replace_index=len(repaired_base_poses) - 1,
            candidate_indices=range(len(repaired_base_poses) - 2, -1, -1),
            frame_start=end_window_start,
            frame_end=sequence_end_frame,
        )
        repaired_edges.append(f"end->anchor{repair_anchor_index}: {end_window_error}")

    unreal.log_warning(
        "[DatasetEngine] Repaired edge camera anchors for "
        f"{scene_label} by reusing inner anchors | {' | '.join(repaired_edges)}"
    )
    return repaired_base_poses, dense_base_poses, dense_camera_pose_sets


def _repair_edge_anchor_with_inner_candidates(
    world,
    character: SpawnedCharacter,
    base_poses: List[CameraRigPose],
    cumulative_offsets_cm: List[float],
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
    replace_index: int,
    candidate_indices,
    frame_start: int,
    frame_end: int,
):
    replacement_frame = int(base_poses[replace_index].frame)
    fallback_anchor_index = None

    for candidate_index in candidate_indices:
        candidate_index = int(candidate_index)
        if candidate_index == replace_index or not (0 <= candidate_index < len(base_poses)):
            continue
        if fallback_anchor_index is None:
            fallback_anchor_index = candidate_index

        candidate_base_poses = list(base_poses)
        candidate_base_poses[replace_index] = _clone_camera_pose_with_frame(
            candidate_base_poses[candidate_index],
            replacement_frame,
        )
        candidate_dense_base_poses = _expand_camera_pose_samples(candidate_base_poses, config)
        candidate_dense_camera_pose_sets = _build_dense_camera_pose_sets(
            candidate_dense_base_poses,
            cumulative_offsets_cm,
        )
        candidate_error = _edge_window_validation_error(
            world,
            candidate_dense_camera_pose_sets,
            character,
            rig_cfg,
            config,
            focal_length_mm,
            frame_start,
            frame_end,
        )
        if candidate_error is None:
            return (
                candidate_base_poses,
                candidate_dense_base_poses,
                candidate_dense_camera_pose_sets,
                candidate_index,
            )

    if fallback_anchor_index is None:
        fallback_anchor_index = max(0, min(len(base_poses) - 1, replace_index))

    fallback_base_poses = list(base_poses)
    fallback_base_poses[replace_index] = _clone_camera_pose_with_frame(
        fallback_base_poses[fallback_anchor_index],
        replacement_frame,
    )
    fallback_dense_base_poses = _expand_camera_pose_samples(fallback_base_poses, config)
    fallback_dense_camera_pose_sets = _build_dense_camera_pose_sets(
        fallback_dense_base_poses,
        cumulative_offsets_cm,
    )
    return (
        fallback_base_poses,
        fallback_dense_base_poses,
        fallback_dense_camera_pose_sets,
        fallback_anchor_index,
    )


def _validate_dense_camera_pose_sets(
    world,
    character: SpawnedCharacter,
    dense_camera_pose_sets: List[List[CameraRigPose]],
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
) -> None:
    legacy_dense_validation = bool(getattr(rig_cfg, "validate_dense_camera_trajectory", True))
    validate_dense_safety = bool(
        getattr(rig_cfg, "validate_dense_camera_safety", legacy_dense_validation)
    )
    validate_dense_motion = bool(
        getattr(rig_cfg, "validate_dense_camera_motion", legacy_dense_validation)
    )
    validate_dense_visibility = bool(
        getattr(rig_cfg, "validate_dense_subject_visibility", legacy_dense_validation)
    )
    validate_dense_framing = bool(
        getattr(
            rig_cfg,
            "validate_dense_subject_framing",
            legacy_dense_validation and bool(getattr(rig_cfg, "validate_subject_framing", True)),
        )
    )
    validate_camera_x_range = _camera_x_range_cm(rig_cfg) is not None
    if not (
        validate_dense_safety
        or validate_dense_motion
        or validate_dense_visibility
        or validate_dense_framing
        or validate_camera_x_range
    ):
        return

    ignore_actors = [character.actor]

    for camera_index, camera_poses in enumerate(dense_camera_pose_sets):
        previous_location = None
        previous_rotation = None
        for pose in camera_poses:
            if validate_camera_x_range:
                camera_x_error = _camera_x_range_error(pose.location, rig_cfg)
                if camera_x_error is not None:
                    raise RuntimeError(
                        "[DatasetEngine] Dense camera x-range validation failed "
                        f"for camera {camera_index:02d} at frame {pose.frame}: {camera_x_error}."
                    )

            if validate_dense_safety:
                if not _is_camera_pose_safe(
                    world,
                    pose.focus_point,
                    pose.location,
                    previous_location,
                    ignore_actors,
                    rig_cfg,
                ):
                    raise RuntimeError(
                        "[DatasetEngine] Dense camera validation failed "
                        f"for camera {camera_index:02d} at frame {pose.frame}."
                    )

            if validate_dense_motion and previous_location is not None:
                translation_delta_cm = unreal.MathLibrary.vector_distance(previous_location, pose.location)
                if translation_delta_cm > rig_cfg.max_translation_per_frame_cm:
                    raise RuntimeError(
                        "[DatasetEngine] Dense camera motion too fast "
                        f"for camera {camera_index:02d} at frame {pose.frame}: "
                        f"{translation_delta_cm:.2f} cm/frame."
                    )

            if validate_dense_motion and previous_rotation is not None:
                yaw_delta_deg = _rotation_axis_delta_degrees(previous_rotation.yaw, pose.rotation.yaw)
                pitch_delta_deg = _rotation_axis_delta_degrees(previous_rotation.pitch, pose.rotation.pitch)
                if yaw_delta_deg > rig_cfg.max_yaw_delta_per_frame_deg:
                    raise RuntimeError(
                        "[DatasetEngine] Dense camera yaw changed too quickly "
                        f"for camera {camera_index:02d} at frame {pose.frame}: "
                        f"{yaw_delta_deg:.2f} deg/frame."
                    )
                if pitch_delta_deg > rig_cfg.max_pitch_delta_per_frame_deg:
                    raise RuntimeError(
                        "[DatasetEngine] Dense camera pitch changed too quickly "
                        f"for camera {camera_index:02d} at frame {pose.frame}: "
                        f"{pitch_delta_deg:.2f} deg/frame."
                    )

            previous_location = pose.location
            previous_rotation = pose.rotation

        if validate_dense_motion:
            motion_validation_error = _camera_pose_sequence_motion_validation_error(
                camera_poses,
                rig_cfg,
            )
            if motion_validation_error is not None:
                raise RuntimeError(
                    "[DatasetEngine] Dense camera motion validation failed "
                    f"for camera {camera_index:02d}: {motion_validation_error}"
                )

    if validate_dense_framing or validate_dense_visibility:
        _validate_subject_framing_across_sequence(
            world,
            character,
            dense_camera_pose_sets,
            rig_cfg,
            config,
            focal_length_mm,
            validate_framing=validate_dense_framing,
            validate_visibility=validate_dense_visibility,
        )


def _validate_subject_framing_across_sequence(
    world,
    character: SpawnedCharacter,
    dense_camera_pose_sets: List[List[CameraRigPose]],
    rig_cfg,
    config: EngineConfig,
    focal_length_mm: float,
    *,
    validate_framing: bool = True,
    validate_visibility: bool = True,
) -> None:
    validate_framing = bool(validate_framing and getattr(rig_cfg, "validate_subject_framing", True))
    validate_visibility = bool(validate_visibility)
    if not (validate_framing or validate_visibility):
        return
    if not dense_camera_pose_sets or not dense_camera_pose_sets[0]:
        return

    frame_pose_count = min(len(camera_poses) for camera_poses in dense_camera_pose_sets)
    if frame_pose_count <= 0:
        return

    try:
        ignore_actors = [character.actor]
        for pose_index in range(frame_pose_count):
            sample_frame = int(dense_camera_pose_sets[0][pose_index].frame)
            sample_time_seconds = _animation_time_for_sequence_frame(character, sample_frame, config)
            _apply_preview_animation_pose(
                character.skeletal_mesh_component,
                character.animation_asset,
                sample_time_seconds,
            )
            subject_points, core_subject_points = _collect_subject_projection_point_sets(
                character.actor,
                character.skeletal_mesh_component,
                rig_cfg,
            )
            if not subject_points:
                continue

            for camera_index, camera_poses in enumerate(dense_camera_pose_sets):
                if validate_framing:
                    framing_error = _validate_subject_points_in_camera_frame(
                        subject_points,
                        camera_poses[pose_index],
                        focal_length_mm,
                        rig_cfg,
                        core_subject_points=core_subject_points,
                    )
                    if framing_error is not None:
                        raise RuntimeError(
                            "[DatasetEngine] Dense camera framing failed "
                            f"for camera {camera_index:02d} at frame {sample_frame}: {framing_error}"
                        )
                if validate_visibility:
                    visibility_error = _validate_subject_visibility_in_camera_frame(
                        world,
                        subject_points,
                        camera_poses[pose_index],
                        rig_cfg,
                        ignore_actors,
                    )
                    if visibility_error is not None:
                        raise RuntimeError(
                            "[DatasetEngine] Dense camera visibility failed "
                            f"for camera {camera_index:02d} at frame {sample_frame}: {visibility_error}"
                        )
    finally:
        _apply_preview_animation_pose(
            character.skeletal_mesh_component,
            character.animation_asset,
            0.0,
        )


def _animation_time_for_sequence_frame(character: SpawnedCharacter, frame: int, config: EngineConfig) -> float:
    fps = max(1.0, float(config.sequence.fps))
    motion_end_frame_exclusive = int(
        max(
            int(config.sequence.start_frame) + 1,
            getattr(character, "animation_section_end_frame_exclusive", config.sequence.section_end_frame_exclusive),
        )
    )
    clamped_frame = min(int(frame), motion_end_frame_exclusive - 1)
    frame_index = max(0, clamped_frame - int(config.sequence.start_frame))
    frame_count = max(1, int(config.sequence.frame_count))
    animation_play_length_seconds = max(0.0, float(character.animation_play_length_seconds))
    last_valid_sample_time = max(0.0, animation_play_length_seconds - (1.0 / fps))

    if animation_play_length_seconds <= 0.0:
        return 0.0

    if getattr(character, "animation_playback_mode", "fit") == "loop":
        sequence_time_seconds = float(frame_index) / fps
        loop_duration_seconds = max(animation_play_length_seconds, 1.0 / fps)
        sample_time_seconds = math.fmod(sequence_time_seconds, loop_duration_seconds)
        if sample_time_seconds > last_valid_sample_time:
            sample_time_seconds = last_valid_sample_time
        return max(0.0, min(sample_time_seconds, animation_play_length_seconds))

    if getattr(character, "animation_playback_mode", "fit") == "once_hold":
        sample_time_seconds = min(float(frame_index) / fps, last_valid_sample_time)
        return max(0.0, min(sample_time_seconds, animation_play_length_seconds))

    if getattr(config.sequence, "fit_animation_to_sequence", False):
        if frame_count <= 1:
            return 0.0
        alpha = max(0.0, min(1.0, float(frame_index) / float(frame_count - 1)))
        sample_time_seconds = animation_play_length_seconds * alpha
        if frame_index >= (frame_count - 1):
            sample_time_seconds = min(sample_time_seconds, last_valid_sample_time)
        return max(0.0, min(sample_time_seconds, animation_play_length_seconds))

    sample_time_seconds = min(float(frame_index) / fps, last_valid_sample_time)
    return max(0.0, min(sample_time_seconds, animation_play_length_seconds))


def _select_animation_playback_mode(
    actor,
    mesh_component,
    animation_asset,
    animation_play_length_seconds: float,
    config: EngineConfig,
) -> str:
    if _should_hold_animation_on_last_frame(animation_asset, config):
        return "once_hold"

    if not bool(getattr(config.spawn, "allow_looping_seamless_animations", True)):
        return "fit"
    if not _is_animation_whitelisted_for_loop(animation_asset, config):
        return "fit"

    sequence_duration_seconds = _sequence_duration_seconds(config)
    if animation_play_length_seconds <= 0.0 or animation_play_length_seconds >= sequence_duration_seconds:
        return "fit"

    if _is_animation_loop_seamless(
        actor=actor,
        mesh_component=mesh_component,
        animation_asset=animation_asset,
        animation_play_length_seconds=animation_play_length_seconds,
        config=config,
    ):
        return "loop"

    return "fit"


def _should_hold_animation_on_last_frame(animation_asset, config: EngineConfig) -> bool:
    if animation_asset is None:
        return False

    hold_tokens = tuple(
        str(token).strip().lower()
        for token in getattr(config.spawn, "hold_last_frame_animation_name_substrings", ()) or ()
        if str(token).strip()
    )
    if not hold_tokens:
        return False

    animation_asset_name = ""
    animation_asset_path = ""
    try:
        animation_asset_name = str(animation_asset.get_name()).lower()
    except Exception:
        animation_asset_name = ""
    try:
        animation_asset_path = normalize_asset_path(animation_asset.get_path_name()).lower()
    except Exception:
        animation_asset_path = ""

    return any(
        token in animation_asset_name or token in animation_asset_path
        for token in hold_tokens
    )


def _is_animation_whitelisted_for_loop(animation_asset, config: EngineConfig) -> bool:
    if animation_asset is None:
        return False

    animation_asset_path = ""
    animation_asset_name = ""
    try:
        animation_asset_path = normalize_asset_path(animation_asset.get_path_name())
    except Exception:
        animation_asset_path = ""
    try:
        animation_asset_name = str(animation_asset.get_name()).lower()
    except Exception:
        animation_asset_name = ""

    loop_blocklist_tokens = tuple(
        str(token).strip().lower()
        for token in getattr(config.spawn, "loop_animation_name_blocklist_substrings", ()) or ()
        if str(token).strip()
    )
    if loop_blocklist_tokens and any(token in animation_asset_name for token in loop_blocklist_tokens):
        return False

    if not bool(getattr(config.spawn, "require_loop_whitelist_membership", False)):
        return True

    whitelist_paths = {
        normalize_asset_path(path)
        for path in getattr(config.spawn, "loop_animation_whitelist_paths", ()) or ()
        if str(path).strip()
    }
    if not whitelist_paths:
        return False
    return animation_asset_path in whitelist_paths


def _is_animation_loop_seamless(
    actor,
    mesh_component,
    animation_asset,
    animation_play_length_seconds: float,
    config: EngineConfig,
) -> bool:
    fps = max(1.0, float(config.sequence.fps))
    last_valid_sample_time = max(0.0, animation_play_length_seconds - (1.0 / fps))

    _apply_preview_animation_pose(mesh_component, animation_asset, 0.0)
    start_pose_landmarks = _extract_pose_landmarks(mesh_component)
    start_bounds_origin, _ = actor.get_actor_bounds(False)
    start_anchor = start_pose_landmarks.get("pelvis") or start_pose_landmarks.get("spine_02") or start_bounds_origin

    _apply_preview_animation_pose(mesh_component, animation_asset, last_valid_sample_time)
    end_pose_landmarks = _extract_pose_landmarks(mesh_component)
    end_bounds_origin, _ = actor.get_actor_bounds(False)
    end_anchor = end_pose_landmarks.get("pelvis") or end_pose_landmarks.get("spine_02") or end_bounds_origin

    anchor_delta_cm = _vector_distance_cm(start_anchor, end_anchor)
    bounds_delta_cm = _vector_distance_cm(start_bounds_origin, end_bounds_origin)
    vertical_delta_cm = abs(float(start_anchor.z) - float(end_anchor.z))
    relative_landmark_delta_metrics = _measure_loop_seam_relative_landmark_deltas(
        start_pose_landmarks,
        end_pose_landmarks,
        start_anchor,
        end_anchor,
    )

    if anchor_delta_cm > float(getattr(config.spawn, "max_loop_seam_anchor_delta_cm", 12.0)):
        return False
    if bounds_delta_cm > float(getattr(config.spawn, "max_loop_seam_bounds_delta_cm", 14.0)):
        return False
    if vertical_delta_cm > float(getattr(config.spawn, "max_loop_seam_vertical_delta_cm", 8.0)):
        return False
    if relative_landmark_delta_metrics is None:
        return False

    common_landmark_count = int(relative_landmark_delta_metrics["count"])
    if common_landmark_count < int(getattr(config.spawn, "min_loop_seam_common_landmark_count", 4)):
        return False
    if relative_landmark_delta_metrics["max_delta_cm"] > float(
        getattr(config.spawn, "max_loop_seam_relative_landmark_delta_cm", 8.0)
    ):
        return False
    if relative_landmark_delta_metrics["mean_delta_cm"] > float(
        getattr(config.spawn, "max_loop_seam_mean_relative_landmark_delta_cm", 4.0)
    ):
        return False

    return True


def _measure_loop_seam_relative_landmark_deltas(
    start_pose_landmarks,
    end_pose_landmarks,
    start_anchor,
    end_anchor,
):
    common_deltas_cm = []
    for landmark_name in _LOOP_SEAM_POSE_LANDMARK_NAMES:
        start_landmark = start_pose_landmarks.get(landmark_name)
        end_landmark = end_pose_landmarks.get(landmark_name)
        if start_landmark is None or end_landmark is None:
            continue

        start_relative = unreal.Vector(
            float(start_landmark.x) - float(start_anchor.x),
            float(start_landmark.y) - float(start_anchor.y),
            float(start_landmark.z) - float(start_anchor.z),
        )
        end_relative = unreal.Vector(
            float(end_landmark.x) - float(end_anchor.x),
            float(end_landmark.y) - float(end_anchor.y),
            float(end_landmark.z) - float(end_anchor.z),
        )
        common_deltas_cm.append(_vector_distance_cm(start_relative, end_relative))

    if not common_deltas_cm:
        return None

    return {
        "count": len(common_deltas_cm),
        "max_delta_cm": max(common_deltas_cm),
        "mean_delta_cm": sum(common_deltas_cm) / float(len(common_deltas_cm)),
    }


def _sequence_duration_seconds(config: EngineConfig) -> float:
    fps = max(1.0, float(config.sequence.fps))
    return max(0.0, float(config.sequence.frame_count - 1) / fps)


def _dedupe_projection_points(projection_points: List[object]) -> List[object]:
    deduped_points = []
    seen_bins = set()
    for point in projection_points:
        key = (
            int(round(float(point.x) / 2.0)),
            int(round(float(point.y) / 2.0)),
            int(round(float(point.z) / 2.0)),
        )
        if key in seen_bins:
            continue
        seen_bins.add(key)
        deduped_points.append(point)
    return deduped_points


def _normalize_landmark_name_list(raw_names) -> Tuple[str, ...]:
    normalized_names = []
    seen_names = set()
    for raw_name in tuple(raw_names or ()):
        landmark_name = str(raw_name).strip().lower()
        if not landmark_name or landmark_name in seen_names:
            continue
        seen_names.add(landmark_name)
        normalized_names.append(landmark_name)
    return tuple(normalized_names)


def _collect_subject_projection_point_sets(actor, mesh_component, rig_cfg=None) -> Tuple[List[object], List[object]]:
    projection_points = []
    core_projection_points = []
    safe_framing_landmark_names = _normalize_landmark_name_list(
        getattr(rig_cfg, "subject_safe_framing_landmarks", ("head", "chest", "pelvis"))
    )
    include_safe_framing_feet = bool(getattr(rig_cfg, "subject_safe_framing_include_feet", False))
    include_safe_framing_bounds = bool(getattr(rig_cfg, "subject_safe_framing_include_bounds", False))

    pose_landmarks = _extract_pose_landmarks(mesh_component)
    for landmark in pose_landmarks.values():
        projection_points.append(landmark)

    for landmark_name in safe_framing_landmark_names:
        landmark = pose_landmarks.get(landmark_name)
        if landmark is not None:
            core_projection_points.append(landmark)

    if include_safe_framing_feet:
        for landmark_name in ("left_foot", "right_foot"):
            landmark = pose_landmarks.get(landmark_name)
            if landmark is not None:
                core_projection_points.append(landmark)

    try:
        bounds_origin, bounds_extent = actor.get_actor_bounds(False)
        bounds_half_extent_x = max(float(bounds_extent.x), 8.0)
        bounds_half_extent_y = max(float(bounds_extent.y), 8.0)
        focus_anchor_point = unreal.Vector(
            bounds_origin.x,
            bounds_origin.y,
            bounds_origin.z + (bounds_extent.z * 0.55),
        )
        top_point = unreal.Vector(
            bounds_origin.x,
            bounds_origin.y,
            bounds_origin.z + bounds_extent.z,
        )
        bottom_point = unreal.Vector(
            bounds_origin.x,
            bounds_origin.y,
            bounds_origin.z - bounds_extent.z,
        )
        projection_points.extend((top_point, bottom_point))
        core_projection_points.append(focus_anchor_point)
        if include_safe_framing_bounds:
            core_projection_points.extend((top_point, bottom_point))
        for x_sign in (-1.0, 1.0):
            projection_points.append(
                unreal.Vector(
                    bounds_origin.x + (bounds_half_extent_x * x_sign),
                    bounds_origin.y,
                    bounds_origin.z,
                )
            )
        for y_sign in (-1.0, 1.0):
            projection_points.append(
                unreal.Vector(
                    bounds_origin.x,
                    bounds_origin.y + (bounds_half_extent_y * y_sign),
                    bounds_origin.z,
                )
            )
        for x_sign in (-1.0, 1.0):
            for y_sign in (-1.0, 1.0):
                projection_points.append(
                    unreal.Vector(
                        bounds_origin.x + (bounds_half_extent_x * x_sign),
                        bounds_origin.y + (bounds_half_extent_y * y_sign),
                        bounds_origin.z,
                    )
                )

        if pose_landmarks:
            head_location = pose_landmarks.get("head")
            pelvis_location = pose_landmarks.get("pelvis")
            left_foot_location = pose_landmarks.get("left_foot")
            right_foot_location = pose_landmarks.get("right_foot")

            foot_candidates = [
                location for location in (left_foot_location, right_foot_location) if location is not None
            ]
            foot_center = None
            if foot_candidates:
                foot_center = unreal.Vector(
                    sum(float(location.x) for location in foot_candidates) / float(len(foot_candidates)),
                    sum(float(location.y) for location in foot_candidates) / float(len(foot_candidates)),
                    min(float(location.z) for location in foot_candidates),
                )
                projection_points.append(foot_center)
                if include_safe_framing_feet:
                    core_projection_points.append(foot_center)

            if head_location is not None and pelvis_location is not None:
                horizontal_extent_x = max(bounds_extent.x * 0.55, 8.0)
                horizontal_extent_y = max(bounds_extent.y * 0.55, 8.0)
                for x_sign in (-1.0, 1.0):
                    projection_points.append(
                        unreal.Vector(
                            pelvis_location.x + (horizontal_extent_x * x_sign),
                            pelvis_location.y,
                            pelvis_location.z,
                        )
                    )
                for y_sign in (-1.0, 1.0):
                    projection_points.append(
                        unreal.Vector(
                            pelvis_location.x,
                            pelvis_location.y + (horizontal_extent_y * y_sign),
                            pelvis_location.z,
                        )
                    )

                shoulder_z = head_location.z + ((pelvis_location.z - head_location.z) * 0.3)
                shoulder_point = unreal.Vector(
                    pelvis_location.x,
                    pelvis_location.y,
                    shoulder_z,
                )
                projection_points.append(shoulder_point)
                core_projection_points.append(shoulder_point)
    except Exception:
        pass

    deduped_projection_points = _dedupe_projection_points(projection_points)
    deduped_core_projection_points = _dedupe_projection_points(core_projection_points)
    if not deduped_core_projection_points:
        deduped_core_projection_points = list(deduped_projection_points)
    return deduped_projection_points, deduped_core_projection_points


def _collect_subject_projection_points(actor, mesh_component) -> List[object]:
    projection_points, _ = _collect_subject_projection_point_sets(actor, mesh_component)
    return projection_points


def _validate_subject_points_in_camera_frame(
    subject_points,
    camera_pose,
    focal_length_mm: float,
    rig_cfg,
    core_subject_points=None,
):
    sensor_half_width_mm = max(float(rig_cfg.sensor_width_mm) * 0.5, 1e-4)
    sensor_half_height_mm = max(float(rig_cfg.sensor_height_mm) * 0.5, 1e-4)
    margin_ratio = min(max(float(getattr(rig_cfg, "subject_framing_margin_ratio", 0.08)), 0.0), 0.45)
    bottom_margin_ratio = min(
        max(float(getattr(rig_cfg, "subject_framing_bottom_margin_ratio", margin_ratio)), 0.0),
        0.45,
    )
    safe_half_width_mm = max(sensor_half_width_mm * (1.0 - (margin_ratio * 2.0)), 1e-4)
    safe_top_height_mm = max(sensor_half_height_mm * (1.0 - margin_ratio), 1e-4)
    safe_bottom_height_mm = max(sensor_half_height_mm * (1.0 - bottom_margin_ratio), 1e-4)
    min_depth_cm = max(1.0, float(getattr(rig_cfg, "min_subject_distance_cm", 180.0)) * 0.1)

    forward = camera_pose.rotation.get_forward_vector()
    right = camera_pose.rotation.get_right_vector()
    up = camera_pose.rotation.get_up_vector()
    min_projected_x_mm = None
    max_projected_x_mm = None
    min_projected_y_mm = None
    max_projected_y_mm = None

    framing_points = list(core_subject_points) if core_subject_points else list(subject_points)
    for point in framing_points:
        relative = unreal.Vector(
            float(point.x) - float(camera_pose.location.x),
            float(point.y) - float(camera_pose.location.y),
            float(point.z) - float(camera_pose.location.z),
        )
        depth_cm = _dot_vectors(relative, forward)
        if depth_cm <= min_depth_cm:
            return f"subject depth {depth_cm:.1f} cm is too close to or behind the camera"

        image_x_mm = float(focal_length_mm) * (_dot_vectors(relative, right) / depth_cm)
        image_y_mm = float(focal_length_mm) * (_dot_vectors(relative, up) / depth_cm)
        if (
            abs(image_x_mm) > safe_half_width_mm
            or image_y_mm > safe_top_height_mm
            or image_y_mm < -safe_bottom_height_mm
        ):
            return (
                f"projected point ({image_x_mm:.1f} mm, {image_y_mm:.1f} mm) "
                "falls outside the safe frame window"
            )
        min_projected_x_mm = image_x_mm if min_projected_x_mm is None else min(min_projected_x_mm, image_x_mm)
        max_projected_x_mm = image_x_mm if max_projected_x_mm is None else max(max_projected_x_mm, image_x_mm)
        min_projected_y_mm = image_y_mm if min_projected_y_mm is None else min(min_projected_y_mm, image_y_mm)
        max_projected_y_mm = image_y_mm if max_projected_y_mm is None else max(max_projected_y_mm, image_y_mm)

    all_min_projected_x_mm = None
    all_max_projected_x_mm = None
    all_min_projected_y_mm = None
    all_max_projected_y_mm = None
    for point in subject_points:
        relative = unreal.Vector(
            float(point.x) - float(camera_pose.location.x),
            float(point.y) - float(camera_pose.location.y),
            float(point.z) - float(camera_pose.location.z),
        )
        depth_cm = _dot_vectors(relative, forward)
        if depth_cm <= min_depth_cm:
            continue

        image_x_mm = float(focal_length_mm) * (_dot_vectors(relative, right) / depth_cm)
        image_y_mm = float(focal_length_mm) * (_dot_vectors(relative, up) / depth_cm)
        all_min_projected_x_mm = image_x_mm if all_min_projected_x_mm is None else min(all_min_projected_x_mm, image_x_mm)
        all_max_projected_x_mm = image_x_mm if all_max_projected_x_mm is None else max(all_max_projected_x_mm, image_x_mm)
        all_min_projected_y_mm = image_y_mm if all_min_projected_y_mm is None else min(all_min_projected_y_mm, image_y_mm)
        all_max_projected_y_mm = image_y_mm if all_max_projected_y_mm is None else max(all_max_projected_y_mm, image_y_mm)

    if all_min_projected_x_mm is None or all_max_projected_x_mm is None:
        all_min_projected_x_mm = min_projected_x_mm
        all_max_projected_x_mm = max_projected_x_mm
        all_min_projected_y_mm = min_projected_y_mm
        all_max_projected_y_mm = max_projected_y_mm

    if all_min_projected_x_mm is not None and all_max_projected_x_mm is not None:
        projected_width_ratio = (all_max_projected_x_mm - all_min_projected_x_mm) / max(
            float(rig_cfg.sensor_width_mm),
            1e-4,
        )
        min_projected_width_ratio = max(
            0.0,
            float(getattr(rig_cfg, "min_subject_projected_width_ratio", 0.0)),
        )
        if projected_width_ratio < min_projected_width_ratio:
            return (
                f"subject projected width ratio {projected_width_ratio:.3f} "
                f"is below minimum {min_projected_width_ratio:.3f}"
            )

    if all_min_projected_y_mm is not None and all_max_projected_y_mm is not None:
        projected_height_ratio = (all_max_projected_y_mm - all_min_projected_y_mm) / max(
            float(rig_cfg.sensor_height_mm),
            1e-4,
        )
        min_projected_height_ratio = max(
            0.0,
            float(getattr(rig_cfg, "min_subject_projected_height_ratio", 0.0)),
        )
        if projected_height_ratio < min_projected_height_ratio:
            return (
                f"subject projected height ratio {projected_height_ratio:.3f} "
                f"is below minimum {min_projected_height_ratio:.3f}"
            )

    return None


def _dot_vectors(left, right) -> float:
    return (
        (float(left.x) * float(right.x))
        + (float(left.y) * float(right.y))
        + (float(left.z) * float(right.z))
    )


def _subtract_vectors(left, right):
    return unreal.Vector(
        float(left.x) - float(right.x),
        float(left.y) - float(right.y),
        float(left.z) - float(right.z),
    )


def _vector_magnitude(vector) -> float:
    return math.sqrt(max(0.0, _dot_vectors(vector, vector)))


def _normalized_vector_alignment(left, right) -> float:
    left_magnitude = _vector_magnitude(left)
    right_magnitude = _vector_magnitude(right)
    if left_magnitude <= 1e-4 or right_magnitude <= 1e-4:
        return 0.0
    return max(
        -1.0,
        min(1.0, _dot_vectors(left, right) / (left_magnitude * right_magnitude)),
    )


def _cross_vectors(left, right):
    return unreal.Vector(
        (float(left.y) * float(right.z)) - (float(left.z) * float(right.y)),
        (float(left.z) * float(right.x)) - (float(left.x) * float(right.z)),
        (float(left.x) * float(right.y)) - (float(left.y) * float(right.x)),
    )


def _blend_landmark_pair_vectors(pose_landmarks, pair_specs):
    blended_x = 0.0
    blended_y = 0.0
    blended_z = 0.0
    total_weight = 0.0
    for pair_weight, left_name, right_name in pair_specs:
        left_location = pose_landmarks.get(left_name)
        right_location = pose_landmarks.get(right_name)
        if left_location is None or right_location is None:
            continue
        pair_vector = _subtract_vectors(right_location, left_location)
        normalized_pair = _normalize_vector_or_fallback(pair_vector)
        if normalized_pair is None:
            continue
        weight = max(0.0, float(pair_weight))
        if weight <= 1e-3:
            continue
        blended_x += float(normalized_pair.x) * weight
        blended_y += float(normalized_pair.y) * weight
        blended_z += float(normalized_pair.z) * weight
        total_weight += weight
    if total_weight <= 1e-3:
        return None
    return unreal.Vector(blended_x, blended_y, blended_z)


def _estimate_subject_facing_vector(actor, mesh_component=None):
    actor_rotation = actor.get_actor_rotation()
    actor_forward = actor_rotation.get_forward_vector()
    if mesh_component is None:
        return actor_forward

    pose_landmarks = _extract_pose_landmarks(mesh_component)
    if not pose_landmarks:
        return actor_forward

    up_candidates = [
        _subtract_vectors(pose_landmarks["head"], pose_landmarks["chest"])
        for _ in [0]
        if "head" in pose_landmarks and "chest" in pose_landmarks
    ]
    up_candidates.extend(
        _subtract_vectors(pose_landmarks["head"], pose_landmarks["pelvis"])
        for _ in [0]
        if "head" in pose_landmarks and "pelvis" in pose_landmarks
    )
    up_candidates.extend(
        _subtract_vectors(pose_landmarks["chest"], pose_landmarks["pelvis"])
        for _ in [0]
        if "chest" in pose_landmarks and "pelvis" in pose_landmarks
    )
    up_candidates.extend(
        _subtract_vectors(pose_landmarks["neck"], pose_landmarks["chest"])
        for _ in [0]
        if "neck" in pose_landmarks and "chest" in pose_landmarks
    )

    body_right = _blend_landmark_pair_vectors(
        pose_landmarks,
        (
            (2.6, "left_shoulder", "right_shoulder"),
            (2.0, "left_upperarm", "right_upperarm"),
            (1.6, "left_thigh", "right_thigh"),
            (1.1, "left_elbow", "right_elbow"),
            (0.9, "left_knee", "right_knee"),
        ),
    )
    body_up = max(up_candidates, key=_vector_magnitude, default=None)
    if body_right is None:
        body_right = _blend_landmark_pair_vectors(
            pose_landmarks,
            (
                (1.0, "left_hand", "right_hand"),
                (0.9, "left_foot", "right_foot"),
            ),
        )
    if body_up is None or body_right is None:
        return actor_forward

    normalized_up = _normalize_vector_or_fallback(body_up, actor_forward)
    if normalized_up is None:
        return actor_forward

    projected_right = _subtract_vectors(
        body_right,
        unreal.Vector(
            float(normalized_up.x) * _dot_vectors(body_right, normalized_up),
            float(normalized_up.y) * _dot_vectors(body_right, normalized_up),
            float(normalized_up.z) * _dot_vectors(body_right, normalized_up),
        ),
    )
    normalized_right = _normalize_vector_or_fallback(projected_right, body_right)
    if normalized_right is None:
        return actor_forward

    candidate_forward_a = _normalize_vector_or_fallback(
        _cross_vectors(normalized_up, normalized_right),
        actor_forward,
    )
    candidate_forward_b = _normalize_vector_or_fallback(
        _cross_vectors(normalized_right, normalized_up),
        actor_forward,
    )
    if candidate_forward_a is None and candidate_forward_b is None:
        return actor_forward
    if candidate_forward_a is None:
        return candidate_forward_b
    if candidate_forward_b is None:
        return candidate_forward_a

    if _normalized_vector_alignment(candidate_forward_a, actor_forward) >= _normalized_vector_alignment(
        candidate_forward_b,
        actor_forward,
    ):
        return candidate_forward_a
    return candidate_forward_b


def _camera_frontal_alignment_score(
    actor,
    focus_point,
    camera_location,
    mesh_component=None,
    subject_facing_vector=None,
) -> float:
    actor_forward = subject_facing_vector
    if actor_forward is None:
        actor_forward = _estimate_subject_facing_vector(actor, mesh_component)
    subject_to_camera = _subtract_vectors(camera_location, focus_point)
    return max(0.0, _normalized_vector_alignment(actor_forward, subject_to_camera))


def _camera_landmark_frontality_score(
    pose_landmarks,
    focus_point,
    camera_location,
) -> Optional[float]:
    if not pose_landmarks:
        return None

    camera_rotation = unreal.MathLibrary.find_look_at_rotation(camera_location, focus_point)
    camera_forward = camera_rotation.get_forward_vector()
    camera_right = camera_rotation.get_right_vector()
    camera_up = camera_rotation.get_up_vector()

    pair_names = (
        (2.8, "left_shoulder", "right_shoulder"),
        (2.1, "left_upperarm", "right_upperarm"),
        (1.6, "left_thigh", "right_thigh"),
        (1.1, "left_elbow", "right_elbow"),
        (0.9, "left_hand", "right_hand"),
        (0.9, "left_knee", "right_knee"),
        (0.7, "left_foot", "right_foot"),
    )
    weighted_score_sum = 0.0
    total_weight = 0.0

    for pair_priority, left_name, right_name in pair_names:
        left_location = pose_landmarks.get(left_name)
        right_location = pose_landmarks.get(right_name)
        if left_location is None or right_location is None:
            continue

        pair_vector = _subtract_vectors(right_location, left_location)
        pair_length = _vector_magnitude(pair_vector)
        if pair_length <= 1e-3:
            continue

        vertical_component = _dot_vectors(pair_vector, camera_up)
        horizontal_pair_vector = _subtract_vectors(
            pair_vector,
            unreal.Vector(
                float(camera_up.x) * vertical_component,
                float(camera_up.y) * vertical_component,
                float(camera_up.z) * vertical_component,
            ),
        )
        horizontal_length = _vector_magnitude(horizontal_pair_vector)
        if horizontal_length <= 1e-3:
            continue

        lateral_magnitude = abs(_dot_vectors(horizontal_pair_vector, camera_right))
        depth_magnitude = abs(_dot_vectors(horizontal_pair_vector, camera_forward))
        reliability = max(0.0, min(1.0, float(horizontal_length) / float(pair_length)))
        pair_score = ((lateral_magnitude - depth_magnitude) / float(horizontal_length)) * reliability
        pair_weight = max(horizontal_length, pair_length * 0.35) * float(pair_priority)
        weighted_score_sum += pair_score * pair_weight
        total_weight += pair_weight

    if total_weight <= 1e-3:
        return None
    return weighted_score_sum / total_weight


def _camera_subject_extent_frontality_score(
    actor,
    mesh_component,
    focus_point,
    camera_location,
) -> Optional[float]:
    if actor is None or mesh_component is None:
        return None

    subject_points, _ = _collect_subject_projection_point_sets(actor, mesh_component)
    if not subject_points:
        return None

    camera_rotation = unreal.MathLibrary.find_look_at_rotation(camera_location, focus_point)
    camera_forward = camera_rotation.get_forward_vector()
    camera_right = camera_rotation.get_right_vector()

    min_lateral = None
    max_lateral = None
    min_depth = None
    max_depth = None

    for point in subject_points:
        relative = unreal.Vector(
            float(point.x) - float(camera_location.x),
            float(point.y) - float(camera_location.y),
            float(point.z) - float(camera_location.z),
        )
        depth = _dot_vectors(relative, camera_forward)
        if depth <= 1.0:
            continue
        lateral = _dot_vectors(relative, camera_right)
        min_lateral = lateral if min_lateral is None else min(min_lateral, lateral)
        max_lateral = lateral if max_lateral is None else max(max_lateral, lateral)
        min_depth = depth if min_depth is None else min(min_depth, depth)
        max_depth = depth if max_depth is None else max(max_depth, depth)

    if (
        min_lateral is None
        or max_lateral is None
        or min_depth is None
        or max_depth is None
    ):
        return None

    lateral_span = max(0.0, float(max_lateral) - float(min_lateral))
    depth_span = max(0.0, float(max_depth) - float(min_depth))
    span_sum = lateral_span + depth_span
    if span_sum <= 1e-3:
        return None
    return (lateral_span - depth_span) / span_sum


def _initial_camera_orientation_candidate_score(
    character: SpawnedCharacter,
    focus_point,
    reference_camera_location,
) -> Tuple[float, float]:
    mesh_component = character.skeletal_mesh_component
    pose_landmarks = _extract_pose_landmarks(mesh_component) if mesh_component is not None else {}
    landmark_frontality_score = _camera_landmark_frontality_score(
        pose_landmarks,
        focus_point,
        reference_camera_location,
    )
    extent_frontality_score = _camera_subject_extent_frontality_score(
        character.actor,
        mesh_component,
        focus_point,
        reference_camera_location,
    )
    frontal_alignment_score = _camera_frontal_alignment_score(
        character.actor,
        focus_point,
        reference_camera_location,
        mesh_component=mesh_component,
    )
    frontality_scores = [
        float(score)
        for score in (landmark_frontality_score, extent_frontality_score)
        if score is not None
    ]
    if not frontality_scores:
        return frontal_alignment_score, frontal_alignment_score
    frontality_score = sum(frontality_scores) / float(len(frontality_scores))
    combined_score = (frontality_score * 2.5) + frontal_alignment_score
    return combined_score, frontal_alignment_score


def orient_character_toward_initial_camera(
    character: SpawnedCharacter,
    camera_rig: SpawnedCameraRig,
    config: EngineConfig,
) -> None:
    spawn_config = getattr(config, "spawn", None)
    force_camera_facing = bool(
        getattr(spawn_config, "force_character_camera_facing_after_rig", False)
    )
    align_to_initial_camera_forward = bool(
        getattr(
            spawn_config,
            "align_character_yaw_to_initial_camera_forward_after_rig",
            False,
        )
    )
    fixed_yaw_offset_after_rig_deg = float(
        getattr(spawn_config, "fixed_character_yaw_offset_after_rig_deg", 0.0)
    )
    fixed_yaw_offset_enabled = abs(fixed_yaw_offset_after_rig_deg) > 1e-3
    if (
        not align_to_initial_camera_forward
        and not fixed_yaw_offset_enabled
        and not force_camera_facing
        and not bool(
            getattr(
                spawn_config,
                "align_character_to_camera_trajectory_after_rig",
                getattr(spawn_config, "align_character_to_initial_camera_after_rig", True),
            )
        )
    ):
        return
    if character is None or character.actor is None or character.skeletal_mesh_component is None:
        return

    if align_to_initial_camera_forward or fixed_yaw_offset_enabled:
        original_rotation = character.actor.get_actor_rotation()
        original_location = character.actor.get_actor_location()

        def _apply_target_rotation_in_place(target_rotation) -> None:
            _safe_set_actor_rotation(character.actor, target_rotation)
            if original_location is not None:
                try:
                    character.actor.set_actor_location(original_location, False, False)
                except Exception:
                    try:
                        character.actor.set_actor_location(original_location, False)
                    except Exception:
                        pass
            _refresh_preview_pose(character.skeletal_mesh_component, character.animation_asset)
            _safe_set_actor_rotation(character.actor, target_rotation)
            if original_location is not None:
                try:
                    character.actor.set_actor_location(original_location, False, False)
                except Exception:
                    try:
                        character.actor.set_actor_location(original_location, False)
                    except Exception:
                        pass

        if align_to_initial_camera_forward:
            camera_forward_yaw_deg = _resolve_initial_camera_forward_yaw_deg(camera_rig, config)
            if camera_forward_yaw_deg is not None:
                relative_offset_deg = float(
                    getattr(
                        config.spawn,
                        "character_camera_forward_relative_yaw_offset_deg",
                        -90.0,
                    )
                )
                target_yaw_deg = _wrap_degrees(
                    float(camera_forward_yaw_deg) + 180.0 + float(relative_offset_deg)
                )
                target_rotation = _make_rotator(pitch=0.0, yaw=target_yaw_deg, roll=0.0)
                _apply_target_rotation_in_place(target_rotation)
                character.focus_point = _compute_focus_point(character.actor)
                applied_yaw_delta_deg = _signed_angle_delta_degrees(
                    float(original_rotation.yaw),
                    float(target_rotation.yaw),
                )
                unreal.log(
                    "[DatasetEngine] Aligned character yaw to initial camera forward direction in place | "
                    f"actor={_actor_debug_label(character.actor)} | "
                    f"camera_yaw={camera_forward_yaw_deg:.1f} deg | "
                    f"relative_offset={relative_offset_deg:.1f} deg | "
                    f"yaw_delta={applied_yaw_delta_deg:.1f} deg | "
                    f"target_rot={_format_rotator(target_rotation)} | "
                    f"location_preserved={_format_vector(original_location) if original_location is not None else '<none>'}"
                )
                return

            if not fixed_yaw_offset_enabled:
                unreal.log_warning(
                    "[DatasetEngine] Could not align character yaw to initial camera forward direction: "
                    f"no initial camera rotation resolved for actor={_actor_debug_label(character.actor)}."
                )
                return
            unreal.log_warning(
                "[DatasetEngine] Falling back to fixed post-rig character yaw offset because no initial camera "
                f"rotation was resolved for actor={_actor_debug_label(character.actor)}."
            )

        target_yaw_deg = _wrap_degrees(
            float(original_rotation.yaw) + float(fixed_yaw_offset_after_rig_deg)
        )
        # UE yaw is rotation around the world Z axis. Keep this fixed-offset path
        # deliberately simple: never preserve pitch/roll here, otherwise a bad
        # pre-existing tilt can turn the character sideways instead of spinning it
        # upright in place.
        target_rotation = _make_rotator(pitch=0.0, yaw=target_yaw_deg, roll=0.0)
        _apply_target_rotation_in_place(target_rotation)
        character.focus_point = _compute_focus_point(character.actor)
        applied_yaw_delta_deg = _signed_angle_delta_degrees(
            float(original_rotation.yaw),
            float(target_rotation.yaw),
        )
        unreal.log(
            "[DatasetEngine] Applied fixed post-rig character yaw offset in place | "
            f"actor={_actor_debug_label(character.actor)} | yaw_delta={applied_yaw_delta_deg:.1f} deg | "
            f"target_rot={_format_rotator(target_rotation)} | "
            f"location_preserved={_format_vector(original_location) if original_location is not None else '<none>'}"
        )
        return

    reference_camera_locations = _resolve_camera_alignment_reference_locations(camera_rig, config)
    if not reference_camera_locations:
        return

    focus_point = _compute_focus_point(character.actor)
    current_facing_vector = _estimate_subject_facing_vector(
        character.actor,
        character.skeletal_mesh_component,
    )
    current_facing_xy = unreal.Vector(
        float(current_facing_vector.x),
        float(current_facing_vector.y),
        0.0,
    )
    if _vector_magnitude(current_facing_xy) <= 1e-3:
        return

    target_facing_yaw_candidates = []
    aggregate_subject_to_camera_xy = unreal.Vector(0.0, 0.0, 0.0)
    for reference_camera_location in reference_camera_locations:
        subject_to_camera_xy = unreal.Vector(
            float(reference_camera_location.x) - float(focus_point.x),
            float(reference_camera_location.y) - float(focus_point.y),
            0.0,
        )
        subject_to_camera_xy_magnitude = _vector_magnitude(subject_to_camera_xy)
        if subject_to_camera_xy_magnitude <= 1e-3:
            continue
        aggregate_subject_to_camera_xy = unreal.Vector(
            float(aggregate_subject_to_camera_xy.x) + (float(subject_to_camera_xy.x) / float(subject_to_camera_xy_magnitude)),
            float(aggregate_subject_to_camera_xy.y) + (float(subject_to_camera_xy.y) / float(subject_to_camera_xy_magnitude)),
            0.0,
        )
        target_facing_yaw_candidates.append(
            math.degrees(
                math.atan2(float(subject_to_camera_xy.y), float(subject_to_camera_xy.x))
            )
        )

    if not target_facing_yaw_candidates or _vector_magnitude(aggregate_subject_to_camera_xy) <= 1e-3:
        return

    current_facing_yaw_deg = math.degrees(
        math.atan2(float(current_facing_xy.y), float(current_facing_xy.x))
    )
    aggregate_target_facing_yaw_deg = math.degrees(
        math.atan2(float(aggregate_subject_to_camera_xy.y), float(aggregate_subject_to_camera_xy.x))
    )
    original_rotation = character.actor.get_actor_rotation()
    original_location = character.actor.get_actor_location()

    def _set_actor_yaw_preserving_location(rotation) -> None:
        _safe_set_actor_rotation(character.actor, rotation)
        if original_location is None:
            return
        try:
            character.actor.set_actor_location(original_location, False, False)
        except Exception:
            try:
                character.actor.set_actor_location(original_location, False)
            except Exception:
                pass

    current_combined_score, current_alignment, current_min_alignment = _camera_trajectory_orientation_candidate_score(
        character,
        focus_point,
        reference_camera_locations,
    )
    min_alignment_score = max(
        0.0,
        min(1.0, float(getattr(config.spawn, "initial_camera_face_alignment_min_score", 0.75))),
    )

    if force_camera_facing:
        yaw_offset_deg = float(
            getattr(config.spawn, "character_camera_facing_yaw_offset_deg", 0.0)
        )
        yaw_delta_to_camera_deg = _signed_angle_delta_degrees(
            current_facing_yaw_deg,
            aggregate_target_facing_yaw_deg,
        )
        target_yaw_deg = _wrap_degrees(
            float(original_rotation.yaw) + float(yaw_delta_to_camera_deg) + float(yaw_offset_deg)
        )
        target_rotation = _make_rotator(pitch=0.0, yaw=target_yaw_deg, roll=0.0)
        _set_actor_yaw_preserving_location(target_rotation)
        _refresh_preview_pose(character.skeletal_mesh_component, character.animation_asset)
        _set_actor_yaw_preserving_location(target_rotation)
        character.focus_point = _compute_focus_point(character.actor)
        forced_combined_score, forced_alignment, forced_min_alignment = _camera_trajectory_orientation_candidate_score(
            character,
            character.focus_point,
            reference_camera_locations,
        )
        applied_yaw_delta_deg = _signed_angle_delta_degrees(
            float(original_rotation.yaw),
            float(target_rotation.yaw),
        )
        log_function = unreal.log if forced_alignment >= min_alignment_score else unreal.log_warning
        log_function(
            "[DatasetEngine] Forced character facing toward the resolved camera trajectory after rig generation | "
            f"actor={_actor_debug_label(character.actor)} | yaw_delta={applied_yaw_delta_deg:.1f} deg | "
            f"face_camera_delta={yaw_delta_to_camera_deg:.1f} deg | yaw_offset={yaw_offset_deg:.1f} deg | "
            f"alignment={current_alignment:.3f}->{forced_alignment:.3f} | "
            f"min_alignment={current_min_alignment:.3f}->{forced_min_alignment:.3f} | "
            f"combined={current_combined_score:.3f}->{forced_combined_score:.3f} | "
            f"target_rot={_format_rotator(target_rotation)}"
        )
        return

    candidate_yaws = []
    candidate_yaw_values = [float(original_rotation.yaw)]
    ordered_target_yaws = [float(aggregate_target_facing_yaw_deg)] + [
        float(target_yaw_deg)
        for target_yaw_deg in target_facing_yaw_candidates
        if abs(_signed_angle_delta_degrees(float(aggregate_target_facing_yaw_deg), float(target_yaw_deg))) > 1e-3
    ]
    for candidate_index, target_facing_yaw_deg in enumerate(ordered_target_yaws):
        yaw_delta_deg = _signed_angle_delta_degrees(current_facing_yaw_deg, target_facing_yaw_deg)
        candidate_yaw_values.extend(
            (
                _wrap_degrees(float(original_rotation.yaw) + float(yaw_delta_deg)),
                _wrap_degrees(float(target_facing_yaw_deg)),
            )
        )
        if candidate_index == 0:
            candidate_yaw_values.extend(
                (
                    _wrap_degrees(float(target_facing_yaw_deg) + 90.0),
                    _wrap_degrees(float(target_facing_yaw_deg) - 90.0),
                    _wrap_degrees(float(target_facing_yaw_deg) + 180.0),
                )
            )

    for candidate_yaw_deg in candidate_yaw_values:
        candidate_yaw_deg = _wrap_degrees(candidate_yaw_deg)
        yaw_bin = int(round(candidate_yaw_deg * 10.0))
        if yaw_bin in candidate_yaws:
            continue
        candidate_yaws.append(yaw_bin)

    best_rotation = original_rotation
    best_combined_score = current_combined_score
    best_alignment = current_alignment
    best_min_alignment = current_min_alignment
    candidate_debug_rows = []

    for yaw_bin in candidate_yaws:
        candidate_yaw_deg = float(yaw_bin) / 10.0
        candidate_rotation = _make_rotator(pitch=0.0, yaw=candidate_yaw_deg, roll=0.0)
        _set_actor_yaw_preserving_location(candidate_rotation)
        _refresh_preview_pose(character.skeletal_mesh_component, character.animation_asset)
        _set_actor_yaw_preserving_location(candidate_rotation)
        character.focus_point = _compute_focus_point(character.actor)
        candidate_focus_point = character.focus_point
        candidate_combined_score, candidate_alignment, candidate_min_alignment = _camera_trajectory_orientation_candidate_score(
            character,
            candidate_focus_point,
            reference_camera_locations,
        )
        candidate_debug_rows.append(
            (candidate_yaw_deg, candidate_combined_score, candidate_alignment, candidate_min_alignment)
        )
        if candidate_combined_score > (best_combined_score + 1e-3):
            best_rotation = candidate_rotation
            best_combined_score = candidate_combined_score
            best_alignment = candidate_alignment
            best_min_alignment = candidate_min_alignment

    _set_actor_yaw_preserving_location(best_rotation)
    _refresh_preview_pose(character.skeletal_mesh_component, character.animation_asset)
    _set_actor_yaw_preserving_location(best_rotation)
    character.focus_point = _compute_focus_point(character.actor)
    aligned_alignment = best_alignment
    aligned_min_alignment = best_min_alignment
    applied_yaw_delta_deg = _signed_angle_delta_degrees(
        float(original_rotation.yaw),
        float(best_rotation.yaw),
    )

    if best_combined_score + 1e-3 < current_combined_score:
        _set_actor_yaw_preserving_location(original_rotation)
        _refresh_preview_pose(character.skeletal_mesh_component, character.animation_asset)
        _set_actor_yaw_preserving_location(original_rotation)
        character.focus_point = _compute_focus_point(character.actor)
        unreal.log_warning(
            "[DatasetEngine] Reverted post-rig character-to-camera trajectory facing adjustment because alignment worsened | "
            f"actor={_actor_debug_label(character.actor)} | before_avg={current_alignment:.3f} | "
            f"after_avg={aligned_alignment:.3f} | before_min={current_min_alignment:.3f} | "
            f"after_min={aligned_min_alignment:.3f}"
        )
        return

    if abs(float(applied_yaw_delta_deg)) <= 1e-3:
        if aligned_alignment + 1e-3 < min_alignment_score:
            candidate_summary = ", ".join(
                f"{yaw_deg:.1f}:{combined_score:.3f}/{alignment_score:.3f}/{min_score:.3f}"
                for yaw_deg, combined_score, alignment_score, min_score in candidate_debug_rows
            )
            unreal.log_warning(
                "[DatasetEngine] Initial character pose remained weakly aligned to the resolved camera trajectory | "
                f"actor={_actor_debug_label(character.actor)} | alignment={aligned_alignment:.3f} | "
                f"min_alignment={aligned_min_alignment:.3f} | "
                f"min_alignment_threshold={min_alignment_score:.3f} | candidates=[{candidate_summary}]"
            )
        return

    log_function = unreal.log if aligned_alignment >= min_alignment_score else unreal.log_warning
    log_function(
        "[DatasetEngine] Adjusted character facing toward the resolved camera trajectory after rig generation | "
        f"actor={_actor_debug_label(character.actor)} | yaw_delta={applied_yaw_delta_deg:.1f} deg | "
        f"alignment={current_alignment:.3f}->{aligned_alignment:.3f} | "
        f"min_alignment={current_min_alignment:.3f}->{aligned_min_alignment:.3f} | "
        f"target_rot={_format_rotator(best_rotation)}"
    )


def _camera_trajectory_orientation_candidate_score(
    character: SpawnedCharacter,
    focus_point,
    reference_camera_locations,
) -> Tuple[float, float, float]:
    if not reference_camera_locations:
        return 0.0, 0.0, 0.0

    combined_scores = []
    alignment_scores = []
    for reference_camera_location in reference_camera_locations:
        combined_score, alignment_score = _initial_camera_orientation_candidate_score(
            character,
            focus_point,
            reference_camera_location,
        )
        combined_scores.append(float(combined_score))
        alignment_scores.append(float(alignment_score))

    average_combined_score = sum(combined_scores) / float(len(combined_scores))
    average_alignment_score = sum(alignment_scores) / float(len(alignment_scores))
    minimum_alignment_score = min(alignment_scores)
    trajectory_combined_score = average_combined_score + (minimum_alignment_score * 0.35)
    return trajectory_combined_score, average_alignment_score, minimum_alignment_score


def _sample_camera_alignment_reference_locations(reference_locations, sample_count: int):
    if not reference_locations:
        return []

    normalized_sample_count = max(1, int(sample_count))
    if len(reference_locations) <= normalized_sample_count:
        return list(reference_locations)

    last_index = len(reference_locations) - 1
    sampled_indices = []
    if normalized_sample_count <= 1:
        sampled_indices.append(0)
    else:
        for sample_index in range(normalized_sample_count):
            candidate_index = int(round((float(sample_index) * float(last_index)) / float(normalized_sample_count - 1)))
            if candidate_index not in sampled_indices:
                sampled_indices.append(candidate_index)
    if last_index not in sampled_indices:
        sampled_indices.append(last_index)
    return [reference_locations[index] for index in sampled_indices]


def _resolve_camera_alignment_reference_locations(
    camera_rig: SpawnedCameraRig,
    config: EngineConfig,
):
    sample_count = max(
        1,
        int(getattr(config.spawn, "camera_trajectory_face_alignment_sample_count", 5)),
    )
    reference_locations = []
    stereo_indices = tuple(getattr(config.postprocess, "stereo_camera_indices", ()) or ())
    if len(stereo_indices) == 2 and camera_rig.poses_by_camera:
        stereo_pose_sets = []
        for camera_index in stereo_indices:
            if not (0 <= int(camera_index) < len(camera_rig.camera_names)):
                continue
            camera_name = camera_rig.camera_names[int(camera_index)]
            camera_poses = camera_rig.poses_by_camera.get(camera_name) or ()
            if not camera_poses:
                continue
            stereo_pose_sets.append(camera_poses)
        if len(stereo_pose_sets) == 2:
            pose_count = min(len(stereo_pose_sets[0]), len(stereo_pose_sets[1]))
            for pose_index in range(pose_count):
                left_location = stereo_pose_sets[0][pose_index].location
                right_location = stereo_pose_sets[1][pose_index].location
                reference_locations.append(
                    unreal.Vector(
                        (float(left_location.x) + float(right_location.x)) * 0.5,
                        (float(left_location.y) + float(right_location.y)) * 0.5,
                        (float(left_location.z) + float(right_location.z)) * 0.5,
                    )
                )
        elif len(stereo_pose_sets) == 1:
            reference_locations.extend(pose.location for pose in stereo_pose_sets[0])

    if not reference_locations and camera_rig.base_poses:
        reference_locations = [pose.location for pose in camera_rig.base_poses]

    if not reference_locations:
        for camera_name in camera_rig.camera_names:
            camera_poses = camera_rig.poses_by_camera.get(camera_name) or ()
            if camera_poses:
                reference_locations = [pose.location for pose in camera_poses]
                break

    return _sample_camera_alignment_reference_locations(reference_locations, sample_count)


def _resolve_initial_camera_reference_location(
    camera_rig: SpawnedCameraRig,
    config: EngineConfig,
):
    stereo_indices = tuple(getattr(config.postprocess, "stereo_camera_indices", ()) or ())
    if len(stereo_indices) == 2 and camera_rig.poses_by_camera:
        stereo_locations = []
        for camera_index in stereo_indices:
            if not (0 <= int(camera_index) < len(camera_rig.camera_names)):
                continue
            camera_name = camera_rig.camera_names[int(camera_index)]
            camera_poses = camera_rig.poses_by_camera.get(camera_name) or ()
            if not camera_poses:
                continue
            stereo_locations.append(camera_poses[0].location)
        if len(stereo_locations) == 2:
            return unreal.Vector(
                (float(stereo_locations[0].x) + float(stereo_locations[1].x)) * 0.5,
                (float(stereo_locations[0].y) + float(stereo_locations[1].y)) * 0.5,
                (float(stereo_locations[0].z) + float(stereo_locations[1].z)) * 0.5,
            )
        if len(stereo_locations) == 1:
            return stereo_locations[0]

    if camera_rig.base_poses:
        return camera_rig.base_poses[0].location

    for camera_name in camera_rig.camera_names:
        camera_poses = camera_rig.poses_by_camera.get(camera_name) or ()
        if camera_poses:
            return camera_poses[0].location
    return None


def _camera_forward_yaw_from_rotation(rotation) -> Optional[float]:
    if rotation is None:
        return None
    try:
        forward_vector = rotation.get_forward_vector()
        forward_xy = unreal.Vector(
            float(forward_vector.x),
            float(forward_vector.y),
            0.0,
        )
        if _vector_magnitude(forward_xy) > 1e-3:
            return math.degrees(
                math.atan2(float(forward_xy.y), float(forward_xy.x))
            )
    except Exception:
        pass
    try:
        return float(rotation.yaw)
    except Exception:
        return None


def _aggregate_camera_forward_yaw(rotations) -> Optional[float]:
    aggregate_forward_xy = unreal.Vector(0.0, 0.0, 0.0)
    has_forward = False
    fallback_yaw = None
    for rotation in rotations or ():
        yaw_deg = _camera_forward_yaw_from_rotation(rotation)
        if yaw_deg is None:
            continue
        if fallback_yaw is None:
            fallback_yaw = float(yaw_deg)
        yaw_rad = math.radians(float(yaw_deg))
        aggregate_forward_xy = unreal.Vector(
            float(aggregate_forward_xy.x) + math.cos(yaw_rad),
            float(aggregate_forward_xy.y) + math.sin(yaw_rad),
            0.0,
        )
        has_forward = True

    if has_forward and _vector_magnitude(aggregate_forward_xy) > 1e-3:
        return math.degrees(
            math.atan2(float(aggregate_forward_xy.y), float(aggregate_forward_xy.x))
        )
    return fallback_yaw


def _resolve_initial_camera_forward_yaw_deg(
    camera_rig: SpawnedCameraRig,
    config: EngineConfig,
) -> Optional[float]:
    if camera_rig is None:
        return None

    if camera_rig.base_poses:
        base_rotation = getattr(camera_rig.base_poses[0], "rotation", None)
        base_yaw = _camera_forward_yaw_from_rotation(base_rotation)
        if base_yaw is not None:
            return base_yaw

    stereo_indices = tuple(getattr(config.postprocess, "stereo_camera_indices", ()) or ())
    stereo_rotations = []
    if len(stereo_indices) == 2 and camera_rig.poses_by_camera:
        for camera_index in stereo_indices:
            if not (0 <= int(camera_index) < len(camera_rig.camera_names)):
                continue
            camera_name = camera_rig.camera_names[int(camera_index)]
            camera_poses = camera_rig.poses_by_camera.get(camera_name) or ()
            if camera_poses:
                stereo_rotations.append(getattr(camera_poses[0], "rotation", None))
        stereo_yaw = _aggregate_camera_forward_yaw(stereo_rotations)
        if stereo_yaw is not None:
            return stereo_yaw

    for camera_name in camera_rig.camera_names:
        camera_poses = camera_rig.poses_by_camera.get(camera_name) or ()
        if camera_poses:
            pose_yaw = _camera_forward_yaw_from_rotation(
                getattr(camera_poses[0], "rotation", None)
            )
            if pose_yaw is not None:
                return pose_yaw

    for camera_actor in getattr(camera_rig, "cameras", ()) or ():
        try:
            actor_yaw = _camera_forward_yaw_from_rotation(camera_actor.get_actor_rotation())
            if actor_yaw is not None:
                return actor_yaw
        except Exception:
            continue
    return None


def _camera_eye_level_score(elevation_deg: float, rig_cfg) -> float:
    preferred_elevation_deg = float(getattr(rig_cfg, "eye_level_preferred_elevation_deg", 0.0))
    soft_limit_deg = max(1.0, float(getattr(rig_cfg, "eye_level_soft_limit_deg", 45.0)))
    elevation_delta_deg = abs(float(elevation_deg) - preferred_elevation_deg)
    return max(0.0, 1.0 - (elevation_delta_deg / soft_limit_deg))


def _resolve_absolute_camera_z_limit_cm(actor, rig_cfg) -> Optional[float]:
    absolute_camera_z_max_cm = float(getattr(rig_cfg, "low_spawn_absolute_camera_z_max_cm", 0.0))
    spawn_height_tolerance_cm = max(0.0, float(getattr(rig_cfg, "low_spawn_height_tolerance_cm", 0.0)))
    if absolute_camera_z_max_cm <= 0.0 or spawn_height_tolerance_cm <= 0.0:
        return None

    try:
        actor_location = actor.get_actor_location()
    except Exception:
        return None

    reference_z_cm = float(getattr(rig_cfg, "low_spawn_reference_z_cm", 0.0))
    if abs(float(actor_location.z) - reference_z_cm) > spawn_height_tolerance_cm:
        return None

    return absolute_camera_z_max_cm


def _camera_x_range_cm(rig_cfg):
    min_x = getattr(rig_cfg, "camera_x_min_cm", None)
    max_x = getattr(rig_cfg, "camera_x_max_cm", None)
    if min_x is None and max_x is None:
        return None
    try:
        min_value = None if min_x is None else float(min_x)
        max_value = None if max_x is None else float(max_x)
    except Exception:
        return None
    if min_value is not None and max_value is not None and min_value > max_value:
        min_value, max_value = max_value, min_value
    return min_value, max_value


def _camera_x_range_error(location, rig_cfg) -> Optional[str]:
    camera_x_range = _camera_x_range_cm(rig_cfg)
    if camera_x_range is None or location is None:
        return None

    min_x, max_x = camera_x_range
    location_x = float(location.x)
    if min_x is not None and location_x < min_x:
        return f"camera x {location_x:.1f} cm below allowed min {min_x:.1f} cm"
    if max_x is not None and location_x > max_x:
        return f"camera x {location_x:.1f} cm above allowed max {max_x:.1f} cm"
    return None


def _sample_sorted_value_quantile(sorted_values: List[float], alpha: float) -> float:
    if not sorted_values:
        return 0.0

    alpha = max(0.0, min(1.0, float(alpha)))
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    position = alpha * float(len(sorted_values) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return float(sorted_values[lower_index])

    return _lerp_scalar(
        float(sorted_values[lower_index]),
        float(sorted_values[upper_index]),
        position - float(lower_index),
    )


def _trajectory_motion_axis_weights(rig_cfg) -> Tuple[float, float, float]:
    lateral_motion_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_lateral_motion_weight", 1.0)),
    )
    depth_motion_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_depth_motion_weight", 1.0)),
    )
    vertical_motion_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_vertical_motion_weight", 1.0)),
    )
    weight_sum = lateral_motion_weight + depth_motion_weight + vertical_motion_weight
    if weight_sum <= 1e-6:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (
        lateral_motion_weight / weight_sum,
        depth_motion_weight / weight_sum,
        vertical_motion_weight / weight_sum,
    )


def _trajectory_axis_motion_deltas(
    previous_candidate: _HemisphereCameraCandidate,
    candidate: _HemisphereCameraCandidate,
) -> Tuple[float, float, float]:
    return (
        abs(
            _signed_angle_delta_degrees(
                previous_candidate.azimuth_deg,
                candidate.azimuth_deg,
            )
        ),
        abs(float(candidate.distance_cm) - float(previous_candidate.distance_cm)),
        abs(float(candidate.elevation_deg) - float(previous_candidate.elevation_deg)),
    )


def _motion_axis_presence_score(axis_scores: Tuple[float, float, float], active_threshold: float = 0.18) -> float:
    active_axis_count = sum(1 for score in axis_scores if float(score) >= float(active_threshold))
    return float(active_axis_count) / float(len(axis_scores))


def _motion_axis_balance_score(axis_scores: Tuple[float, float, float], active_threshold: float = 0.18) -> float:
    active_scores = [float(score) for score in axis_scores if float(score) >= float(active_threshold)]
    if len(active_scores) < 2:
        return 0.0

    max_active_score = max(active_scores)
    if max_active_score <= 1e-6:
        return 0.0

    return max(0.0, min(active_scores) / max_active_score)


def _trajectory_motion_summary(
    candidate_path: List[_HemisphereCameraCandidate],
    rig_cfg,
) -> _TrajectoryMotionSummary:
    if not candidate_path:
        return _TrajectoryMotionSummary(
            axis_scores=(0.0, 0.0, 0.0),
            lateral_presence_score=0.0,
            lateral_share=0.0,
            orbit_mix_score=0.0,
            active_axis_count=0,
            start_azimuth_bucket=0,
            end_azimuth_bucket=0,
            lateral_direction_bucket=0,
            dominant_axis_index=0,
            lateral_share_bucket=0,
        )

    total_lateral_motion_deg = 0.0
    total_signed_lateral_motion_deg = 0.0
    total_depth_motion_cm = 0.0
    total_vertical_motion_deg = 0.0
    previous_candidate = candidate_path[0]

    for candidate in candidate_path[1:]:
        signed_lateral_delta_deg = _signed_angle_delta_degrees(
            previous_candidate.azimuth_deg,
            candidate.azimuth_deg,
        )
        total_signed_lateral_motion_deg += signed_lateral_delta_deg
        total_lateral_motion_deg += abs(signed_lateral_delta_deg)
        total_depth_motion_cm += abs(float(candidate.distance_cm) - float(previous_candidate.distance_cm))
        total_vertical_motion_deg += abs(float(candidate.elevation_deg) - float(previous_candidate.elevation_deg))
        previous_candidate = candidate

    step_count = float(max(len(candidate_path) - 1, 1))
    orbit_distance_range_cm = max(
        40.0,
        float(getattr(rig_cfg, "orbit_distance_max_cm", 500.0))
        - float(getattr(rig_cfg, "orbit_distance_min_cm", 100.0)),
    )
    orbit_elevation_range_deg = max(
        16.0,
        float(getattr(rig_cfg, "orbit_elevation_max_deg", 85.0))
        - float(getattr(rig_cfg, "orbit_elevation_min_deg", -85.0)),
    )
    lateral_reference_deg = max(
        6.0,
        float(getattr(rig_cfg, "azimuth_step_max_deg", 28.0)) * 0.52 * step_count,
    )
    depth_reference_cm = max(16.0, orbit_distance_range_cm * 0.10 * step_count)
    vertical_reference_deg = max(4.0, orbit_elevation_range_deg * 0.08 * step_count)

    axis_scores = (
        min(1.0, total_lateral_motion_deg / max(lateral_reference_deg, 1.0)),
        min(1.0, total_depth_motion_cm / max(depth_reference_cm, 1.0)),
        min(1.0, total_vertical_motion_deg / max(vertical_reference_deg, 1.0)),
    )
    axis_score_sum = sum(axis_scores)
    lateral_share = axis_scores[0] / axis_score_sum if axis_score_sum > 1e-6 else 0.0
    lateral_presence_score = min(1.0, axis_scores[0] / 0.36) if axis_scores[0] > 0.0 else 0.0
    orbit_mix_score = min(axis_scores[0], max(axis_scores[1], axis_scores[2]))
    active_axis_count = sum(1 for score in axis_scores if float(score) >= 0.18)
    dominant_axis_index = max(range(3), key=lambda index: axis_scores[index])
    direction_threshold_deg = max(4.0, lateral_reference_deg * 0.18)
    if total_signed_lateral_motion_deg > direction_threshold_deg:
        lateral_direction_bucket = 1
    elif total_signed_lateral_motion_deg < -direction_threshold_deg:
        lateral_direction_bucket = -1
    else:
        lateral_direction_bucket = 0

    if lateral_share >= 0.46:
        lateral_share_bucket = 2
    elif lateral_share >= 0.30:
        lateral_share_bucket = 1
    else:
        lateral_share_bucket = 0

    return _TrajectoryMotionSummary(
        axis_scores=axis_scores,
        lateral_presence_score=lateral_presence_score,
        lateral_share=lateral_share,
        orbit_mix_score=orbit_mix_score,
        active_axis_count=active_axis_count,
        start_azimuth_bucket=int(round(_wrap_degrees(float(candidate_path[0].azimuth_deg)) / 30.0)),
        end_azimuth_bucket=int(round(_wrap_degrees(float(candidate_path[-1].azimuth_deg)) / 30.0)),
        lateral_direction_bucket=lateral_direction_bucket,
        dominant_axis_index=dominant_axis_index,
        lateral_share_bucket=lateral_share_bucket,
    )


def _trajectory_motion_family_similarity(
    left_summary: _TrajectoryMotionSummary,
    right_summary: _TrajectoryMotionSummary,
) -> float:
    similarity = 0.0
    if left_summary.start_azimuth_bucket == right_summary.start_azimuth_bucket:
        similarity += 0.30
    if left_summary.end_azimuth_bucket == right_summary.end_azimuth_bucket:
        similarity += 0.24
    if (
        left_summary.lateral_direction_bucket != 0
        and left_summary.lateral_direction_bucket == right_summary.lateral_direction_bucket
    ):
        similarity += 0.16
    if left_summary.dominant_axis_index == right_summary.dominant_axis_index:
        similarity += 0.18
    if left_summary.lateral_share_bucket == right_summary.lateral_share_bucket:
        similarity += 0.12
    if left_summary.active_axis_count == right_summary.active_axis_count:
        similarity += 0.10
    return min(1.0, similarity)


def _trajectory_selection_diversity_adjustment(
    summary: _TrajectoryMotionSummary,
    selected_summaries: List[_TrajectoryMotionSummary],
    rig_cfg,
) -> float:
    if not selected_summaries:
        return 0.0

    family_diversity_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_selection_family_diversity_weight", 0.34)),
    )
    lateral_novelty_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_selection_lateral_novelty_weight", 0.18)),
    )
    azimuth_family_novelty_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_selection_azimuth_family_novelty_weight", 0.10)),
    )

    strongest_family_overlap = max(
        _trajectory_motion_family_similarity(summary, existing_summary)
        for existing_summary in selected_summaries
    )
    family_penalty = family_diversity_weight * strongest_family_overlap

    selected_mean_lateral_mix = (
        sum(
            ((existing_summary.lateral_presence_score * 0.65) + (existing_summary.orbit_mix_score * 0.35))
            for existing_summary in selected_summaries
        )
        / float(len(selected_summaries))
    )
    current_lateral_mix = (summary.lateral_presence_score * 0.65) + (summary.orbit_mix_score * 0.35)
    lateral_novelty_bonus = lateral_novelty_weight * max(
        0.0,
        current_lateral_mix - selected_mean_lateral_mix,
    )

    seen_azimuth_families = {
        (existing_summary.start_azimuth_bucket, existing_summary.end_azimuth_bucket)
        for existing_summary in selected_summaries
    }
    azimuth_family_bonus = (
        azimuth_family_novelty_weight
        if (summary.start_azimuth_bucket, summary.end_azimuth_bucket) not in seen_azimuth_families
        else 0.0
    )

    return family_penalty - lateral_novelty_bonus - azimuth_family_bonus


def _validate_subject_visibility_in_camera_frame(
    world,
    subject_points,
    camera_pose,
    rig_cfg,
    ignore_actors,
):
    if world is None or not subject_points:
        return None

    visible_point_count = 0
    visibility_trace_radius_cm = max(
        0.0,
        float(getattr(rig_cfg, "subject_visibility_trace_radius_cm", 0.0)),
    )
    trace_channel = _visibility_trace_channel()

    for point in subject_points:
        if visibility_trace_radius_cm > 1e-3:
            visibility_hit = unreal.SystemLibrary.sphere_trace_single(
                world,
                camera_pose.location,
                point,
                visibility_trace_radius_cm,
                trace_channel,
                True,
                ignore_actors,
                unreal.DrawDebugTrace.NONE,
                True,
            )
        else:
            visibility_hit = unreal.SystemLibrary.line_trace_single(
                world,
                camera_pose.location,
                point,
                trace_channel,
                True,
                ignore_actors,
                unreal.DrawDebugTrace.NONE,
                True,
            )

        if not _is_blocking_hit(visibility_hit):
            visible_point_count += 1

    min_visible_subject_points = max(
        0,
        int(getattr(rig_cfg, "min_visible_subject_points", 0)),
    )
    if visible_point_count < min_visible_subject_points:
        return (
            f"only {visible_point_count}/{len(subject_points)} subject points are visible "
            f"(minimum {min_visible_subject_points})"
        )

    visible_point_ratio = float(visible_point_count) / float(len(subject_points))
    min_visible_subject_point_ratio = max(
        0.0,
        min(1.0, float(getattr(rig_cfg, "min_visible_subject_point_ratio", 0.0))),
    )
    if visible_point_ratio < min_visible_subject_point_ratio:
        return (
            f"subject visibility ratio {visible_point_ratio:.3f} "
            f"is below minimum {min_visible_subject_point_ratio:.3f}"
        )

    return None


def _validate_edge_window_image_proxy(
    world,
    camera_pose,
    rig_cfg,
    ignore_actors,
    focal_length_mm: float,
) -> Optional[str]:
    if world is None or focal_length_mm <= 1e-3:
        return None

    trace_radius_cm = max(
        0.0,
        float(getattr(rig_cfg, "edge_window_image_proxy_trace_radius_cm", 1.5)),
    )
    max_hit_distance_cm = max(
        1.0,
        float(getattr(rig_cfg, "edge_window_image_proxy_max_hit_distance_cm", 90.0)),
    )
    subject_distance_ratio = max(
        0.1,
        min(1.0, float(getattr(rig_cfg, "edge_window_image_proxy_subject_distance_ratio", 0.60))),
    )
    center_fraction = max(
        0.1,
        min(1.0, float(getattr(rig_cfg, "edge_window_image_proxy_center_fraction", 0.36))),
    )
    min_blocked_rays = max(
        1,
        int(getattr(rig_cfg, "edge_window_image_proxy_min_blocked_rays", 4)),
    )
    require_center_hit = bool(
        getattr(rig_cfg, "edge_window_image_proxy_require_center_hit", True)
    )

    subject_distance_cm = unreal.MathLibrary.vector_distance(
        camera_pose.location,
        camera_pose.focus_point,
    )
    trace_distance_cm = min(max_hit_distance_cm, max(25.0, subject_distance_cm * subject_distance_ratio))
    if trace_distance_cm <= 1e-3:
        return None

    sample_points = (
        (0.0, 0.0),
        (-center_fraction, -center_fraction),
        (center_fraction, -center_fraction),
        (-center_fraction, center_fraction),
        (center_fraction, center_fraction),
    )

    blocked_ray_count = 0
    center_ray_blocked = False
    trace_channel = _visibility_trace_channel()

    for sample_index, (sample_x, sample_y) in enumerate(sample_points):
        ray_direction = _camera_image_plane_ray_direction(
            camera_pose.rotation,
            focal_length_mm,
            float(rig_cfg.sensor_width_mm),
            float(rig_cfg.sensor_height_mm),
            sample_x,
            sample_y,
        )
        if ray_direction is None:
            continue

        trace_end = unreal.Vector(
            float(camera_pose.location.x) + (float(ray_direction.x) * trace_distance_cm),
            float(camera_pose.location.y) + (float(ray_direction.y) * trace_distance_cm),
            float(camera_pose.location.z) + (float(ray_direction.z) * trace_distance_cm),
        )
        if trace_radius_cm > 1e-3:
            trace_hit = unreal.SystemLibrary.sphere_trace_single(
                world,
                camera_pose.location,
                trace_end,
                trace_radius_cm,
                trace_channel,
                True,
                ignore_actors,
                unreal.DrawDebugTrace.NONE,
                True,
            )
        else:
            trace_hit = unreal.SystemLibrary.line_trace_single(
                world,
                camera_pose.location,
                trace_end,
                trace_channel,
                True,
                ignore_actors,
                unreal.DrawDebugTrace.NONE,
                True,
            )

        if _is_blocking_hit(trace_hit):
            blocked_ray_count += 1
            if sample_index == 0:
                center_ray_blocked = True

    if blocked_ray_count < min_blocked_rays:
        return None
    if require_center_hit and not center_ray_blocked:
        return None

    return (
        "image proxy near-surface occlusion "
        f"({blocked_ray_count}/{len(sample_points)} center rays blocked within {trace_distance_cm:.1f} cm)"
    )


def _camera_image_plane_ray_direction(
    camera_rotation,
    focal_length_mm: float,
    sensor_width_mm: float,
    sensor_height_mm: float,
    normalized_x: float,
    normalized_y: float,
):
    forward = camera_rotation.get_forward_vector()
    right = camera_rotation.get_right_vector()
    up = camera_rotation.get_up_vector()
    sensor_half_width_mm = max(float(sensor_width_mm) * 0.5, 1e-4)
    sensor_half_height_mm = max(float(sensor_height_mm) * 0.5, 1e-4)
    direction = unreal.Vector(
        float(forward.x) * float(focal_length_mm)
        + float(right.x) * float(normalized_x) * sensor_half_width_mm
        + float(up.x) * float(normalized_y) * sensor_half_height_mm,
        float(forward.y) * float(focal_length_mm)
        + float(right.y) * float(normalized_x) * sensor_half_width_mm
        + float(up.y) * float(normalized_y) * sensor_half_height_mm,
        float(forward.z) * float(focal_length_mm)
        + float(right.z) * float(normalized_x) * sensor_half_width_mm
        + float(up.z) * float(normalized_y) * sensor_half_height_mm,
    )
    direction_magnitude = _vector_magnitude(direction)
    if direction_magnitude <= 1e-4:
        return None

    inverse_magnitude = 1.0 / direction_magnitude
    return unreal.Vector(
        float(direction.x) * inverse_magnitude,
        float(direction.y) * inverse_magnitude,
        float(direction.z) * inverse_magnitude,
    )


def _interpolate_camera_pose(
    start_pose: CameraRigPose,
    end_pose: CameraRigPose,
    frame: int,
    alpha: float,
) -> CameraRigPose:
    if alpha <= 0.0:
        return CameraRigPose(
            frame=frame,
            location=start_pose.location,
            rotation=start_pose.rotation,
            focus_point=start_pose.focus_point,
        )
    if alpha >= 1.0:
        return CameraRigPose(
            frame=frame,
            location=end_pose.location,
            rotation=end_pose.rotation,
            focus_point=end_pose.focus_point,
        )

    location = _lerp_vector(start_pose.location, end_pose.location, alpha)
    focus_point = _lerp_vector(start_pose.focus_point, end_pose.focus_point, alpha)
    rotation = unreal.MathLibrary.find_look_at_rotation(location, focus_point)
    return CameraRigPose(
        frame=frame,
        location=location,
        rotation=rotation,
        focus_point=focus_point,
    )


def _interpolate_camera_pose_sequence(
    key_poses: List[CameraRigPose],
    pose_index: int,
    frame: int,
    alpha: float,
    rig_cfg,
) -> CameraRigPose:
    start_pose = key_poses[pose_index]
    end_pose = key_poses[pose_index + 1]
    interpolation_mode = str(getattr(rig_cfg, "dense_interpolation_mode", "linear")).strip().lower()
    if interpolation_mode in ("", "linear", "lerp") or len(key_poses) < 3:
        return _interpolate_camera_pose(start_pose, end_pose, frame, alpha)

    previous_pose = key_poses[max(0, pose_index - 1)]
    next_pose = key_poses[min(len(key_poses) - 1, pose_index + 2)]
    tension = max(0.0, min(1.0, float(getattr(rig_cfg, "dense_interpolation_tension", 0.5))))
    if interpolation_mode in ("orbit_cubic", "orbit_curve", "curved_orbit", "orbit_arc"):
        return _interpolate_camera_pose_orbit_cubic(
            previous_pose,
            start_pose,
            end_pose,
            next_pose,
            frame,
            alpha,
            tension,
            rig_cfg,
        )

    location = _interpolate_pose_vector_cubic(
        previous_pose.location,
        start_pose.location,
        end_pose.location,
        next_pose.location,
        previous_pose.frame,
        start_pose.frame,
        end_pose.frame,
        next_pose.frame,
        alpha,
        tension,
    )
    focus_point = _interpolate_pose_vector_cubic(
        previous_pose.focus_point,
        start_pose.focus_point,
        end_pose.focus_point,
        next_pose.focus_point,
        previous_pose.frame,
        start_pose.frame,
        end_pose.frame,
        next_pose.frame,
        alpha,
        tension,
    )
    rotation = unreal.MathLibrary.find_look_at_rotation(location, focus_point)
    return CameraRigPose(
        frame=frame,
        location=location,
        rotation=rotation,
        focus_point=focus_point,
    )


def _interpolate_camera_pose_orbit_cubic(
    previous_pose: CameraRigPose,
    start_pose: CameraRigPose,
    end_pose: CameraRigPose,
    next_pose: CameraRigPose,
    frame: int,
    alpha: float,
    tension: float,
    rig_cfg,
) -> CameraRigPose:
    focus_point = _interpolate_pose_vector_cubic(
        previous_pose.focus_point,
        start_pose.focus_point,
        end_pose.focus_point,
        next_pose.focus_point,
        previous_pose.frame,
        start_pose.frame,
        end_pose.frame,
        next_pose.frame,
        alpha,
        tension,
    )
    cartesian_location = _interpolate_pose_vector_cubic(
        previous_pose.location,
        start_pose.location,
        end_pose.location,
        next_pose.location,
        previous_pose.frame,
        start_pose.frame,
        end_pose.frame,
        next_pose.frame,
        alpha,
        tension,
    )

    previous_orbit = _subtract_vectors(previous_pose.location, previous_pose.focus_point)
    start_orbit = _subtract_vectors(start_pose.location, start_pose.focus_point)
    end_orbit = _subtract_vectors(end_pose.location, end_pose.focus_point)
    next_orbit = _subtract_vectors(next_pose.location, next_pose.focus_point)

    start_direction = _normalize_vector_or_fallback(start_orbit, end_orbit)
    end_direction = _normalize_vector_or_fallback(end_orbit, start_direction)
    previous_direction = _normalize_vector_or_fallback(previous_orbit, start_direction)
    next_direction = _normalize_vector_or_fallback(next_orbit, end_direction)

    direction_tension = max(0.55, min(0.92, float(tension) + 0.12))
    interpolated_direction = _interpolate_pose_vector_cubic(
        previous_direction,
        start_direction,
        end_direction,
        next_direction,
        previous_pose.frame,
        start_pose.frame,
        end_pose.frame,
        next_pose.frame,
        alpha,
        direction_tension,
    )
    interpolated_direction = _normalize_vector_or_fallback(
        interpolated_direction,
        _lerp_vector(start_direction, end_direction, alpha),
    )

    radius_cm = _interpolate_pose_scalar_cubic(
        _vector_magnitude(previous_orbit),
        _vector_magnitude(start_orbit),
        _vector_magnitude(end_orbit),
        _vector_magnitude(next_orbit),
        previous_pose.frame,
        start_pose.frame,
        end_pose.frame,
        next_pose.frame,
        alpha,
        tension,
    )
    orbit_location = _add_vectors(
        focus_point,
        _scale_vector(interpolated_direction, radius_cm),
    )

    orbit_curve_blend = max(
        0.0,
        min(1.0, float(getattr(rig_cfg, "dense_orbit_curve_blend", 0.72))),
    )
    location = _lerp_vector(cartesian_location, orbit_location, orbit_curve_blend)
    rotation = unreal.MathLibrary.find_look_at_rotation(location, focus_point)
    return CameraRigPose(
        frame=frame,
        location=location,
        rotation=rotation,
        focus_point=focus_point,
    )


def _interpolate_pose_vector_cubic(
    previous_point,
    start_point,
    end_point,
    next_point,
    previous_frame: int,
    start_frame: int,
    end_frame: int,
    next_frame: int,
    alpha: float,
    tension: float,
):
    start_tangent = _compute_cardinal_tangent(
        previous_point,
        end_point,
        previous_frame,
        end_frame,
        float(end_frame) - float(start_frame),
        tension,
    )
    end_tangent = _compute_cardinal_tangent(
        start_point,
        next_point,
        start_frame,
        next_frame,
        float(end_frame) - float(start_frame),
        tension,
    )
    interpolated = _cubic_hermite_vector(
        start_point,
        end_point,
        start_tangent,
        end_tangent,
        alpha,
    )
    return _clamp_vector_to_control_bounds(
        interpolated,
        (previous_point, start_point, end_point, next_point),
    )


def _interpolate_pose_scalar_cubic(
    previous_value: float,
    start_value: float,
    end_value: float,
    next_value: float,
    previous_frame: int,
    start_frame: int,
    end_frame: int,
    next_frame: int,
    alpha: float,
    tension: float,
) -> float:
    start_tangent = _compute_cardinal_tangent_scalar(
        previous_value,
        end_value,
        previous_frame,
        end_frame,
        float(end_frame) - float(start_frame),
        tension,
    )
    end_tangent = _compute_cardinal_tangent_scalar(
        start_value,
        next_value,
        start_frame,
        next_frame,
        float(end_frame) - float(start_frame),
        tension,
    )
    interpolated = _cubic_hermite_scalar(
        start_value,
        end_value,
        start_tangent,
        end_tangent,
        alpha,
    )
    min_control = min(float(previous_value), float(start_value), float(end_value), float(next_value))
    max_control = max(float(previous_value), float(start_value), float(end_value), float(next_value))
    return max(min_control, min(max_control, interpolated))


def _compute_cardinal_tangent(
    previous_point,
    next_point,
    previous_frame: int,
    next_frame: int,
    segment_span: float,
    tension: float,
):
    frame_span = max(1.0, float(next_frame) - float(previous_frame))
    local_segment_span = max(1.0, float(segment_span))
    tangent_scale = 0.5 * (1.0 - float(tension)) * (local_segment_span / frame_span)
    return unreal.Vector(
        (float(next_point.x) - float(previous_point.x)) * tangent_scale,
        (float(next_point.y) - float(previous_point.y)) * tangent_scale,
        (float(next_point.z) - float(previous_point.z)) * tangent_scale,
    )


def _compute_cardinal_tangent_scalar(
    previous_value: float,
    next_value: float,
    previous_frame: int,
    next_frame: int,
    segment_span: float,
    tension: float,
) -> float:
    frame_span = max(1.0, float(next_frame) - float(previous_frame))
    local_segment_span = max(1.0, float(segment_span))
    tangent_scale = 0.5 * (1.0 - float(tension)) * (local_segment_span / frame_span)
    return (float(next_value) - float(previous_value)) * tangent_scale


def _cubic_hermite_vector(start_point, end_point, start_tangent, end_tangent, alpha: float):
    alpha = max(0.0, min(1.0, float(alpha)))
    alpha_sq = alpha * alpha
    alpha_cu = alpha_sq * alpha
    h00 = (2.0 * alpha_cu) - (3.0 * alpha_sq) + 1.0
    h10 = alpha_cu - (2.0 * alpha_sq) + alpha
    h01 = (-2.0 * alpha_cu) + (3.0 * alpha_sq)
    h11 = alpha_cu - alpha_sq
    return unreal.Vector(
        (h00 * float(start_point.x))
        + (h10 * float(start_tangent.x))
        + (h01 * float(end_point.x))
        + (h11 * float(end_tangent.x)),
        (h00 * float(start_point.y))
        + (h10 * float(start_tangent.y))
        + (h01 * float(end_point.y))
        + (h11 * float(end_tangent.y)),
        (h00 * float(start_point.z))
        + (h10 * float(start_tangent.z))
        + (h01 * float(end_point.z))
        + (h11 * float(end_tangent.z)),
    )


def _cubic_hermite_scalar(start_value: float, end_value: float, start_tangent: float, end_tangent: float, alpha: float):
    alpha = max(0.0, min(1.0, float(alpha)))
    alpha_sq = alpha * alpha
    alpha_cu = alpha_sq * alpha
    h00 = (2.0 * alpha_cu) - (3.0 * alpha_sq) + 1.0
    h10 = alpha_cu - (2.0 * alpha_sq) + alpha
    h01 = (-2.0 * alpha_cu) + (3.0 * alpha_sq)
    h11 = alpha_cu - alpha_sq
    return (
        (h00 * float(start_value))
        + (h10 * float(start_tangent))
        + (h01 * float(end_value))
        + (h11 * float(end_tangent))
    )


def _clamp_vector_to_control_bounds(value, control_points) -> object:
    min_x = min(float(point.x) for point in control_points)
    min_y = min(float(point.y) for point in control_points)
    min_z = min(float(point.z) for point in control_points)
    max_x = max(float(point.x) for point in control_points)
    max_y = max(float(point.y) for point in control_points)
    max_z = max(float(point.z) for point in control_points)
    return unreal.Vector(
        max(min_x, min(max_x, float(value.x))),
        max(min_y, min(max_y, float(value.y))),
        max(min_z, min(max_z, float(value.z))),
    )


def _add_vectors(left, right):
    return unreal.Vector(
        float(left.x) + float(right.x),
        float(left.y) + float(right.y),
        float(left.z) + float(right.z),
    )


def _scale_vector(vector, scalar: float):
    return unreal.Vector(
        float(vector.x) * float(scalar),
        float(vector.y) * float(scalar),
        float(vector.z) * float(scalar),
    )


def _normalize_vector_or_fallback(vector, fallback=None):
    magnitude = _vector_magnitude(vector)
    if magnitude > 1e-4:
        return unreal.Vector(
            float(vector.x) / magnitude,
            float(vector.y) / magnitude,
            float(vector.z) / magnitude,
        )

    if fallback is not None:
        fallback_magnitude = _vector_magnitude(fallback)
        if fallback_magnitude > 1e-4:
            return unreal.Vector(
                float(fallback.x) / fallback_magnitude,
                float(fallback.y) / fallback_magnitude,
                float(fallback.z) / fallback_magnitude,
            )

    return unreal.Vector(1.0, 0.0, 0.0)


def _lerp_vector(start, end, alpha: float):
    return unreal.Vector(
        _lerp_scalar(start.x, end.x, alpha),
        _lerp_scalar(start.y, end.y, alpha),
        _lerp_scalar(start.z, end.z, alpha),
    )


def _lerp_scalar(start: float, end: float, alpha: float) -> float:
    return float(start) + ((float(end) - float(start)) * float(alpha))


def _smoothstep(alpha: float) -> float:
    alpha = max(0.0, min(1.0, float(alpha)))
    return alpha * alpha * (3.0 - (2.0 * alpha))


def _iter_camera_candidate_sampling_profiles(rig_cfg):
    yield "default", rig_cfg

    yield "relaxed_framing", replace(
        rig_cfg,
        min_subject_projected_width_ratio=min(
            float(getattr(rig_cfg, "min_subject_projected_width_ratio", 0.05)),
            0.032,
        ),
        min_subject_projected_height_ratio=min(
            float(getattr(rig_cfg, "min_subject_projected_height_ratio", 0.18)),
            0.12,
        ),
        min_visible_subject_points=min(
            int(getattr(rig_cfg, "min_visible_subject_points", 3)),
            2,
        ),
        min_visible_subject_point_ratio=min(
            float(getattr(rig_cfg, "min_visible_subject_point_ratio", 0.35)),
            0.22,
        ),
        subject_visibility_trace_radius_cm=min(
            float(getattr(rig_cfg, "subject_visibility_trace_radius_cm", 2.5)),
            1.25,
        ),
        camera_los_trace_radius_cm=min(
            float(getattr(rig_cfg, "camera_los_trace_radius_cm", 2.0)),
            1.0,
        ),
        camera_shell_trace_radius_cm=min(
            float(getattr(rig_cfg, "camera_shell_trace_radius_cm", 10.0)),
            8.0,
        ),
        min_subject_distance_cm=min(
            float(getattr(rig_cfg, "min_subject_distance_cm", 180.0)),
            150.0,
        ),
        hemisphere_azimuth_sample_count=max(
            int(getattr(rig_cfg, "hemisphere_azimuth_sample_count", 32)),
            40,
        ),
        hemisphere_distance_sample_count=max(
            int(getattr(rig_cfg, "hemisphere_distance_sample_count", 4)),
            5,
        ),
        sphere_elevation_sample_count=max(
            int(getattr(rig_cfg, "sphere_elevation_sample_count", 9)),
            11,
        ),
    )

    yield "relaxed_visibility", replace(
        rig_cfg,
        min_subject_projected_width_ratio=min(
            float(getattr(rig_cfg, "min_subject_projected_width_ratio", 0.05)),
            0.024,
        ),
        min_subject_projected_height_ratio=min(
            float(getattr(rig_cfg, "min_subject_projected_height_ratio", 0.18)),
            0.09,
        ),
        min_visible_subject_points=min(
            int(getattr(rig_cfg, "min_visible_subject_points", 3)),
            1,
        ),
        min_visible_subject_point_ratio=min(
            float(getattr(rig_cfg, "min_visible_subject_point_ratio", 0.35)),
            0.12,
        ),
        subject_visibility_trace_radius_cm=0.0,
        camera_los_trace_radius_cm=0.0,
        camera_shell_trace_radius_cm=min(
            float(getattr(rig_cfg, "camera_shell_trace_radius_cm", 10.0)),
            6.0,
        ),
        min_subject_distance_cm=min(
            float(getattr(rig_cfg, "min_subject_distance_cm", 180.0)),
            130.0,
        ),
        hemisphere_azimuth_sample_count=max(
            int(getattr(rig_cfg, "hemisphere_azimuth_sample_count", 32)),
            48,
        ),
        hemisphere_distance_sample_count=max(
            int(getattr(rig_cfg, "hemisphere_distance_sample_count", 4)),
            6,
        ),
        sphere_elevation_sample_count=max(
            int(getattr(rig_cfg, "sphere_elevation_sample_count", 9)),
            13,
        ),
    )

    yield "bootstrap_render", replace(
        rig_cfg,
        scale_orbit_distance_with_focal_length=False,
        focal_length_min_mm=min(
            float(getattr(rig_cfg, "focal_length_min_mm", 18.0)),
            16.0,
        ),
        focal_length_max_mm=min(
            float(getattr(rig_cfg, "focal_length_max_mm", 85.0)),
            32.0,
        ),
        min_subject_projected_width_ratio=min(
            float(getattr(rig_cfg, "min_subject_projected_width_ratio", 0.05)),
            0.008,
        ),
        min_subject_projected_height_ratio=min(
            float(getattr(rig_cfg, "min_subject_projected_height_ratio", 0.18)),
            0.040,
        ),
        min_visible_subject_points=0,
        min_visible_subject_point_ratio=0.0,
        subject_visibility_trace_radius_cm=0.0,
        camera_los_trace_radius_cm=0.0,
        camera_shell_trace_radius_cm=min(
            float(getattr(rig_cfg, "camera_shell_trace_radius_cm", 10.0)),
            5.0,
        ),
        min_subject_distance_cm=min(
            float(getattr(rig_cfg, "min_subject_distance_cm", 180.0)),
            70.0,
        ),
        subject_framing_margin_ratio=min(
            float(getattr(rig_cfg, "subject_framing_margin_ratio", 0.08)),
            0.03,
        ),
        subject_framing_bottom_margin_ratio=min(
            float(getattr(rig_cfg, "subject_framing_bottom_margin_ratio", 0.02)),
            0.01,
        ),
        hemisphere_azimuth_sample_count=max(
            int(getattr(rig_cfg, "hemisphere_azimuth_sample_count", 32)),
            56,
        ),
        hemisphere_distance_sample_count=max(
            int(getattr(rig_cfg, "hemisphere_distance_sample_count", 4)),
            8,
        ),
        sphere_elevation_sample_count=max(
            int(getattr(rig_cfg, "sphere_elevation_sample_count", 9)),
            15,
        ),
    )


def _classify_candidate_rejection_reason(reason: str) -> str:
    reason = str(reason)
    if reason.startswith("subject depth"):
        return "framing_depth"
    if reason.startswith("projected point"):
        return "framing_core_window"
    if "projected width ratio" in reason:
        return "framing_scale_width"
    if "projected height ratio" in reason:
        return "framing_scale_height"
    if reason.startswith("only "):
        return "visibility_visible_points"
    if "visibility ratio" in reason:
        return "visibility_ratio"
    if "camera too close" in reason:
        return "safety_distance"
    if "line of sight blocked" in reason:
        return "safety_los_blocked"
    if "body overlaps environment" in reason:
        return "safety_body_overlap"
    if "motion corridor blocked" in reason:
        return "safety_motion_corridor"
    return reason


def _framing_error_prefers_closer_distance(reason: Optional[str]) -> bool:
    reason = str(reason or "")
    return "projected width ratio" in reason or "projected height ratio" in reason


def _framing_error_prefers_farther_distance(reason: Optional[str]) -> bool:
    reason = str(reason or "")
    return (
        reason.startswith("subject depth")
        or "falls outside the safe frame window" in reason
    )


def _record_rejection_count(rejection_counts: dict, reason: str) -> None:
    reason_key = _classify_candidate_rejection_reason(reason)
    rejection_counts[reason_key] = int(rejection_counts.get(reason_key, 0)) + 1


def _format_candidate_rejection_counts(rejection_counts: dict, limit: int = 6) -> str:
    if not rejection_counts:
        return "none"
    sorted_counts = sorted(
        rejection_counts.items(),
        key=lambda entry: (-int(entry[1]), str(entry[0])),
    )
    return ", ".join(
        f"{reason}={count}"
        for reason, count in sorted_counts[: max(1, int(limit))]
    )


def _format_candidate_rejection_summaries(profile_summaries) -> str:
    if not profile_summaries:
        return "none"
    return " | ".join(
        f"{profile_name}: samples={sample_count}, kept={kept_count}, rejected[{_format_candidate_rejection_counts(rejection_counts)}]"
        for profile_name, sample_count, kept_count, rejection_counts in profile_summaries
    )


def _should_log_candidate_rejection_summary(scene_label: str, frame: int) -> bool:
    key = (str(scene_label), int(frame))
    log_count = int(_CAMERA_REJECTION_STATS_LOG_COUNTS.get(key, 0)) + 1
    _CAMERA_REJECTION_STATS_LOG_COUNTS[key] = log_count
    return log_count <= 3 or log_count in {5, 10, 20, 50, 100}


def _log_candidate_rejection_summary(scene_label: str, frame: int, profile_summaries) -> None:
    if not _should_log_candidate_rejection_summary(scene_label, frame):
        return
    unreal.log_warning(
        "[DatasetEngine] Sphere camera rejection summary "
        f"for {scene_label} frame {frame}: {_format_candidate_rejection_summaries(profile_summaries)}"
    )


def _camera_motion_preference_for_attempt(rig_cfg, rig_attempt: int) -> float:
    base_preference = max(
        0.0,
        min(1.0, float(getattr(rig_cfg, "large_motion_preference", 0.72))),
    )
    attempt_index = max(1, int(rig_attempt))
    if attempt_index <= 1:
        return base_preference

    softened_preference = base_preference - ((attempt_index - 1) * 0.08)
    return max(0.18, softened_preference)


def _sample_prefer_large_value(rng, min_value: float, max_value: float, preference: float) -> float:
    min_value = float(min_value)
    max_value = float(max_value)
    if max_value <= min_value:
        return min_value

    preference = max(0.0, min(1.0, float(preference)))
    exponent = _lerp_scalar(1.0, 0.38, preference)
    alpha = math.pow(rng.random(), exponent)
    return _lerp_scalar(min_value, max_value, alpha)


def _sample_biased_signed_offset_cm(rng, magnitude_cm: float, preference: float) -> float:
    magnitude_cm = abs(float(magnitude_cm))
    if magnitude_cm <= 1e-3:
        return 0.0

    sampled_magnitude_cm = _sample_prefer_large_value(rng, 0.0, magnitude_cm, preference)
    return sampled_magnitude_cm if rng.random() >= 0.5 else -sampled_magnitude_cm


def _rotation_axis_delta_degrees(previous_value: float, current_value: float) -> float:
    delta = (float(current_value) - float(previous_value) + 180.0) % 360.0
    delta -= 180.0
    return abs(delta)


def _signed_angle_delta_degrees(previous_value: float, current_value: float) -> float:
    delta = (float(current_value) - float(previous_value) + 180.0) % 360.0
    delta -= 180.0
    return delta


def _camera_pose_translation_cm(previous_pose, current_pose) -> float:
    return float(unreal.MathLibrary.vector_distance(previous_pose.location, current_pose.location))


def _camera_pose_yaw_pitch_deltas_deg(previous_pose, current_pose) -> Tuple[float, float]:
    return (
        float(_rotation_axis_delta_degrees(previous_pose.rotation.yaw, current_pose.rotation.yaw)),
        float(_rotation_axis_delta_degrees(previous_pose.rotation.pitch, current_pose.rotation.pitch)),
    )


def _camera_pose_hemisphere_delta_deg(previous_pose, current_pose) -> float:
    previous_vector = unreal.Vector(
        float(previous_pose.location.x) - float(previous_pose.focus_point.x),
        float(previous_pose.location.y) - float(previous_pose.focus_point.y),
        float(previous_pose.location.z) - float(previous_pose.focus_point.z),
    )
    current_vector = unreal.Vector(
        float(current_pose.location.x) - float(current_pose.focus_point.x),
        float(current_pose.location.y) - float(current_pose.focus_point.y),
        float(current_pose.location.z) - float(current_pose.focus_point.z),
    )
    previous_magnitude = math.sqrt(
        (float(previous_vector.x) * float(previous_vector.x))
        + (float(previous_vector.y) * float(previous_vector.y))
        + (float(previous_vector.z) * float(previous_vector.z))
    )
    current_magnitude = math.sqrt(
        (float(current_vector.x) * float(current_vector.x))
        + (float(current_vector.y) * float(current_vector.y))
        + (float(current_vector.z) * float(current_vector.z))
    )
    if previous_magnitude <= 1e-4 or current_magnitude <= 1e-4:
        return 0.0

    alignment = (
        (float(previous_vector.x) * float(current_vector.x))
        + (float(previous_vector.y) * float(current_vector.y))
        + (float(previous_vector.z) * float(current_vector.z))
    ) / (previous_magnitude * current_magnitude)
    alignment = max(-1.0, min(1.0, alignment))
    return float(math.degrees(math.acos(alignment)))


def _camera_pose_rotation_delta_deg(previous_pose, current_pose) -> float:
    previous_forward = previous_pose.rotation.get_forward_vector()
    current_forward = current_pose.rotation.get_forward_vector()
    previous_magnitude = math.sqrt(
        (float(previous_forward.x) * float(previous_forward.x))
        + (float(previous_forward.y) * float(previous_forward.y))
        + (float(previous_forward.z) * float(previous_forward.z))
    )
    current_magnitude = math.sqrt(
        (float(current_forward.x) * float(current_forward.x))
        + (float(current_forward.y) * float(current_forward.y))
        + (float(current_forward.z) * float(current_forward.z))
    )
    if previous_magnitude <= 1e-4 or current_magnitude <= 1e-4:
        return 0.0

    alignment = (
        (float(previous_forward.x) * float(current_forward.x))
        + (float(previous_forward.y) * float(current_forward.y))
        + (float(previous_forward.z) * float(current_forward.z))
    ) / (previous_magnitude * current_magnitude)
    alignment = max(-1.0, min(1.0, alignment))
    return float(math.degrees(math.acos(alignment)))


def _camera_pose_sequence_motion_validation_error(
    poses,
    rig_cfg,
    validate_min_keyframe_translation: bool = False,
    validate_keyframe_similarity: bool = False,
) -> Optional[str]:
    if not poses or len(poses) < 2:
        return None

    min_keyframe_translation_cm = max(
        0.0,
        float(getattr(rig_cfg, "min_keyframe_translation_cm", 0.0)),
    )
    min_trajectory_path_length_cm = max(
        0.0,
        float(getattr(rig_cfg, "min_trajectory_path_length_cm", 0.0)),
    )
    min_trajectory_orientation_delta_deg = max(
        0.0,
        float(getattr(rig_cfg, "min_trajectory_orientation_delta_deg", 0.0)),
    )
    max_trajectory_hemisphere_angle_deg = max(
        0.0,
        float(getattr(rig_cfg, "max_trajectory_hemisphere_angle_deg", 0.0)),
    )
    max_start_end_rotation_delta_deg = max(
        0.0,
        float(getattr(rig_cfg, "max_start_end_rotation_delta_deg", 0.0)),
    )

    total_translation_cm = 0.0
    total_yaw_delta_deg = 0.0
    total_pitch_delta_deg = 0.0
    previous_pose = poses[0]

    for pose_index, pose in enumerate(poses[1:], start=1):
        translation_cm = _camera_pose_translation_cm(previous_pose, pose)
        yaw_delta_deg, pitch_delta_deg = _camera_pose_yaw_pitch_deltas_deg(previous_pose, pose)

        if validate_min_keyframe_translation and translation_cm < min_keyframe_translation_cm:
            return (
                "camera keyframe translation too small "
                f"between frames {previous_pose.frame}->{pose.frame}: "
                f"{translation_cm:.2f} cm < {min_keyframe_translation_cm:.2f} cm"
            )

        total_translation_cm += translation_cm
        total_yaw_delta_deg += yaw_delta_deg
        total_pitch_delta_deg += pitch_delta_deg
        previous_pose = pose

    if total_translation_cm < min_trajectory_path_length_cm:
        return (
            "camera trajectory path too short: "
            f"{total_translation_cm:.2f} cm < {min_trajectory_path_length_cm:.2f} cm"
        )

    total_orientation_delta_deg = total_yaw_delta_deg + total_pitch_delta_deg
    if total_orientation_delta_deg < min_trajectory_orientation_delta_deg:
        return (
            "camera trajectory rotation changed too little: "
            f"yaw={total_yaw_delta_deg:.2f} deg, pitch={total_pitch_delta_deg:.2f} deg, "
            f"combined={total_orientation_delta_deg:.2f} deg < {min_trajectory_orientation_delta_deg:.2f} deg"
        )

    if max_trajectory_hemisphere_angle_deg > 0.0:
        max_pairwise_hemisphere_angle_deg = 0.0
        for first_index in range(len(poses) - 1):
            first_pose = poses[first_index]
            for second_pose in poses[first_index + 1:]:
                max_pairwise_hemisphere_angle_deg = max(
                    max_pairwise_hemisphere_angle_deg,
                    _camera_pose_hemisphere_delta_deg(first_pose, second_pose),
                )

        if max_pairwise_hemisphere_angle_deg > max_trajectory_hemisphere_angle_deg:
            return (
                "camera trajectory hemisphere span too wide: "
                f"{max_pairwise_hemisphere_angle_deg:.2f} deg > "
                f"{max_trajectory_hemisphere_angle_deg:.2f} deg"
            )

    if max_start_end_rotation_delta_deg > 0.0:
        start_end_rotation_delta_deg = _camera_pose_rotation_delta_deg(poses[0], poses[-1])
        if start_end_rotation_delta_deg > max_start_end_rotation_delta_deg:
            return (
                "camera start/end rotation changed too much: "
                f"{start_end_rotation_delta_deg:.2f} deg > "
                f"{max_start_end_rotation_delta_deg:.2f} deg"
            )

    if not validate_keyframe_similarity or len(poses) < 3:
        return None

    max_similar_keyframe_translation_cm = max(
        0.0,
        float(getattr(rig_cfg, "max_similar_keyframe_translation_cm", 0.0)),
    )
    max_similar_keyframe_yaw_delta_deg = max(
        0.0,
        float(getattr(rig_cfg, "max_similar_keyframe_yaw_delta_deg", 0.0)),
    )
    max_similar_keyframe_pitch_delta_deg = max(
        0.0,
        float(getattr(rig_cfg, "max_similar_keyframe_pitch_delta_deg", 0.0)),
    )

    if (
        max_similar_keyframe_translation_cm <= 0.0
        and max_similar_keyframe_yaw_delta_deg <= 0.0
        and max_similar_keyframe_pitch_delta_deg <= 0.0
    ):
        return None

    max_pairwise_translation_cm = 0.0
    max_pairwise_yaw_delta_deg = 0.0
    max_pairwise_pitch_delta_deg = 0.0
    for first_index in range(len(poses) - 1):
        first_pose = poses[first_index]
        for second_pose in poses[first_index + 1:]:
            max_pairwise_translation_cm = max(
                max_pairwise_translation_cm,
                _camera_pose_translation_cm(first_pose, second_pose),
            )
            yaw_delta_deg, pitch_delta_deg = _camera_pose_yaw_pitch_deltas_deg(first_pose, second_pose)
            max_pairwise_yaw_delta_deg = max(max_pairwise_yaw_delta_deg, yaw_delta_deg)
            max_pairwise_pitch_delta_deg = max(max_pairwise_pitch_delta_deg, pitch_delta_deg)

    if (
        max_pairwise_translation_cm <= max_similar_keyframe_translation_cm
        and max_pairwise_yaw_delta_deg <= max_similar_keyframe_yaw_delta_deg
        and max_pairwise_pitch_delta_deg <= max_similar_keyframe_pitch_delta_deg
    ):
        return (
            "camera key poses are too similar across the trajectory: "
            f"max translation={max_pairwise_translation_cm:.2f} cm, "
            f"max yaw={max_pairwise_yaw_delta_deg:.2f} deg, "
            f"max pitch={max_pairwise_pitch_delta_deg:.2f} deg"
        )

    return None


def _generate_base_camera_trajectories(
    world,
    character: SpawnedCharacter,
    scene_label: str,
    rng,
    config: EngineConfig,
    focal_length_mm: float,
) -> List[_TrajectoryVariant]:
    keyframe_candidate_sets = _build_keyframe_camera_candidate_sets(
        world,
        character,
        scene_label,
        rng,
        config,
        focal_length_mm,
    )
    return _generate_candidate_trajectory_paths(
        keyframe_candidate_sets,
        rng,
        config,
    )


def _normalized_camera_anchor_frames(config: EngineConfig) -> Tuple[int, ...]:
    start_frame = int(config.sequence.start_frame)
    end_frame = int(config.sequence.end_frame)
    normalized_frames = []
    seen_frames = set()

    for raw_frame in tuple(getattr(config.sequence, "key_frames", ()) or ()):
        frame = max(start_frame, min(end_frame, int(raw_frame)))
        if frame in seen_frames:
            continue
        seen_frames.add(frame)
        normalized_frames.append(frame)

    if not normalized_frames:
        if start_frame == end_frame:
            return (start_frame,)
        return (start_frame, end_frame)

    normalized_frames.sort()
    if normalized_frames[0] != start_frame:
        normalized_frames.insert(0, start_frame)
    if normalized_frames[-1] != end_frame:
        normalized_frames.append(end_frame)
    return tuple(normalized_frames)


def _rebased_output_anchor_frames(source_frames: List[int], config: EngineConfig) -> List[int]:
    if not source_frames:
        return []

    start_frame = int(config.sequence.start_frame)
    end_frame = int(config.sequence.end_frame)
    if len(source_frames) == 1:
        return [start_frame]

    output_frames: List[int] = []
    total_span = max(0, end_frame - start_frame)
    for source_index in range(len(source_frames)):
        if source_index == 0:
            output_frame = start_frame
        elif source_index == len(source_frames) - 1:
            output_frame = end_frame
        else:
            output_frame = int(round(start_frame + ((total_span * source_index) / float(len(source_frames) - 1))))

        if output_frames:
            output_frame = max(output_frame, output_frames[-1] + 1)

        remaining_frames = len(source_frames) - source_index - 1
        output_frame = min(output_frame, end_frame - remaining_frames)
        output_frames.append(output_frame)

    return output_frames


def _build_keyframe_camera_candidate_sets(
    world,
    character: SpawnedCharacter,
    scene_label: str,
    rng,
    config: EngineConfig,
    focal_length_mm: float,
) -> List[List[_HemisphereCameraCandidate]]:
    rig_cfg = config.camera_rig
    source_anchor_frames = list(_normalized_camera_anchor_frames(config))
    minimum_anchor_count = 2
    start_anchor_index = 0

    try:
        while start_anchor_index < len(source_anchor_frames):
            active_source_frames = source_anchor_frames[start_anchor_index:]
            if len(active_source_frames) < minimum_anchor_count:
                break

            output_anchor_frames = _rebased_output_anchor_frames(active_source_frames, config)
            keyframe_candidate_sets: List[List[_HemisphereCameraCandidate]] = []
            failed_anchor_offset = None

            for anchor_offset, (source_frame, output_frame) in enumerate(
                zip(active_source_frames, output_anchor_frames)
            ):
                sample_time_seconds = _animation_time_for_sequence_frame(character, source_frame, config)
                _apply_preview_animation_pose(
                    character.skeletal_mesh_component,
                    character.animation_asset,
                    sample_time_seconds,
                )
                focus_point = _compute_focus_point(character.actor)
                sampling_center = _compute_camera_sampling_center(character.actor, rig_cfg)
                subject_points, core_subject_points = _collect_subject_projection_point_sets(
                    character.actor,
                    character.skeletal_mesh_component,
                    rig_cfg,
                )
                frame_candidates = _sample_hemisphere_camera_candidates_for_frame(
                    world,
                    character,
                    scene_label,
                    output_frame,
                    sampling_center,
                    focus_point,
                    subject_points,
                    core_subject_points,
                    rng,
                    rig_cfg,
                    focal_length_mm,
                    source_frame=source_frame,
                )
                if not frame_candidates:
                    failed_anchor_offset = anchor_offset
                    break
                keyframe_candidate_sets.append(frame_candidates)

            if failed_anchor_offset is None:
                if start_anchor_index > 0:
                    unreal.log_warning(
                        "[DatasetEngine] Camera anchor sampling rebased "
                        f"{scene_label} to source frame {active_source_frames[0]} "
                        f"after dropping earlier invalid anchors."
                    )
                return keyframe_candidate_sets

            failed_source_frame = active_source_frames[failed_anchor_offset]
            unreal.log_warning(
                "[DatasetEngine] Camera anchor frame "
                f"{failed_source_frame} had no legal candidates for {scene_label}; "
                "dropping anchors through that frame and rebasing the remaining anchor set."
            )
            start_anchor_index += failed_anchor_offset + 1
    finally:
        _apply_preview_animation_pose(
            character.skeletal_mesh_component,
            character.animation_asset,
            0.0,
        )

    raise RuntimeError(
        "[DatasetEngine] Failed to sample a legal rebased camera anchor set "
        f"for {scene_label} from anchor frames {tuple(source_anchor_frames)}."
    )


def _sample_hemisphere_camera_candidates_for_frame(
    world,
    character: SpawnedCharacter,
    scene_label: str,
    frame: int,
    sampling_center,
    focus_point,
    subject_points,
    core_subject_points,
    rng,
    rig_cfg,
    focal_length_mm: float,
    source_frame: Optional[int] = None,
) -> List[_HemisphereCameraCandidate]:
    ignore_actors = [character.actor]
    profile_summaries = []
    logged_frame = int(frame if source_frame is None else source_frame)
    subject_facing_vector = _estimate_subject_facing_vector(
        character.actor,
        character.skeletal_mesh_component,
    )

    for profile_name, active_rig_cfg in _iter_camera_candidate_sampling_profiles(rig_cfg):
        absolute_camera_z_max_cm = _resolve_absolute_camera_z_limit_cm(character.actor, active_rig_cfg)
        orbit_distance_min_cm, orbit_distance_max_cm, _ = _resolve_orbit_distance_params(
            active_rig_cfg,
            focal_length_mm,
        )
        azimuth_values = _build_hemisphere_azimuth_values(active_rig_cfg)
        distance_values = _build_hemisphere_axis_values(
            orbit_distance_min_cm,
            orbit_distance_max_cm,
            int(getattr(active_rig_cfg, "hemisphere_distance_sample_count", 4)),
        )
        elevation_values = _build_sphere_elevation_values(active_rig_cfg)

        # Enforce orbit height limits: estimate the character base Z from the
        # sampling center and focus point, then compute the minimum camera Z.
        _fp_z = float(focus_point.z)
        _sc_z = float(sampling_center.z)
        _est_bounds_extent_z = max(40.0, (_fp_z - _sc_z) / 0.55) if _fp_z > _sc_z else 85.0
        _est_character_base_z = _sc_z - _est_bounds_extent_z
        _orbit_height_min_cm = max(0.0, float(getattr(active_rig_cfg, "orbit_height_min_cm", 20.0)))
        _orbit_height_max_cm = max(_orbit_height_min_cm, float(getattr(active_rig_cfg, "orbit_height_max_cm", 140.0)))
        _min_camera_z = _est_character_base_z + _orbit_height_min_cm

        candidate_entries = []
        rejection_counts = {}
        total_sample_count = 0

        for azimuth_deg in azimuth_values:
            for base_distance_cm in distance_values:
                for elevation_deg in elevation_values:
                    total_sample_count += 1
                    distance_cm = float(base_distance_cm)
                    if bool(getattr(active_rig_cfg, "adjust_candidate_distance_for_framing", False)):
                        framing_distance_candidate = _solve_minimum_framing_distance_cm(
                            subject_points,
                            core_subject_points,
                            sampling_center,
                            focus_point,
                            azimuth_deg,
                            elevation_deg,
                            focal_length_mm,
                            active_rig_cfg,
                            base_distance_cm,
                            rejection_counts=rejection_counts,
                        )
                        if framing_distance_candidate is None:
                            continue
                        distance_cm = float(framing_distance_candidate)

                    location = _position_on_orbit(sampling_center, azimuth_deg, distance_cm, elevation_deg)
                    camera_x_error = _camera_x_range_error(location, active_rig_cfg)
                    if camera_x_error is not None:
                        _record_rejection_count(rejection_counts, camera_x_error)
                        continue
                    if (
                        absolute_camera_z_max_cm is not None
                        and float(location.z) > float(absolute_camera_z_max_cm)
                    ):
                        _record_rejection_count(rejection_counts, "camera above absolute height limit")
                        continue
                    if float(location.z) < _min_camera_z:
                        _record_rejection_count(rejection_counts, "camera below minimum orbit height")
                        continue
                    candidate_focus_point = _bias_focus_point_for_subject_screen_placement(
                        focus_point,
                        location,
                        focal_length_mm,
                        active_rig_cfg,
                    )
                    rotation = unreal.MathLibrary.find_look_at_rotation(location, candidate_focus_point)
                    candidate_pose = CameraRigPose(
                        frame=frame,
                        location=location,
                        rotation=rotation,
                        focus_point=candidate_focus_point,
                    )

                    safety_error = _camera_pose_safety_error(
                        world,
                        candidate_focus_point,
                        location,
                        None,
                        ignore_actors,
                        active_rig_cfg,
                    )
                    if safety_error is not None:
                        _record_rejection_count(rejection_counts, safety_error)
                        continue

                    if bool(
                        getattr(active_rig_cfg, "require_subject_framing_for_keyframe_candidates", False)
                    ):
                        framing_error = _validate_subject_points_in_camera_frame(
                            subject_points,
                            candidate_pose,
                            focal_length_mm,
                            active_rig_cfg,
                            core_subject_points=core_subject_points,
                        )
                        if framing_error is not None:
                            _record_rejection_count(rejection_counts, framing_error)
                            continue

                    visibility_error = _validate_subject_visibility_in_camera_frame(
                        world,
                        subject_points,
                        candidate_pose,
                        active_rig_cfg,
                        ignore_actors,
                    )
                    if visibility_error is not None:
                        _record_rejection_count(rejection_counts, visibility_error)
                        continue

                    height_cm = distance_cm * math.sin(math.radians(float(elevation_deg)))
                    frontal_alignment = _camera_frontal_alignment_score(
                        character.actor,
                        focus_point,
                        location,
                        subject_facing_vector=subject_facing_vector,
                    )
                    eye_level_score = _camera_eye_level_score(elevation_deg, active_rig_cfg)
                    frontal_view_preference_weight = max(
                        0.0,
                        float(getattr(active_rig_cfg, "frontal_view_preference_weight", 0.0)),
                    )
                    eye_level_view_preference_weight = max(
                        0.0,
                        float(getattr(active_rig_cfg, "eye_level_view_preference_weight", 0.0)),
                    )
                    diversity_score = (
                        (_normalize_range_value(distance_cm, orbit_distance_min_cm, orbit_distance_max_cm) * 0.45)
                        + (_normalize_range_value(
                            elevation_deg,
                            float(getattr(active_rig_cfg, "orbit_elevation_min_deg", -85.0)),
                            float(getattr(active_rig_cfg, "orbit_elevation_max_deg", 85.0)),
                        ) * 0.25)
                        + (_normalize_angle_value(azimuth_deg) * 0.20)
                        + (_normalize_range_value(abs(height_cm), 0.0, max(distance_cm, 1.0)) * 0.10)
                        + (frontal_alignment * frontal_view_preference_weight)
                        + (eye_level_score * eye_level_view_preference_weight)
                    )
                    candidate_entries.append(
                        (
                            diversity_score + rng.uniform(-0.015, 0.015),
                            _HemisphereCameraCandidate(
                                frame=frame,
                                source_frame=int(frame if source_frame is None else source_frame),
                                location=location,
                                rotation=rotation,
                                focus_point=focus_point,
                                azimuth_deg=float(azimuth_deg),
                                elevation_deg=float(elevation_deg),
                                distance_cm=float(distance_cm),
                                height_cm=float(height_cm),
                                frontal_alignment=float(frontal_alignment),
                                eye_level_score=float(eye_level_score),
                            ),
                        )
                    )

        candidate_entries.sort(key=lambda entry: entry[0], reverse=True)
        candidates = [candidate for _, candidate in candidate_entries]
        max_candidate_count = int(getattr(active_rig_cfg, "hemisphere_max_candidates_per_keyframe", 0))
        preserve_all_candidates = bool(getattr(active_rig_cfg, "preserve_all_legal_camera_candidates", False))
        if not preserve_all_candidates:
            candidates = _downsample_hemisphere_candidates(candidates, max_candidate_count)
        profile_summaries.append((profile_name, total_sample_count, len(candidates), rejection_counts))

        if candidates:
            if profile_name != "default":
                unreal.log_warning(
                    "[DatasetEngine] Sphere camera sampling used relaxed profile "
                    f"'{profile_name}' for {scene_label} frame {logged_frame}. "
                    f"Candidates={len(candidates)} | Summary={_format_candidate_rejection_summaries(profile_summaries)}"
                )
            return candidates

    _log_candidate_rejection_summary(scene_label, logged_frame, profile_summaries)
    return []


def _generate_candidate_trajectory_paths(
    keyframe_candidate_sets: List[List[_HemisphereCameraCandidate]],
    rng,
    config: EngineConfig,
) -> List[_TrajectoryVariant]:
    if not keyframe_candidate_sets:
        return []

    rig_cfg = config.camera_rig
    target_trajectory_count = max(
        1,
        int(
            getattr(
                rig_cfg,
                "trajectory_variant_count",
                getattr(rig_cfg, "max_rig_generation_attempts", 20),
            )
        ),
    )
    branch_factor = max(
        1,
        int(getattr(rig_cfg, "trajectory_candidate_branch_factor", 8)),
    )
    beam_width = max(
        target_trajectory_count,
        int(getattr(rig_cfg, "trajectory_search_beam_width", target_trajectory_count * branch_factor * 8)),
    )

    partial_trajectories = [
        ([start_candidate], 0.0, None)
        for start_candidate in keyframe_candidate_sets[0]
    ]
    if not partial_trajectories:
        return []
    partial_trajectories = _prune_candidate_trajectory_partials(partial_trajectories, beam_width)

    for frame_index in range(1, len(keyframe_candidate_sets)):
        expanded_trajectories = []
        current_candidates = keyframe_candidate_sets[frame_index]
        for candidate_path, accumulated_cost, previous_motion_vector in partial_trajectories:
            ranked_candidates = _rank_continuous_camera_candidates(
                candidate_path[-1],
                current_candidates,
                rig_cfg,
                previous_motion_vector=previous_motion_vector,
            )
            if not ranked_candidates:
                continue

            for rank_index, (transition_cost, candidate, motion_vector) in enumerate(ranked_candidates[:branch_factor]):
                expanded_trajectories.append(
                    (
                        candidate_path + [candidate],
                        accumulated_cost + transition_cost + (float(rank_index) * 0.0125),
                        motion_vector,
                    )
                )

        if not expanded_trajectories:
            return []

        partial_trajectories = _prune_candidate_trajectory_partials(expanded_trajectories, beam_width)

    scored_trajectories = []
    for candidate_path, accumulated_cost, _previous_motion_vector in partial_trajectories:
        candidate_base_poses = [
            CameraRigPose(
                frame=candidate.frame,
                location=candidate.location,
                rotation=candidate.rotation,
                focus_point=candidate.focus_point,
            )
            for candidate in candidate_path
        ]
        trajectory_motion_error = _camera_pose_sequence_motion_validation_error(
            candidate_base_poses,
            rig_cfg,
            validate_min_keyframe_translation=True,
            validate_keyframe_similarity=True,
        )
        if trajectory_motion_error is not None:
            continue

        motion_summary = _trajectory_motion_summary(candidate_path, rig_cfg)
        scored_trajectories.append(
            (
                accumulated_cost
                + _trajectory_smoothness_penalty(candidate_path)
                - _trajectory_visual_effect_score(candidate_path, rig_cfg),
                candidate_path,
                candidate_base_poses,
                motion_summary,
            )
        )

    if not scored_trajectories:
        return []

    scored_trajectories.sort(key=lambda entry: entry[0])
    selected_trajectories: List[_TrajectoryVariant] = []
    selected_candidate_paths: List[List[_HemisphereCameraCandidate]] = []
    selected_motion_summaries: List[_TrajectoryMotionSummary] = []

    remaining_trajectories = list(scored_trajectories)
    while remaining_trajectories and len(selected_trajectories) < target_trajectory_count:
        best_remaining_index = None
        best_adjusted_score = None

        for remaining_index, (
            base_score,
            candidate_path,
            candidate_base_poses,
            motion_summary,
        ) in enumerate(remaining_trajectories):
            if any(
                _trajectory_candidate_paths_are_similar(candidate_path, existing_path, rig_cfg)
                for existing_path in selected_candidate_paths
            ):
                continue

            adjusted_score = base_score + _trajectory_selection_diversity_adjustment(
                motion_summary,
                selected_motion_summaries,
                rig_cfg,
            )
            if best_adjusted_score is None or adjusted_score < best_adjusted_score:
                best_adjusted_score = adjusted_score
                best_remaining_index = remaining_index

        if best_remaining_index is None:
            break

        (
            _best_base_score,
            candidate_path,
            candidate_base_poses,
            motion_summary,
        ) = remaining_trajectories.pop(best_remaining_index)
        selected_candidate_paths.append(candidate_path)
        selected_motion_summaries.append(motion_summary)
        selected_rank = len(selected_trajectories)
        selected_trajectories.append(
            _TrajectoryVariant(
                base_poses=candidate_base_poses,
                candidate_path=candidate_path,
                source="live",
                rank=selected_rank,
                trajectory_key=_trajectory_key_from_rank(selected_rank),
            )
        )

    return selected_trajectories


def _trajectory_candidate_signature(candidate_path: List[_HemisphereCameraCandidate]) -> tuple:
    return tuple(
        (
            int(round(_wrap_degrees(candidate.azimuth_deg) / 6.0)),
            int(round(float(candidate.elevation_deg) / 4.0)),
            int(round(float(candidate.distance_cm) / 20.0)),
        )
        for candidate in candidate_path
    )


def _prune_candidate_trajectory_partials(partial_trajectories, beam_width: int):
    sorted_partials = sorted(partial_trajectories, key=lambda entry: float(entry[1]))
    deduped_partials = []
    seen_signatures = set()
    for candidate_path, accumulated_cost, previous_motion_vector in sorted_partials:
        signature = _trajectory_candidate_signature(candidate_path)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        deduped_partials.append((candidate_path, accumulated_cost, previous_motion_vector))
        if len(deduped_partials) >= max(1, int(beam_width)):
            break
    return deduped_partials


def _trajectory_similarity_sample(point) -> Tuple[float, float, float, float, float]:
    if hasattr(point, "location") and hasattr(point, "rotation"):
        return (
            float(point.location.x),
            float(point.location.y),
            float(point.location.z),
            float(point.rotation.yaw),
            float(point.rotation.pitch),
        )
    return (
        float(point.x_cm),
        float(point.y_cm),
        float(point.z_cm),
        float(point.yaw_deg),
        float(point.pitch_deg),
    )


def _trajectory_similarity_metrics(
    left_path,
    right_path,
) -> Optional[Tuple[float, float, float, float, float, float]]:
    if len(left_path) != len(right_path):
        return None
    if not left_path:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    translation_deltas = []
    yaw_deltas = []
    pitch_deltas = []
    for left_point, right_point in zip(left_path, right_path):
        left_x, left_y, left_z, left_yaw, left_pitch = _trajectory_similarity_sample(left_point)
        right_x, right_y, right_z, right_yaw, right_pitch = _trajectory_similarity_sample(right_point)
        translation_deltas.append(
            math.dist(
                (left_x, left_y, left_z),
                (right_x, right_y, right_z),
            )
        )
        yaw_deltas.append(_rotation_axis_delta_degrees(left_yaw, right_yaw))
        pitch_deltas.append(_rotation_axis_delta_degrees(left_pitch, right_pitch))

    sample_count = float(max(len(translation_deltas), 1))
    return (
        max(translation_deltas),
        sum(translation_deltas) / sample_count,
        max(yaw_deltas),
        sum(yaw_deltas) / sample_count,
        max(pitch_deltas),
        sum(pitch_deltas) / sample_count,
    )


def _trajectory_candidate_paths_are_similar(
    left_path: List[_HemisphereCameraCandidate],
    right_path: List[_HemisphereCameraCandidate],
    rig_cfg,
) -> bool:
    metrics = _trajectory_similarity_metrics(left_path, right_path)
    if metrics is None:
        return False
    (
        max_pairwise_translation_cm,
        _mean_pairwise_translation_cm,
        max_pairwise_yaw_delta_deg,
        _mean_pairwise_yaw_delta_deg,
        max_pairwise_pitch_delta_deg,
        _mean_pairwise_pitch_delta_deg,
    ) = metrics
    max_similar_keyframe_translation_cm = max(
        0.0,
        float(getattr(rig_cfg, "max_similar_keyframe_translation_cm", 0.0)),
    )
    max_similar_keyframe_yaw_delta_deg = max(
        0.0,
        float(getattr(rig_cfg, "max_similar_keyframe_yaw_delta_deg", 0.0)),
    )
    max_similar_keyframe_pitch_delta_deg = max(
        0.0,
        float(getattr(rig_cfg, "max_similar_keyframe_pitch_delta_deg", 0.0)),
    )

    return (
        max_pairwise_translation_cm <= max_similar_keyframe_translation_cm
        and max_pairwise_yaw_delta_deg <= max_similar_keyframe_yaw_delta_deg
        and max_pairwise_pitch_delta_deg <= max_similar_keyframe_pitch_delta_deg
    )


def _trajectory_pose_sequences_are_spawn_batch_similar(
    left_path,
    right_path,
    rig_cfg,
) -> bool:
    metrics = _trajectory_similarity_metrics(left_path, right_path)
    if metrics is None:
        return False
    (
        max_pairwise_translation_cm,
        mean_pairwise_translation_cm,
        max_pairwise_yaw_delta_deg,
        mean_pairwise_yaw_delta_deg,
        max_pairwise_pitch_delta_deg,
        mean_pairwise_pitch_delta_deg,
    ) = metrics

    # Reuse the existing hard near-duplicate rule first, then add a softer
    # mean-distance rule so batch reuse cannot keep returning the same path family.
    if _trajectory_candidate_paths_are_similar(left_path, right_path, rig_cfg):
        return True

    max_batch_translation_cm = max(
        0.0,
        float(
            getattr(
                rig_cfg,
                "spawn_batch_max_similar_keyframe_translation_cm",
                getattr(rig_cfg, "max_similar_keyframe_translation_cm", 0.0),
            )
        ),
    )
    max_batch_mean_translation_cm = max(
        0.0,
        float(getattr(rig_cfg, "spawn_batch_max_mean_similar_keyframe_translation_cm", 0.0)),
    )
    max_batch_mean_yaw_delta_deg = max(
        0.0,
        float(
            getattr(
                rig_cfg,
                "spawn_batch_max_mean_similar_keyframe_yaw_delta_deg",
                getattr(rig_cfg, "max_similar_keyframe_yaw_delta_deg", 0.0),
            )
        ),
    )
    max_batch_mean_pitch_delta_deg = max(
        0.0,
        float(
            getattr(
                rig_cfg,
                "spawn_batch_max_mean_similar_keyframe_pitch_delta_deg",
                getattr(rig_cfg, "max_similar_keyframe_pitch_delta_deg", 0.0),
            )
        ),
    )

    return (
        max_batch_mean_translation_cm > 0.0
        and mean_pairwise_translation_cm <= max_batch_mean_translation_cm
        and max_pairwise_translation_cm <= max_batch_translation_cm
        and mean_pairwise_yaw_delta_deg <= max_batch_mean_yaw_delta_deg
        and mean_pairwise_pitch_delta_deg <= max_batch_mean_pitch_delta_deg
        and max_pairwise_yaw_delta_deg <= max(
            max_batch_mean_yaw_delta_deg,
            float(getattr(rig_cfg, "max_similar_keyframe_yaw_delta_deg", 0.0)),
        )
        and max_pairwise_pitch_delta_deg <= max(
            max_batch_mean_pitch_delta_deg,
            float(getattr(rig_cfg, "max_similar_keyframe_pitch_delta_deg", 0.0)),
        )
    )


def _trajectory_pose_set_conflicts_with_existing_batch(
    trajectory_pose_set,
    existing_trajectory_pose_sets,
    rig_cfg,
) -> bool:
    for existing_pose_set in existing_trajectory_pose_sets:
        if _trajectory_pose_sequences_are_spawn_batch_similar(
            trajectory_pose_set,
            existing_pose_set,
            rig_cfg,
        ):
            return True
    return False


def _trajectory_visual_effect_score(candidate_path: List[_HemisphereCameraCandidate], rig_cfg) -> float:
    if len(candidate_path) < 2:
        return 0.0

    lateral_motion_weight, depth_motion_weight, vertical_motion_weight = _trajectory_motion_axis_weights(rig_cfg)
    multi_axis_preference_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_multi_axis_preference_weight", 0.18)),
    )
    motion_balance_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_motion_balance_weight", 0.14)),
    )
    lateral_presence_reward_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_lateral_presence_reward_weight", 0.26)),
    )
    orbit_mix_reward_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_orbit_mix_reward_weight", 0.14)),
    )
    frontal_view_preference_weight = max(
        0.0,
        float(getattr(rig_cfg, "frontal_view_preference_weight", 0.0)),
    )
    eye_level_view_preference_weight = max(
        0.0,
        float(getattr(rig_cfg, "eye_level_view_preference_weight", 0.0)),
    )

    motion_summary = _trajectory_motion_summary(candidate_path, rig_cfg)
    axis_scores = motion_summary.axis_scores
    frontal_alignments = [float(candidate.frontal_alignment) for candidate in candidate_path]
    eye_level_scores = [float(candidate.eye_level_score) for candidate in candidate_path]
    weighted_axis_activity = (
        (axis_scores[0] * lateral_motion_weight)
        + (axis_scores[1] * depth_motion_weight)
        + (axis_scores[2] * vertical_motion_weight)
    )
    axis_presence_score = _motion_axis_presence_score(axis_scores, active_threshold=0.16)
    axis_balance_score = _motion_axis_balance_score(axis_scores, active_threshold=0.16)
    frontal_reward_scale = _lerp_scalar(
        0.70,
        1.15,
        min(1.0, frontal_view_preference_weight / 1.05),
    )
    eye_level_reward_scale = _lerp_scalar(
        0.18,
        0.34,
        min(1.0, eye_level_view_preference_weight / 0.40),
    )

    return (
        (weighted_axis_activity * 0.92)
        + (axis_presence_score * multi_axis_preference_weight)
        + (axis_balance_score * motion_balance_weight)
        + (motion_summary.lateral_presence_score * lateral_presence_reward_weight)
        + (motion_summary.orbit_mix_score * orbit_mix_reward_weight)
        + ((sum(frontal_alignments) / max(len(frontal_alignments), 1)) * frontal_reward_scale)
        + ((sum(eye_level_scores) / max(len(eye_level_scores), 1)) * eye_level_reward_scale)
    )


def _trajectory_smoothness_penalty(candidate_path: List[_HemisphereCameraCandidate]) -> float:
    if len(candidate_path) < 3:
        return 0.0

    direction_penalty = 0.0
    distance_change_penalty = 0.0
    elevation_change_penalty = 0.0
    step_length_variation_penalty = 0.0
    elevation_velocity_penalty = 0.0
    azimuth_velocity_penalty = 0.0
    azimuth_reversal_penalty = 0.0
    previous_candidate = candidate_path[0]
    previous_motion_vector = None
    previous_step_length = None
    previous_elevation_delta_deg = None
    previous_azimuth_delta_deg = None

    for candidate in candidate_path[1:]:
        motion_vector = _subtract_vectors(candidate.location, previous_candidate.location)
        step_length_cm = _vector_magnitude(motion_vector)
        distance_change_penalty += (
            abs(float(candidate.distance_cm) - float(previous_candidate.distance_cm))
            / max(float(previous_candidate.distance_cm), 1.0)
        ) * 0.28
        elevation_delta_deg = abs(float(candidate.elevation_deg) - float(previous_candidate.elevation_deg))
        elevation_change_penalty += (elevation_delta_deg / 18.0) * 0.16

        if previous_step_length is not None:
            step_length_variation_penalty += (
                abs(step_length_cm - previous_step_length) / max(previous_step_length, 1.0)
            ) * 0.34
        if previous_elevation_delta_deg is not None:
            elevation_velocity_penalty += (
                abs(elevation_delta_deg - previous_elevation_delta_deg) / 12.0
            ) * 0.18
        azimuth_delta_deg = _signed_angle_delta_degrees(
            previous_candidate.azimuth_deg,
            candidate.azimuth_deg,
        )
        if previous_azimuth_delta_deg is not None:
            azimuth_velocity_penalty += (
                abs(azimuth_delta_deg - previous_azimuth_delta_deg) / 18.0
            ) * 0.26
            if (
                abs(previous_azimuth_delta_deg) > 3.0
                and abs(azimuth_delta_deg) > 3.0
                and (previous_azimuth_delta_deg * azimuth_delta_deg) < 0.0
            ):
                azimuth_reversal_penalty += 0.72

        if previous_motion_vector is not None:
            alignment = _normalized_vector_alignment(previous_motion_vector, motion_vector)
            if alignment < 0.0:
                direction_penalty += abs(alignment) * 0.95
            else:
                direction_penalty += (1.0 - alignment) * 0.38

        previous_candidate = candidate
        previous_motion_vector = motion_vector
        previous_step_length = step_length_cm
        previous_elevation_delta_deg = elevation_delta_deg
        previous_azimuth_delta_deg = azimuth_delta_deg

    return (
        direction_penalty
        + distance_change_penalty
        + elevation_change_penalty
        + step_length_variation_penalty
        + elevation_velocity_penalty
        + azimuth_velocity_penalty
        + azimuth_reversal_penalty
    )


def _rank_continuous_camera_candidates(
    previous_candidate: _HemisphereCameraCandidate,
    current_candidates: List[_HemisphereCameraCandidate],
    rig_cfg,
    previous_motion_vector=None,
):
    if not current_candidates:
        return []

    frame_delta = max(1, int(current_candidates[0].frame) - int(previous_candidate.frame))
    max_translation_span_cm = max(
        20.0,
        float(getattr(rig_cfg, "max_translation_per_frame_cm", 15.0)) * float(frame_delta) * 0.95,
    )
    max_yaw_span_deg = max(
        6.0,
        float(getattr(rig_cfg, "max_yaw_delta_per_frame_deg", 3.0)) * float(frame_delta) * 0.95,
    )
    max_pitch_span_deg = max(
        4.0,
        float(getattr(rig_cfg, "max_pitch_delta_per_frame_deg", 2.0)) * float(frame_delta) * 0.95,
    )
    min_keyframe_translation_cm = max(
        0.0,
        float(getattr(rig_cfg, "min_keyframe_translation_cm", 0.0)),
    )
    motion_preference = max(
        0.0,
        min(1.0, float(getattr(rig_cfg, "large_motion_preference", 0.72))),
    )
    preferred_motion_quantile = max(
        0.55,
        min(0.98, float(getattr(rig_cfg, "trajectory_motion_preference_quantile", 0.9))),
    )
    sampled_motion_quantile = _lerp_scalar(0.58, preferred_motion_quantile, motion_preference)
    motion_magnitude_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_motion_magnitude_weight", 0.24)),
    )
    lateral_motion_weight, depth_motion_weight, vertical_motion_weight = _trajectory_motion_axis_weights(rig_cfg)
    multi_axis_preference_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_multi_axis_preference_weight", 0.18)),
    )
    motion_balance_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_motion_balance_weight", 0.14)),
    )
    lateral_quantile_bias = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_lateral_quantile_bias", 0.10)),
    )
    lateral_presence_reward_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_lateral_presence_reward_weight", 0.26)),
    )
    orbit_mix_reward_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_orbit_mix_reward_weight", 0.14)),
    )
    direction_consistency_weight = max(
        0.0,
        float(getattr(rig_cfg, "trajectory_direction_consistency_weight", 0.35)),
    )
    frontal_view_preference_weight = max(
        0.0,
        float(getattr(rig_cfg, "frontal_view_preference_weight", 0.0)),
    )
    eye_level_view_preference_weight = max(
        0.0,
        float(getattr(rig_cfg, "eye_level_view_preference_weight", 0.0)),
    )
    min_motion_direction_alignment = max(
        -1.0,
        min(1.0, float(getattr(rig_cfg, "min_motion_direction_alignment", -1.0))),
    )

    admissible_candidates = []
    azimuth_axis_deltas_deg = []
    depth_axis_deltas_cm = []
    elevation_axis_deltas_deg = []
    for candidate in current_candidates:
        translation_cm = unreal.MathLibrary.vector_distance(previous_candidate.location, candidate.location)
        if translation_cm > max_translation_span_cm:
            continue
        if translation_cm < min_keyframe_translation_cm:
            continue

        yaw_delta_deg = _rotation_axis_delta_degrees(previous_candidate.rotation.yaw, candidate.rotation.yaw)
        if yaw_delta_deg > max_yaw_span_deg:
            continue

        pitch_delta_deg = _rotation_axis_delta_degrees(previous_candidate.rotation.pitch, candidate.rotation.pitch)
        if pitch_delta_deg > max_pitch_span_deg:
            continue

        motion_vector = _subtract_vectors(candidate.location, previous_candidate.location)
        motion_alignment = None
        if previous_motion_vector is not None:
            motion_alignment = _normalized_vector_alignment(previous_motion_vector, motion_vector)
            if motion_alignment < min_motion_direction_alignment:
                continue
        azimuth_axis_delta_deg, depth_axis_delta_cm, elevation_axis_delta_deg = _trajectory_axis_motion_deltas(
            previous_candidate,
            candidate,
        )
        admissible_candidates.append(
            (
                candidate,
                motion_vector,
                motion_alignment,
                azimuth_axis_delta_deg,
                depth_axis_delta_cm,
                elevation_axis_delta_deg,
            )
        )
        azimuth_axis_deltas_deg.append(float(azimuth_axis_delta_deg))
        depth_axis_deltas_cm.append(float(depth_axis_delta_cm))
        elevation_axis_deltas_deg.append(float(elevation_axis_delta_deg))

    if not admissible_candidates:
        return []

    azimuth_axis_deltas_deg.sort()
    depth_axis_deltas_cm.sort()
    elevation_axis_deltas_deg.sort()

    desired_azimuth_axis_delta_deg = _sample_sorted_value_quantile(
        azimuth_axis_deltas_deg,
        min(0.98, sampled_motion_quantile + lateral_quantile_bias),
    )
    desired_depth_axis_delta_cm = _sample_sorted_value_quantile(
        depth_axis_deltas_cm,
        max(0.48, sampled_motion_quantile - 0.04),
    )
    desired_elevation_axis_delta_deg = _sample_sorted_value_quantile(
        elevation_axis_deltas_deg,
        max(0.45, sampled_motion_quantile - 0.06),
    )
    max_observed_azimuth_axis_delta_deg = max(
        float(azimuth_axis_deltas_deg[-1]),
        float(desired_azimuth_axis_delta_deg),
        1.0,
    )
    max_observed_depth_axis_delta_cm = max(
        float(depth_axis_deltas_cm[-1]),
        float(desired_depth_axis_delta_cm),
        1.0,
    )
    max_observed_elevation_axis_delta_deg = max(
        float(elevation_axis_deltas_deg[-1]),
        float(desired_elevation_axis_delta_deg),
        1.0,
    )

    scored_candidates = []
    for (
        candidate,
        motion_vector,
        motion_alignment,
        azimuth_axis_delta_deg,
        depth_axis_delta_cm,
        elevation_axis_delta_deg,
    ) in admissible_candidates:
        continuity_cost = 0.0
        continuity_cost += (
            (
                lateral_motion_weight
                * (
                    abs(azimuth_axis_delta_deg - desired_azimuth_axis_delta_deg)
                    / max(desired_azimuth_axis_delta_deg, 2.0)
                )
            )
            + (
                depth_motion_weight
                * (
                    abs(depth_axis_delta_cm - desired_depth_axis_delta_cm)
                    / max(desired_depth_axis_delta_cm, 6.0)
                )
            )
            + (
                vertical_motion_weight
                * (
                    abs(elevation_axis_delta_deg - desired_elevation_axis_delta_deg)
                    / max(desired_elevation_axis_delta_deg, 1.5)
                )
            )
        ) * 1.08
        continuity_cost += abs(candidate.distance_cm - previous_candidate.distance_cm) / max(
            previous_candidate.distance_cm,
            1.0,
        ) * 0.16
        continuity_cost += abs(candidate.elevation_deg - previous_candidate.elevation_deg) / 24.0 * 0.12
        continuity_cost += (1.0 - float(candidate.frontal_alignment)) * frontal_view_preference_weight
        continuity_cost += (1.0 - float(candidate.eye_level_score)) * eye_level_view_preference_weight

        normalized_axis_scores = (
            min(1.0, azimuth_axis_delta_deg / max(max_observed_azimuth_axis_delta_deg, 1.0)),
            min(1.0, depth_axis_delta_cm / max(max_observed_depth_axis_delta_cm, 1.0)),
            min(1.0, elevation_axis_delta_deg / max(max_observed_elevation_axis_delta_deg, 1.0)),
        )
        motion_magnitude_score = (
            (normalized_axis_scores[0] * lateral_motion_weight)
            + (normalized_axis_scores[1] * depth_motion_weight)
            + (normalized_axis_scores[2] * vertical_motion_weight)
        )
        axis_presence_score = _motion_axis_presence_score(normalized_axis_scores, active_threshold=0.18)
        axis_balance_score = _motion_axis_balance_score(normalized_axis_scores, active_threshold=0.18)
        lateral_presence_score = (
            min(1.0, normalized_axis_scores[0] / 0.40)
            if normalized_axis_scores[0] > 0.0
            else 0.0
        )
        orbit_mix_score = min(normalized_axis_scores[0], max(normalized_axis_scores[1], normalized_axis_scores[2]))
        continuity_cost -= motion_magnitude_weight * motion_magnitude_score * _lerp_scalar(
            0.45,
            1.0,
            motion_preference,
        )
        continuity_cost -= multi_axis_preference_weight * axis_presence_score * _lerp_scalar(
            0.55,
            1.0,
            motion_preference,
        )
        continuity_cost -= motion_balance_weight * axis_balance_score * _lerp_scalar(
            0.45,
            1.0,
            motion_preference,
        )
        continuity_cost -= lateral_presence_reward_weight * lateral_presence_score * _lerp_scalar(
            0.55,
            1.0,
            motion_preference,
        )
        continuity_cost -= orbit_mix_reward_weight * orbit_mix_score * _lerp_scalar(
            0.45,
            1.0,
            motion_preference,
        )

        if previous_motion_vector is not None and motion_alignment is not None:
            if motion_alignment >= 0.0:
                continuity_cost -= direction_consistency_weight * motion_alignment
            else:
                continuity_cost += direction_consistency_weight * (0.75 + abs(motion_alignment))

        scored_candidates.append((continuity_cost, candidate, motion_vector))

    scored_candidates.sort(key=lambda entry: entry[0])
    return scored_candidates


def _select_continuous_camera_candidate(
    previous_candidate: _HemisphereCameraCandidate,
    current_candidates: List[_HemisphereCameraCandidate],
    rng,
    rig_cfg,
    trajectory_seed: int,
    previous_motion_vector=None,
) -> Optional[_HemisphereCameraCandidate]:
    ranked_candidates = _rank_continuous_camera_candidates(
        previous_candidate,
        current_candidates,
        rig_cfg,
        previous_motion_vector=previous_motion_vector,
    )
    if not ranked_candidates:
        return None
    branch_factor = max(
        1,
        min(
            len(ranked_candidates),
            int(getattr(rig_cfg, "trajectory_candidate_branch_factor", 6)),
        ),
    )
    selected_index = min(branch_factor - 1, max(0, int(trajectory_seed) % branch_factor))
    top_candidates = list(ranked_candidates[:branch_factor])

    if branch_factor > 1:
        randomized_candidates = []
        for continuity_cost, candidate, motion_vector in top_candidates:
            randomized_candidates.append(
                (continuity_cost + rng.uniform(0.0, 0.05), candidate, motion_vector)
            )
        randomized_candidates.sort(key=lambda entry: entry[0])
        top_candidates = randomized_candidates
        selected_index = min(selected_index, len(top_candidates) - 1)

    return top_candidates[selected_index][1]


def _build_hemisphere_azimuth_values(rig_cfg) -> List[float]:
    fixed_azimuth_deg = getattr(rig_cfg, "fixed_azimuth_deg", None)
    if fixed_azimuth_deg is not None:
        return [float(fixed_azimuth_deg)]

    sample_count = max(8, int(getattr(rig_cfg, "hemisphere_azimuth_sample_count", 32)))
    azimuth_values = []
    for sample_index in range(sample_count):
        alpha = float(sample_index) / float(sample_count)
        azimuth_values.append(_wrap_degrees(-180.0 + (alpha * 360.0)))

    preferred_base_azimuth_candidates_deg = tuple(
        float(value)
        for value in tuple(getattr(rig_cfg, "preferred_base_azimuth_candidates_deg", ()) or ())
    )
    preferred_jitter_deg = max(0.0, float(getattr(rig_cfg, "preferred_base_azimuth_jitter_deg", 0.0)))
    for preferred_azimuth_deg in preferred_base_azimuth_candidates_deg:
        azimuth_values.append(_wrap_degrees(preferred_azimuth_deg))
        if preferred_jitter_deg > 1e-3:
            azimuth_values.append(_wrap_degrees(preferred_azimuth_deg - preferred_jitter_deg))
            azimuth_values.append(_wrap_degrees(preferred_azimuth_deg + preferred_jitter_deg))

    deduped_values = []
    seen_bins = set()
    for azimuth_deg in azimuth_values:
        azimuth_bin = int(round(_wrap_degrees(azimuth_deg) / 3.0))
        if azimuth_bin in seen_bins:
            continue
        seen_bins.add(azimuth_bin)
        deduped_values.append(float(azimuth_deg))
    return deduped_values


def _build_hemisphere_axis_values(min_value: float, max_value: float, sample_count: int) -> List[float]:
    min_value = float(min_value)
    max_value = float(max_value)
    if max_value <= min_value:
        return [min_value]

    sample_count = max(2, int(sample_count))
    axis_values = []
    for sample_index in range(sample_count):
        alpha = float(sample_index) / float(sample_count - 1)
        axis_values.append(_lerp_scalar(min_value, max_value, alpha))

    midpoint_value = _lerp_scalar(min_value, max_value, 0.5)
    axis_values.extend((min_value, midpoint_value, max_value))

    deduped_values = []
    seen_bins = set()
    for value in axis_values:
        value_bin = int(round(float(value) / 4.0))
        if value_bin in seen_bins:
            continue
        seen_bins.add(value_bin)
        deduped_values.append(float(value))
    deduped_values.sort()
    return deduped_values


def _downsample_hemisphere_candidates(
    candidates: List[_HemisphereCameraCandidate],
    max_candidate_count: int,
) -> List[_HemisphereCameraCandidate]:
    if max_candidate_count <= 0:
        return candidates
    if len(candidates) <= max_candidate_count:
        return candidates

    sorted_candidates = sorted(
        candidates,
        key=lambda candidate: (
            _wrap_degrees(candidate.azimuth_deg),
            candidate.elevation_deg,
            candidate.distance_cm,
            candidate.height_cm,
        ),
    )
    downsampled_candidates = []
    for sample_index in range(max_candidate_count):
        position = (float(sample_index) / float(max_candidate_count)) * float(len(sorted_candidates) - 1)
        downsampled_candidates.append(sorted_candidates[int(round(position))])
    return downsampled_candidates


def _normalize_range_value(value: float, min_value: float, max_value: float) -> float:
    min_value = float(min_value)
    max_value = float(max_value)
    if max_value <= min_value:
        return 0.0
    return max(0.0, min(1.0, (float(value) - min_value) / (max_value - min_value)))


def _normalize_angle_value(angle_degrees: float) -> float:
    normalized_angle = abs(_wrap_degrees(angle_degrees)) / 180.0
    return max(0.0, min(1.0, normalized_angle))


def _wrap_degrees(angle_degrees: float) -> float:
    wrapped_angle = (float(angle_degrees) + 180.0) % 360.0
    return wrapped_angle - 180.0


def _position_on_orbit(focus_point, azimuth_deg: float, distance_cm: float, elevation_deg: float):
    orbit_forward = unreal.Rotator(0.0, azimuth_deg, 0.0).get_forward_vector()
    elevation_radians = math.radians(float(elevation_deg))
    horizontal_distance_cm = float(distance_cm) * math.cos(elevation_radians)
    vertical_offset_cm = float(distance_cm) * math.sin(elevation_radians)
    return unreal.Vector(
        focus_point.x - (orbit_forward.x * horizontal_distance_cm),
        focus_point.y - (orbit_forward.y * horizontal_distance_cm),
        focus_point.z + vertical_offset_cm,
    )


def _sample_camera_motion_profile(rng, rig_cfg, has_fixed_azimuth: bool, motion_preference: float):
    pattern_strength = min(
        max(float(getattr(rig_cfg, "motion_pattern_strength", 0.35)), 0.0),
        1.0,
    )
    if has_fixed_azimuth:
        pattern_strength *= 0.7

    motion_preference = max(0.0, min(1.0, float(motion_preference)))
    pattern_strength = min(
        1.0,
        pattern_strength * _lerp_scalar(1.0, 1.45, motion_preference),
    )
    wave_gain = _lerp_scalar(1.0, 1.45, motion_preference)
    focus_wave_gain = _lerp_scalar(1.0, 1.3, motion_preference)

    return {
        "distance_wave_cm": float(getattr(rig_cfg, "motion_distance_wave_cm", 36.0)) * pattern_strength * wave_gain,
        "height_wave_cm": float(getattr(rig_cfg, "motion_height_wave_cm", 22.0)) * pattern_strength * wave_gain,
        "focus_tangent_wave_cm": (
            float(getattr(rig_cfg, "motion_focus_tangent_wave_cm", 14.0))
            * pattern_strength
            * focus_wave_gain
        ),
        "focus_radial_wave_cm": (
            float(getattr(rig_cfg, "motion_focus_radial_wave_cm", 8.0))
            * pattern_strength
            * focus_wave_gain
        ),
        "azimuth_step_variation_ratio": float(getattr(rig_cfg, "motion_azimuth_step_variation_ratio", 0.22))
        * _lerp_scalar(pattern_strength, min(1.0, pattern_strength * 1.25), motion_preference),
        "distance_phase": rng.uniform(-0.45, 0.45),
        "height_phase": rng.uniform(-0.65, 0.65),
        "focus_tangent_phase": rng.uniform(-0.75, 0.75),
        "focus_radial_phase": rng.uniform(-0.55, 0.55),
        "azimuth_phase": rng.uniform(-0.55, 0.55),
    }


def _normalized_keyframe_progress(pose_index: int, key_frame_count: int) -> float:
    if key_frame_count <= 1:
        return 0.0
    return float(pose_index) / float(key_frame_count - 1)


def _camera_motion_wave(progress: float, phase: float) -> float:
    clamped_progress = max(0.0, min(1.0, float(progress)))
    return math.sin((clamped_progress * math.pi) + float(phase))


def _camera_pose_for_orbit(
    orbit_center,
    focus_point,
    azimuth_deg: float,
    distance_cm: float,
    elevation_deg: float,
    focal_length_mm: Optional[float] = None,
    rig_cfg=None,
) -> CameraRigPose:
    location = _position_on_orbit(orbit_center, azimuth_deg, distance_cm, elevation_deg)
    effective_focus_point = focus_point
    if focal_length_mm is not None and rig_cfg is not None:
        effective_focus_point = _bias_focus_point_for_subject_screen_placement(
            focus_point,
            location,
            focal_length_mm,
            rig_cfg,
        )
    rotation = unreal.MathLibrary.find_look_at_rotation(location, effective_focus_point)
    return CameraRigPose(
        frame=0,
        location=location,
        rotation=rotation,
        focus_point=effective_focus_point,
    )


def _apply_subject_framing_distance_padding(
    valid_distance_cm: float,
    max_search_distance_cm: float,
    rig_cfg,
) -> float:
    padding_ratio = max(
        0.0,
        float(getattr(rig_cfg, "subject_framing_distance_padding_ratio", 0.0)),
    )
    if padding_ratio <= 1e-4:
        return float(valid_distance_cm)
    return min(float(max_search_distance_cm), float(valid_distance_cm) * (1.0 + padding_ratio))


def _solve_minimum_framing_distance_cm(
    subject_points,
    core_subject_points,
    orbit_center,
    focus_point,
    azimuth_deg: float,
    elevation_deg: float,
    focal_length_mm: float,
    rig_cfg,
    initial_distance_cm: float,
    rejection_counts: Optional[dict] = None,
) -> Optional[float]:
    if not getattr(rig_cfg, "validate_subject_framing", True):
        return initial_distance_cm
    if not subject_points:
        return initial_distance_cm

    min_search_distance_cm = max(
        1.0,
        float(getattr(rig_cfg, "min_subject_distance_cm", 180.0)),
    )
    start_distance_cm = max(min_search_distance_cm, float(initial_distance_cm))
    max_search_distance_cm = max(
        float(getattr(rig_cfg, "orbit_distance_max_cm", 420.0)) * 3.0,
        start_distance_cm + 800.0,
    )

    def evaluate_distance(distance_cm: float):
        camera_pose = _camera_pose_for_orbit(
            orbit_center,
            focus_point,
            azimuth_deg,
            distance_cm,
            elevation_deg,
            focal_length_mm=focal_length_mm,
            rig_cfg=rig_cfg,
        )
        return _validate_subject_points_in_camera_frame(
            subject_points,
            camera_pose,
            focal_length_mm,
            rig_cfg,
            core_subject_points=core_subject_points,
        )

    start_error = evaluate_distance(start_distance_cm)
    if start_error is None:
        if bool(getattr(rig_cfg, "prefer_farther_candidate_distance_for_framing", False)):
            return _apply_subject_framing_distance_padding(
                start_distance_cm,
                max_search_distance_cm,
                rig_cfg,
            )
        valid_distance_cm = start_distance_cm
        invalid_near_distance_cm = None
        probe_distance_cm = start_distance_cm

        while probe_distance_cm > min_search_distance_cm + 1e-3:
            next_distance_cm = max(
                min_search_distance_cm,
                min(probe_distance_cm - 20.0, probe_distance_cm / 1.18),
            )
            if next_distance_cm >= probe_distance_cm - 1e-3:
                next_distance_cm = max(min_search_distance_cm, probe_distance_cm - 5.0)
            if next_distance_cm >= probe_distance_cm - 1e-3:
                break

            framing_error = evaluate_distance(next_distance_cm)
            if framing_error is None:
                valid_distance_cm = next_distance_cm
            else:
                invalid_near_distance_cm = next_distance_cm
                break
            probe_distance_cm = next_distance_cm

        if invalid_near_distance_cm is not None:
            lower_search_cm = invalid_near_distance_cm
            upper_search_cm = valid_distance_cm
            for _ in range(10):
                mid_distance_cm = (lower_search_cm + upper_search_cm) * 0.5
                framing_error = evaluate_distance(mid_distance_cm)
                if framing_error is None:
                    upper_search_cm = mid_distance_cm
                else:
                    lower_search_cm = mid_distance_cm
            return _apply_subject_framing_distance_padding(
                upper_search_cm,
                max_search_distance_cm,
                rig_cfg,
            )

        return _apply_subject_framing_distance_padding(
            max(min_search_distance_cm, valid_distance_cm),
            max_search_distance_cm,
            rig_cfg,
        )
    elif _framing_error_prefers_closer_distance(start_error):
        valid_distance_cm = None
        invalid_far_distance_cm = start_distance_cm
        invalid_near_distance_cm = None
        probe_distance_cm = start_distance_cm
        last_framing_error = start_error

        while probe_distance_cm > min_search_distance_cm + 1e-3:
            next_distance_cm = max(
                min_search_distance_cm,
                min(probe_distance_cm - 20.0, probe_distance_cm / 1.18),
            )
            if next_distance_cm >= probe_distance_cm - 1e-3:
                next_distance_cm = max(min_search_distance_cm, probe_distance_cm - 5.0)
            if next_distance_cm >= probe_distance_cm - 1e-3:
                break

            framing_error = evaluate_distance(next_distance_cm)
            if framing_error is None:
                valid_distance_cm = next_distance_cm
            else:
                last_framing_error = framing_error
                if valid_distance_cm is not None:
                    invalid_near_distance_cm = next_distance_cm
                    break
            probe_distance_cm = next_distance_cm

        if valid_distance_cm is None:
            boundary_error = evaluate_distance(min_search_distance_cm)
            if boundary_error is None:
                valid_distance_cm = min_search_distance_cm
            else:
                last_framing_error = boundary_error or last_framing_error
                if rejection_counts is not None:
                    _record_rejection_count(
                        rejection_counts,
                        last_framing_error or "framing_distance_search_failed",
                    )
                return None

        if invalid_near_distance_cm is not None:
            lower_search_cm = invalid_near_distance_cm
            upper_search_cm = valid_distance_cm
            for _ in range(10):
                mid_distance_cm = (lower_search_cm + upper_search_cm) * 0.5
                framing_error = evaluate_distance(mid_distance_cm)
                if framing_error is None:
                    upper_search_cm = mid_distance_cm
                else:
                    lower_search_cm = mid_distance_cm
            return upper_search_cm

        return max(min_search_distance_cm, valid_distance_cm)
    else:
        valid_distance_cm = None
        invalid_near_distance_cm = start_distance_cm
        last_framing_error = start_error
        probe_distance_cm = start_distance_cm

        while probe_distance_cm <= max_search_distance_cm:
            framing_error = evaluate_distance(probe_distance_cm)
            if framing_error is None:
                valid_distance_cm = probe_distance_cm
                break
            last_framing_error = framing_error
            next_distance_cm = max(probe_distance_cm + 20.0, probe_distance_cm * 1.18)
            if next_distance_cm <= probe_distance_cm + 1e-3:
                break
            probe_distance_cm = next_distance_cm

        if valid_distance_cm is None:
            if rejection_counts is not None:
                _record_rejection_count(
                    rejection_counts,
                    last_framing_error or "framing_distance_search_failed",
                )
            return None

        lower_search_cm = invalid_near_distance_cm
        upper_search_cm = valid_distance_cm
        for _ in range(10):
            mid_distance_cm = (lower_search_cm + upper_search_cm) * 0.5
            framing_error = evaluate_distance(mid_distance_cm)
            if framing_error is None:
                upper_search_cm = mid_distance_cm
            else:
                lower_search_cm = mid_distance_cm

        return _apply_subject_framing_distance_padding(
            upper_search_cm * 1.06,
            max_search_distance_cm,
            rig_cfg,
        )


def _build_sphere_elevation_values(rig_cfg) -> List[float]:
    min_elevation_deg = max(-89.0, float(getattr(rig_cfg, "orbit_elevation_min_deg", -85.0)))
    max_elevation_deg = min(89.0, float(getattr(rig_cfg, "orbit_elevation_max_deg", 85.0)))
    if max_elevation_deg <= min_elevation_deg:
        return [min_elevation_deg]

    sample_count = max(3, int(getattr(rig_cfg, "sphere_elevation_sample_count", 9)))
    elevation_values = []
    for sample_index in range(sample_count):
        alpha = float(sample_index) / float(sample_count - 1)
        elevation_values.append(_lerp_scalar(min_elevation_deg, max_elevation_deg, alpha))

    elevation_values.extend((min_elevation_deg, 0.0, max_elevation_deg))

    deduped_values = []
    seen_bins = set()
    for elevation_deg in elevation_values:
        elevation_bin = int(round(float(elevation_deg) / 2.0))
        if elevation_bin in seen_bins:
            continue
        seen_bins.add(elevation_bin)
        deduped_values.append(float(elevation_deg))
    deduped_values.sort()
    return deduped_values


def _resolve_orbit_distance_params(rig_cfg, focal_length_mm: float) -> tuple:
    orbit_distance_min_cm = float(rig_cfg.orbit_distance_min_cm)
    orbit_distance_max_cm = float(rig_cfg.orbit_distance_max_cm)
    distance_jitter_cm = float(rig_cfg.distance_jitter_cm)

    if not getattr(rig_cfg, "scale_orbit_distance_with_focal_length", True):
        return orbit_distance_min_cm, orbit_distance_max_cm, distance_jitter_cm

    reference_focal_length_mm = max(1.0, float(getattr(rig_cfg, "focal_length_mm", focal_length_mm)))
    focal_scale = max(float(focal_length_mm) / reference_focal_length_mm, 0.5)

    return (
        orbit_distance_min_cm * focal_scale,
        orbit_distance_max_cm * focal_scale,
        distance_jitter_cm * focal_scale,
    )


def _is_camera_pose_safe(
    world,
    focus_point,
    candidate_location,
    previous_location,
    ignore_actors,
    rig_cfg,
) -> bool:
    return _camera_pose_safety_error(
        world,
        focus_point,
        candidate_location,
        previous_location,
        ignore_actors,
        rig_cfg,
    ) is None


def _camera_pose_safety_error(
    world,
    focus_point,
    candidate_location,
    previous_location,
    ignore_actors,
    rig_cfg,
) -> Optional[str]:
    if unreal.MathLibrary.vector_distance(candidate_location, focus_point) < rig_cfg.min_subject_distance_cm:
        return "camera too close to subject"

    if not _camera_pose_points_inward_to_region(focus_point, candidate_location, rig_cfg):
        return "camera faces outward from the allowed region"

    trace_channel = _visibility_trace_channel()
    candidate_rotation = unreal.MathLibrary.find_look_at_rotation(candidate_location, focus_point)
    shell_trace_radius_cm = max(
        1.0,
        float(getattr(rig_cfg, "camera_shell_trace_radius_cm", rig_cfg.collision_radius_cm)),
    )
    los_trace_radius_cm = max(
        0.0,
        float(getattr(rig_cfg, "camera_los_trace_radius_cm", 2.0)),
    )

    # Use a thin LOS check for clipping, then keep the camera-body overlap test to catch poses that
    # are physically embedded in walls or props.
    if _trace_segment_blocked(
        world,
        candidate_location,
        focus_point,
        ignore_actors,
        trace_channel,
        los_trace_radius_cm,
    ):
        return "camera line of sight blocked"

    if _camera_body_overlaps_environment(
        world,
        candidate_location,
        candidate_rotation,
        ignore_actors,
        trace_channel,
        shell_trace_radius_cm,
        rig_cfg,
    ):
        return "camera body overlaps environment"

    if previous_location is not None:
        if _trace_segment_blocked(
            world,
            previous_location,
            candidate_location,
            ignore_actors,
            trace_channel,
            los_trace_radius_cm,
        ):
            return "camera motion corridor blocked"

    return None


def _camera_pose_points_inward_to_region(focus_point, candidate_location, rig_cfg) -> bool:
    polygon_vertices = _normalize_xy_polygon_vertices(
        getattr(rig_cfg, "inward_facing_region_xy_polygon_cm", ()) or ()
    )
    if len(polygon_vertices) < 3:
        return True

    min_alignment = float(getattr(rig_cfg, "inward_facing_min_alignment", 0.0))
    centroid_x, centroid_y = _polygon_centroid_xy(polygon_vertices)
    forward_x = float(focus_point.x) - float(candidate_location.x)
    forward_y = float(focus_point.y) - float(candidate_location.y)
    inward_x = float(centroid_x) - float(candidate_location.x)
    inward_y = float(centroid_y) - float(candidate_location.y)
    forward_magnitude = math.sqrt((forward_x * forward_x) + (forward_y * forward_y))
    inward_magnitude = math.sqrt((inward_x * inward_x) + (inward_y * inward_y))

    if forward_magnitude <= 1e-4 or inward_magnitude <= 1e-4:
        return True

    alignment = ((forward_x * inward_x) + (forward_y * inward_y)) / (forward_magnitude * inward_magnitude)
    return alignment >= min_alignment


def _trace_segment_blocked(
    world,
    start_location,
    end_location,
    ignore_actors,
    trace_channel,
    trace_radius_cm: float,
) -> bool:
    if trace_radius_cm > 1e-3:
        trace_hit = unreal.SystemLibrary.sphere_trace_single(
            world,
            start_location,
            end_location,
            trace_radius_cm,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )
    else:
        trace_hit = unreal.SystemLibrary.line_trace_single(
            world,
            start_location,
            end_location,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )
    return _is_blocking_hit(trace_hit)


def _camera_shell_probe_locations(camera_location, camera_rotation, rig_cfg):
    shell_offset_cm = max(
        0.0,
        float(getattr(rig_cfg, "camera_shell_probe_offset_cm", rig_cfg.collision_radius_cm * 0.75)),
    )
    forward_clearance_cm = max(
        shell_offset_cm * 0.5,
        float(getattr(rig_cfg, "camera_forward_clearance_cm", shell_offset_cm)),
    )
    if shell_offset_cm <= 1e-3:
        return [camera_location]

    right = camera_rotation.get_right_vector()
    up = camera_rotation.get_up_vector()
    forward = camera_rotation.get_forward_vector()
    probe_offsets = (
        unreal.Vector(0.0, 0.0, 0.0),
        unreal.Vector(right.x * shell_offset_cm, right.y * shell_offset_cm, right.z * shell_offset_cm),
        unreal.Vector(-right.x * shell_offset_cm, -right.y * shell_offset_cm, -right.z * shell_offset_cm),
        unreal.Vector(up.x * shell_offset_cm, up.y * shell_offset_cm, up.z * shell_offset_cm),
        unreal.Vector(-up.x * shell_offset_cm, -up.y * shell_offset_cm, -up.z * shell_offset_cm),
        unreal.Vector(
            forward.x * (shell_offset_cm * 0.5),
            forward.y * (shell_offset_cm * 0.5),
            forward.z * (shell_offset_cm * 0.5),
        ),
        unreal.Vector(
            forward.x * forward_clearance_cm,
            forward.y * forward_clearance_cm,
            forward.z * forward_clearance_cm,
        ),
    )
    return [
        unreal.Vector(
            float(camera_location.x) + float(offset.x),
            float(camera_location.y) + float(offset.y),
            float(camera_location.z) + float(offset.z),
        )
        for offset in probe_offsets
    ]


def _camera_body_overlaps_environment(
    world,
    camera_location,
    camera_rotation,
    ignore_actors,
    trace_channel,
    shell_trace_radius_cm: float,
    rig_cfg,
) -> bool:
    overlap_half_size = unreal.Vector(
        max(float(shell_trace_radius_cm), 6.0),
        max(float(shell_trace_radius_cm), 6.0),
        max(float(shell_trace_radius_cm) * 0.75, 6.0),
    )
    for probe_location in _camera_shell_probe_locations(camera_location, camera_rotation, rig_cfg):
        overlap_hit = unreal.SystemLibrary.box_trace_single(
            world,
            probe_location,
            probe_location,
            overlap_half_size,
            camera_rotation,
            trace_channel,
            True,
            ignore_actors,
            unreal.DrawDebugTrace.NONE,
            True,
        )
        if _is_blocking_hit(overlap_hit):
            return True

    forward_clearance_cm = max(
        0.0,
        float(getattr(rig_cfg, "camera_forward_clearance_cm", 0.0)),
    )
    if forward_clearance_cm <= 1e-3:
        return False

    forward = camera_rotation.get_forward_vector()
    forward_probe_location = unreal.Vector(
        float(camera_location.x) + (float(forward.x) * forward_clearance_cm),
        float(camera_location.y) + (float(forward.y) * forward_clearance_cm),
        float(camera_location.z) + (float(forward.z) * forward_clearance_cm),
    )
    forward_clearance_hit = unreal.SystemLibrary.sphere_trace_single(
        world,
        camera_location,
        forward_probe_location,
        max(float(shell_trace_radius_cm), 6.0),
        trace_channel,
        True,
        ignore_actors,
        unreal.DrawDebugTrace.NONE,
        True,
    )
    return _is_blocking_hit(forward_clearance_hit)


def _apply_local_y_offset(base_location, base_rotation, local_y_offset_cm: float):
    right_vector = base_rotation.get_right_vector()
    return unreal.Vector(
        base_location.x + (right_vector.x * local_y_offset_cm),
        base_location.y + (right_vector.y * local_y_offset_cm),
        base_location.z + (right_vector.z * local_y_offset_cm),
    )


def _visibility_trace_channel():
    try:
        return unreal.EngineTypes.convert_to_trace_type(unreal.CollisionChannel.ECC_VISIBILITY)
    except Exception:
        return unreal.TraceTypeQuery.TRACE_TYPE_QUERY1


def _is_blocking_hit(hit_result) -> bool:
    hit_result = _unwrap_hit_result(hit_result)
    if hit_result is None:
        return False
    blocking_flag = _hit_result_value(
        hit_result,
        "blocking_hit",
        "b_blocking_hit",
        "BlockingHit",
        "bBlockingHit",
        default=None,
    )
    if blocking_flag is None:
        tuple_value = _hit_result_tuple_value(_hit_result_to_tuple(hit_result), 0)
        if tuple_value is not None:
            return bool(tuple_value)
        return True
    return bool(blocking_flag)


def _hit_result_vector(hit_result, *field_names: str):
    hit_result = _unwrap_hit_result(hit_result)
    value = _hit_result_value(hit_result, *field_names, default=None)
    if value is None:
        _emit_hit_result_diagnostics(hit_result, field_names)
        raise RuntimeError(f"[DatasetEngine] HitResult is missing expected fields: {field_names}")
    return value


def _hit_result_value(hit_result, *field_names: str, default=None):
    if hit_result is None:
        return default

    for field_name in field_names:
        for candidate_name in _candidate_hit_result_field_names(field_name):
            try:
                return getattr(hit_result, candidate_name)
            except Exception:
                pass
            try:
                return hit_result.get_editor_property(candidate_name)
            except Exception:
                pass

    tuple_value = _lookup_hit_result_tuple_fallback(hit_result, field_names)
    if tuple_value is not None:
        return tuple_value

    return default


def _candidate_hit_result_field_names(field_name: str):
    names = []
    for candidate in (
        field_name,
        field_name.lower(),
        field_name.replace("__", "_"),
        _snake_to_pascal_case(field_name),
        _snake_to_camel_case(field_name),
    ):
        if candidate and candidate not in names:
            names.append(candidate)
    return names


def _snake_to_pascal_case(name: str) -> str:
    parts = [part for part in name.split("_") if part]
    return "".join(part[:1].upper() + part[1:] for part in parts)


def _snake_to_camel_case(name: str) -> str:
    pascal_case = _snake_to_pascal_case(name)
    if not pascal_case:
        return pascal_case
    return pascal_case[:1].lower() + pascal_case[1:]


def _unwrap_hit_result(hit_result):
    if isinstance(hit_result, (tuple, list)):
        if not hit_result:
            return None
        if len(hit_result) == 2 and isinstance(hit_result[0], bool):
            return hit_result[1]
        if len(hit_result) == 1:
            return hit_result[0]
    return hit_result


def _lookup_hit_result_tuple_fallback(hit_result, field_names):
    tuple_values = _hit_result_to_tuple(hit_result)
    if tuple_values is None:
        return None

    tuple_index_by_field = {
        "blocking_hit": 0,
        "b_blocking_hit": 0,
        "BlockingHit": 0,
        "bBlockingHit": 0,
        "location": 4,
        "Location": 4,
        "impact_point": 5,
        "ImpactPoint": 5,
        "normal": 6,
        "Normal": 6,
        "impact_normal": 7,
        "ImpactNormal": 7,
    }

    for field_name in field_names:
        tuple_index = tuple_index_by_field.get(field_name)
        if tuple_index is None:
            continue
        tuple_value = _hit_result_tuple_value(tuple_values, tuple_index)
        if tuple_value is not None:
            return tuple_value

    return None


def _hit_result_to_tuple(hit_result):
    if isinstance(hit_result, tuple):
        return hit_result
    if isinstance(hit_result, list):
        return tuple(hit_result)

    try:
        tuple_values = hit_result.to_tuple()
        if isinstance(tuple_values, tuple):
            return tuple_values
        if isinstance(tuple_values, list):
            return tuple(tuple_values)
    except Exception:
        pass

    return None


def _hit_result_tuple_value(tuple_values, index: int):
    if tuple_values is None:
        return None
    if len(tuple_values) <= index:
        return None
    return tuple_values[index]


def _emit_hit_result_diagnostics(hit_result, field_names) -> None:
    global _HIT_RESULT_DIAGNOSTIC_EMITTED
    if _HIT_RESULT_DIAGNOSTIC_EMITTED or hit_result is None:
        return

    _HIT_RESULT_DIAGNOSTIC_EMITTED = True

    try:
        attribute_names = sorted(
            name
            for name in dir(hit_result)
            if any(token in name.lower() for token in ("hit", "impact", "normal", "point", "location", "block"))
        )
    except Exception:
        attribute_names = []

    editor_property_names = []
    try:
        editor_property_names = list(hit_result.get_editor_property_names())
    except Exception:
        try:
            editor_property_names = list(hit_result.get_editor_property("editor_property_names"))
        except Exception:
            editor_property_names = []

    tuple_values = _hit_result_to_tuple(hit_result)
    tuple_preview = None
    if tuple_values is not None:
        tuple_preview = tuple_values[:8]

    unreal.log_warning(
        "[DatasetEngine] HitResult diagnostic | "
        f"type={type(hit_result)} | requested={field_names} | "
        f"attrs={attribute_names[:24]} | "
        f"editor_props={editor_property_names[:24]} | "
        f"tuple_preview={tuple_preview}"
    )
