from dataclasses import dataclass, field, replace
import json
import os
import random
import subprocess
import time
import traceback
from typing import Optional

import unreal

import ue_dataset_engine.mrq_utils as mrq_utils
import ue_dataset_engine.postprocess_bridge as postprocess_bridge
import ue_dataset_engine.scene_builder as scene_builder
import ue_dataset_engine.sequence_builder as sequence_builder
import ue_dataset_engine.source_importer as source_importer
from ue_dataset_engine.asset_utils import (
    build_character_animation_sets,
    map_name_aliases,
    normalize_asset_path,
    resolve_map_paths,
    resolved_map_name,
    sanitize_identifier,
)
from ue_dataset_engine.config import EngineConfig, build_default_config
from ue_dataset_engine.models import CharacterAnimationSet, SceneExecutionContext


ACTIVE_ENGINE = None


@dataclass
class _SpawnTrajectoryBatch:
    map_path: str
    spawn_key: str
    fixed_spawn_location_cm: tuple
    target_count: int
    used_trajectory_keys: set = field(default_factory=set)
    used_trajectory_comparison_pose_sets: dict = field(default_factory=dict)


@dataclass
class _CameraPostprocessTask:
    camera_name: str
    camera_index: int
    rgb_done: bool = False
    exr_done: bool = False
    launched: bool = False
    launch_error: str = ""
    process: Optional[object] = None
    return_code: Optional[int] = None


@dataclass
class _ScenePostprocessPipeline:
    scene_context: SceneExecutionContext
    raw_pose_path: str
    left_camera_name: str
    right_camera_name: str
    tasks_by_camera: dict = field(default_factory=dict)
    detached: bool = False


def on_queue_finished_callback(executor, success):
    global ACTIVE_ENGINE
    if ACTIVE_ENGINE is None:
        return
    try:
        ACTIVE_ENGINE.handle_queue_finished(executor, success)
    except Exception:
        unreal.log_error(traceback.format_exc())
        if ACTIVE_ENGINE is not None:
            ACTIVE_ENGINE._clear_active_engine()


def on_individual_job_finished_callback(params):
    global ACTIVE_ENGINE
    if ACTIVE_ENGINE is None:
        return
    try:
        ACTIVE_ENGINE.handle_individual_job_finished(params)
    except Exception:
        unreal.log_error(traceback.format_exc())
        if ACTIVE_ENGINE is not None:
            ACTIVE_ENGINE._clear_active_engine()


class AutonomousDatasetEngine:
    def __init__(self, config: EngineConfig):
        self.config = config
        self.random = random.Random(config.random_seed)
        self.map_paths = []
        self.scene_quotas_by_map = []
        self.scene_counts_by_map = []
        self.skipped_maps = []
        self.skipped_map_indices = set()
        self.character_sets = []
        self.current_map_index = -1
        self.current_scene_number = 0
        self.current_scene_render_attempts = 0
        self.existing_scene_count = 0
        self.completed_scene_count = 0
        self.scene_index_offset = 0
        self.current_map_path = ""
        self.current_map_name = ""
        self.current_scene_context: Optional[SceneExecutionContext] = None
        self.active_spawn_trajectory_batch: Optional[_SpawnTrajectoryBatch] = None
        self.executor = None
        self._post_mrq_tick_handle = None
        self._post_mrq_action = None
        self._post_mrq_action_label = ""
        self._post_mrq_wait_frames = 0
        self._scene_postprocess_pipeline: Optional[_ScenePostprocessPipeline] = None
        self._background_scene_postprocess_pipelines = []
        self._background_postprocess_tick_handle = None

    def start(self):
        if _editor_is_in_play_mode():
            raise RuntimeError(
                "[DatasetEngine] The editor is still in Play-In-Editor or MRQ PIE mode. "
                "Stop the active play session or close the MRQ preview window before starting a new batch."
            )

        self.map_paths = resolve_map_paths(self.config.map_candidates)
        if not self.map_paths:
            raise RuntimeError("[DatasetEngine] No valid map assets were resolved from the configured map list.")

        imported_source_assets = source_importer.ensure_local_source_assets(self.config)
        _extend_unique(self.config.character_mesh_candidates, imported_source_assets.character_mesh_paths)
        _extend_unique(self.config.animation_candidates, imported_source_assets.animation_paths)

        self.character_sets = build_character_animation_sets(self.config)
        map_name_aliases_by_primary = _build_map_name_aliases_by_primary(self.map_paths)
        existing_output_state = mrq_utils.scan_existing_output_state(
            self.config.render.base_output_dir,
            self.config,
            map_name_aliases_by_primary=map_name_aliases_by_primary,
        )
        self.scene_index_offset = int(existing_output_state["next_scene_index"])
        self.existing_scene_count = int(existing_output_state["scene_count"])
        existing_scene_counts_by_map = dict(existing_output_state["scene_counts_by_map"])
        self.scene_quotas_by_map = self._resolve_scene_quotas(len(self.map_paths))
        if self.scene_quotas_by_map:
            map_quota_pairs = list(
                zip(
                    self.map_paths,
                    self.scene_quotas_by_map,
                    [existing_scene_counts_by_map.get(resolved_map_name(map_path), 0) for map_path in self.map_paths],
                )
            )
            self.random.shuffle(map_quota_pairs)
            self.map_paths = [pair[0] for pair in map_quota_pairs]
            self.scene_quotas_by_map = [pair[1] for pair in map_quota_pairs]
            self.scene_counts_by_map = [pair[2] for pair in map_quota_pairs]
        else:
            self.scene_quotas_by_map = [max(0, int(self.config.scenes_per_map)) for _ in range(len(self.map_paths))]
            self.random.shuffle(self.map_paths)
            self.scene_counts_by_map = [
                existing_scene_counts_by_map.get(resolved_map_name(map_path), 0) for map_path in self.map_paths
            ]

        if bool(getattr(self.config, "promote_current_editor_map", True)):
            self._promote_current_editor_map()
        self._promote_preferred_map_order()
        self._promote_preferred_first_map()

        unreal.log(
            "[DatasetEngine] Starting autonomous dataset generation "
            f"for {len(self.map_paths)} map(s) with {self.config.scenes_per_map} scenes per map "
            f"and total_scene_limit={self.config.total_scene_limit}. "
            f"round_robin_maps={self.config.round_robin_maps}. "
            f"scene_quotas={self.scene_quotas_by_map}. "
            f"scene_index_offset={self.scene_index_offset}. "
            f"existing_scene_count={self.existing_scene_count}. "
            f"existing_scene_counts_by_map={self.scene_counts_by_map}"
        )
        if (
            self.config.total_scene_limit is not None
            and self.existing_scene_count >= self.config.total_scene_limit
        ):
            unreal.log(
                "[DatasetEngine] Existing output already satisfies the configured total scene limit. "
                f"existing_scene_count={self.existing_scene_count} | total_scene_limit={self.config.total_scene_limit}"
            )
            self._clear_active_engine()
            return self
        self._advance_to_next_map()
        return self

    def _promote_preferred_first_map(self) -> None:
        preferred_map = normalize_asset_path(self.config.preferred_first_map or "")
        if not preferred_map:
            return

        try:
            preferred_index = self.map_paths.index(preferred_map)
        except ValueError:
            unreal.log_warning(
                "[DatasetEngine] Preferred first map was not resolved in the active map pool: "
                f"{preferred_map}"
            )
            return

        if preferred_index == 0:
            return

        self.map_paths.insert(0, self.map_paths.pop(preferred_index))
        if self.scene_quotas_by_map:
            self.scene_quotas_by_map.insert(0, self.scene_quotas_by_map.pop(preferred_index))
        if self.scene_counts_by_map:
            self.scene_counts_by_map.insert(0, self.scene_counts_by_map.pop(preferred_index))

    def _promote_preferred_map_order(self) -> None:
        preferred_maps = [
            normalize_asset_path(map_path)
            for map_path in (getattr(self.config, "preferred_map_order", None) or [])
            if normalize_asset_path(map_path)
        ]
        if not preferred_maps:
            return

        promoted_paths = []
        promoted_scene_quotas = []
        promoted_scene_counts = []
        remaining_paths = list(self.map_paths)
        remaining_scene_quotas = list(self.scene_quotas_by_map)
        remaining_scene_counts = list(self.scene_counts_by_map)

        for preferred_map in preferred_maps:
            try:
                preferred_index = remaining_paths.index(preferred_map)
            except ValueError:
                continue
            promoted_paths.append(remaining_paths.pop(preferred_index))
            if remaining_scene_quotas:
                promoted_scene_quotas.append(remaining_scene_quotas.pop(preferred_index))
            if remaining_scene_counts:
                promoted_scene_counts.append(remaining_scene_counts.pop(preferred_index))

        if not promoted_paths:
            return

        self.map_paths = promoted_paths + remaining_paths
        if self.scene_quotas_by_map:
            self.scene_quotas_by_map = promoted_scene_quotas + remaining_scene_quotas
        if self.scene_counts_by_map:
            self.scene_counts_by_map = promoted_scene_counts + remaining_scene_counts

    def _promote_current_editor_map(self) -> None:
        current_editor_map_path = self._current_editor_map_path()
        if not current_editor_map_path:
            return

        try:
            current_map_index = self.map_paths.index(current_editor_map_path)
        except ValueError:
            unreal.log(
                "[DatasetEngine] Current editor map is not in the active batch pool, so queue order is unchanged: "
                f"{current_editor_map_path}"
            )
            return

        if (
            self.scene_quotas_by_map
            and self.scene_counts_by_map
            and self.scene_counts_by_map[current_map_index] >= self.scene_quotas_by_map[current_map_index]
        ):
            unreal.log(
                "[DatasetEngine] Current editor map already satisfied its scene quota, so it will not be promoted: "
                f"{current_editor_map_path}"
            )
            return

        if current_map_index == 0:
            unreal.log(
                "[DatasetEngine] Current editor map is already first in the batch queue: "
                f"{current_editor_map_path}"
            )
            return

        self.map_paths.insert(0, self.map_paths.pop(current_map_index))
        if self.scene_quotas_by_map:
            self.scene_quotas_by_map.insert(0, self.scene_quotas_by_map.pop(current_map_index))
        if self.scene_counts_by_map:
            self.scene_counts_by_map.insert(0, self.scene_counts_by_map.pop(current_map_index))

        unreal.log(
            "[DatasetEngine] Promoted the currently open editor map to the front of the batch queue: "
            f"{current_editor_map_path}"
        )

    def _spawn_batch_enabled(self) -> bool:
        return (
            bool(getattr(self.config.camera_rig, "render_multiple_trajectories_per_spawn", True))
            and int(getattr(self.config.camera_rig, "max_consecutive_trajectory_renders_per_spawn", 1)) > 1
        )

    def _clear_active_spawn_trajectory_batch(self) -> None:
        self.active_spawn_trajectory_batch = None

    def _active_spawn_batch_has_remaining_capacity(self) -> bool:
        active_batch = self.active_spawn_trajectory_batch
        if active_batch is None:
            return False
        if active_batch.map_path != self.current_map_path:
            return False
        return len(active_batch.used_trajectory_keys) < max(1, int(active_batch.target_count))

    def _active_spawn_batch_excluded_trajectory_keys(self):
        active_batch = self.active_spawn_trajectory_batch
        if active_batch is None:
            return ()
        return tuple(sorted(str(trajectory_key) for trajectory_key in active_batch.used_trajectory_keys))

    def _active_spawn_batch_existing_trajectory_pose_sets(self):
        active_batch = self.active_spawn_trajectory_batch
        if active_batch is None:
            return ()
        return tuple(
            tuple(pose_set)
            for pose_set in active_batch.used_trajectory_comparison_pose_sets.values()
            if pose_set
        )

    def _persistent_trajectory_key_registry_enabled(self, map_config: Optional[EngineConfig] = None) -> bool:
        rig_cfg = getattr(map_config or self.config, "camera_rig", self.config.camera_rig)
        return bool(getattr(rig_cfg, "enable_persistent_trajectory_key_registry", False))

    def _trajectory_usage_registry_file_paths(
        self,
        map_config: EngineConfig,
        map_name: str,
        spawn_key: str,
    ):
        rig_cfg = getattr(map_config, "camera_rig", self.config.camera_rig)
        configured_dir = str(getattr(rig_cfg, "persistent_trajectory_key_registry_dir", "") or "").strip()
        if configured_dir:
            registry_roots = [os.path.abspath(configured_dir)]
        else:
            output_roots = [
                str(self.config.render.base_output_dir),
                *list(self.config.render.output_fallback_dirs),
            ]
            registry_roots = [
                os.path.join(os.path.abspath(root_dir), "_trajectory_usage_registry")
                for root_dir in output_roots
                if str(root_dir or "").strip()
            ]

        safe_map_key = sanitize_identifier(str(map_name or "").strip()) or "UnknownMap"
        safe_spawn_key = sanitize_identifier(str(spawn_key or "").strip()) or "spawn"
        registry_paths = []
        seen_paths = set()
        for root_dir in registry_roots:
            registry_path = os.path.join(root_dir, safe_map_key, f"{safe_spawn_key}.json")
            normalized_path = os.path.abspath(registry_path)
            if normalized_path in seen_paths:
                continue
            seen_paths.add(normalized_path)
            registry_paths.append(normalized_path)
        return registry_paths

    def _read_persistent_trajectory_usage_keys(
        self,
        map_config: EngineConfig,
        map_name: str,
        spawn_key: str,
    ) -> set:
        trajectory_keys = set()
        for registry_path in self._trajectory_usage_registry_file_paths(map_config, map_name, spawn_key):
            if not os.path.isfile(registry_path):
                continue
            try:
                with open(registry_path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            for raw_key in payload.get("trajectory_keys", []) or []:
                trajectory_key = str(raw_key or "").strip()
                if trajectory_key:
                    trajectory_keys.add(trajectory_key)
            for raw_entry in payload.get("entries", []) or []:
                if not isinstance(raw_entry, dict):
                    continue
                trajectory_key = str(raw_entry.get("trajectory_key", "") or "").strip()
                if trajectory_key:
                    trajectory_keys.add(trajectory_key)
        return trajectory_keys

    def _write_persistent_trajectory_usage_entries(
        self,
        map_config: EngineConfig,
        map_name: str,
        map_path: str,
        spawn_key: str,
        new_entries,
    ) -> None:
        registry_paths = self._trajectory_usage_registry_file_paths(map_config, map_name, spawn_key)
        if not registry_paths:
            return

        registry_path = registry_paths[0]
        existing_entries_by_key = {}
        existing_keys = set()
        if os.path.isfile(registry_path):
            try:
                with open(registry_path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                if isinstance(payload, dict):
                    for raw_key in payload.get("trajectory_keys", []) or []:
                        trajectory_key = str(raw_key or "").strip()
                        if trajectory_key:
                            existing_keys.add(trajectory_key)
                    for raw_entry in payload.get("entries", []) or []:
                        if not isinstance(raw_entry, dict):
                            continue
                        trajectory_key = str(raw_entry.get("trajectory_key", "") or "").strip()
                        if trajectory_key:
                            existing_keys.add(trajectory_key)
                            existing_entries_by_key.setdefault(trajectory_key, raw_entry)
            except Exception:
                pass

        changed = False
        for trajectory_key in sorted(existing_keys):
            existing_entries_by_key.setdefault(
                trajectory_key,
                {
                    "trajectory_key": trajectory_key,
                    "source": "legacy_registry",
                },
            )

        recorded_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for raw_entry in new_entries or ():
            if not isinstance(raw_entry, dict):
                continue
            trajectory_key = str(raw_entry.get("trajectory_key", "") or "").strip()
            if not trajectory_key:
                continue
            if trajectory_key in existing_entries_by_key:
                continue
            entry = dict(raw_entry)
            entry.setdefault("trajectory_key", trajectory_key)
            entry.setdefault("recorded_at_utc", recorded_at)
            existing_entries_by_key[trajectory_key] = entry
            changed = True

        if not changed and os.path.isfile(registry_path):
            return

        trajectory_keys = sorted(existing_entries_by_key)
        payload = {
            "version": 1,
            "map_name": str(map_name or ""),
            "map_path": str(map_path or ""),
            "spawn_key": str(spawn_key or ""),
            "trajectory_keys": trajectory_keys,
            "entries": [existing_entries_by_key[key] for key in trajectory_keys],
        }

        os.makedirs(os.path.dirname(registry_path), exist_ok=True)
        temporary_path = registry_path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(temporary_path, registry_path)

    def _scan_existing_output_trajectory_keys_for_spawn(
        self,
        map_config: EngineConfig,
        map_name: str,
        map_path: str,
        spawn_key: str,
    ) -> set:
        rig_cfg = getattr(map_config, "camera_rig", self.config.camera_rig)
        if not bool(getattr(rig_cfg, "persistent_trajectory_key_registry_scan_existing_outputs", True)):
            return set()

        safe_spawn_key = sanitize_identifier(str(spawn_key or "").strip()) or "spawn"
        marker_name = str(self.config.render.completion_marker_file_name or "_scene_complete.json")
        candidate_roots = [
            str(self.config.render.base_output_dir),
            *list(self.config.render.output_fallback_dirs),
        ]
        trajectory_keys = set()

        for root_dir in candidate_roots:
            if not str(root_dir or "").strip():
                continue
            for candidate_map_name in map_name_aliases(map_path, map_name):
                spawn_dir = os.path.join(os.path.abspath(root_dir), str(candidate_map_name), safe_spawn_key)
                if not os.path.isdir(spawn_dir):
                    continue
                try:
                    trajectory_entries = list(os.scandir(spawn_dir))
                except Exception:
                    continue
                for trajectory_entry in trajectory_entries:
                    if not trajectory_entry.is_dir():
                        continue
                    fallback_key = str(trajectory_entry.name or "").strip()
                    try:
                        scene_entries = list(os.scandir(trajectory_entry.path))
                    except Exception:
                        continue
                    for scene_entry in scene_entries:
                        if not scene_entry.is_dir() or not str(scene_entry.name).lower().startswith("scene_"):
                            continue
                        marker_path = os.path.join(scene_entry.path, marker_name)
                        if not os.path.isfile(marker_path):
                            continue
                        trajectory_key = ""
                        try:
                            with open(marker_path, "r", encoding="utf-8") as handle:
                                marker_payload = json.load(handle)
                            if isinstance(marker_payload, dict):
                                trajectory_key = str(marker_payload.get("trajectory_key", "") or "").strip()
                        except Exception:
                            trajectory_key = ""
                        if not trajectory_key:
                            trajectory_key = fallback_key
                        if trajectory_key:
                            trajectory_keys.add(trajectory_key)
        return trajectory_keys

    def _persistent_trajectory_usage_keys_for_spawn(
        self,
        map_config: EngineConfig,
        map_name: str,
        map_path: str,
        spawn_key: str,
    ) -> set:
        if not self._persistent_trajectory_key_registry_enabled(map_config):
            return set()

        registry_keys = self._read_persistent_trajectory_usage_keys(map_config, map_name, spawn_key)
        output_keys = self._scan_existing_output_trajectory_keys_for_spawn(
            map_config,
            map_name,
            map_path,
            spawn_key,
        )
        newly_scanned_keys = sorted(output_keys - registry_keys)
        if newly_scanned_keys:
            self._write_persistent_trajectory_usage_entries(
                map_config,
                map_name,
                map_path,
                spawn_key,
                [
                    {
                        "trajectory_key": trajectory_key,
                        "source": "existing_output_scan",
                    }
                    for trajectory_key in newly_scanned_keys
                ],
            )
            unreal.log(
                "[DatasetEngine] Added "
                f"{len(newly_scanned_keys)} existing trajectory key(s) to persistent usage registry for {spawn_key}."
            )

        return registry_keys | output_keys

    def _record_persistent_trajectory_usage(self, scene_context: Optional[SceneExecutionContext]) -> None:
        if scene_context is None or not self._persistent_trajectory_key_registry_enabled(self.config):
            return

        trajectory_key = str(scene_context.trajectory_key or "").strip()
        if not trajectory_key:
            return

        self._write_persistent_trajectory_usage_entries(
            self.config,
            scene_context.map_name,
            scene_context.map_path,
            scene_context.spawn_key,
            [
                {
                    "trajectory_key": trajectory_key,
                    "trajectory_source": str(scene_context.camera_rig.trajectory_source or ""),
                    "scene_label": str(scene_context.scene_label or ""),
                    "scene_index": int(scene_context.scene_index),
                    "output_directory": str(scene_context.output_directory or ""),
                    "source": "render_success",
                }
            ],
        )

    def _active_spawn_batch_prefers_live_generation(self) -> bool:
        if not bool(
            getattr(
                self.config.camera_rig,
                "prefer_live_generation_for_additional_spawn_trajectories",
                True,
            )
        ):
            return False
        return bool(self._active_spawn_batch_existing_trajectory_pose_sets())

    def _apply_active_spawn_batch_to_config(self, map_config: EngineConfig) -> EngineConfig:
        if not self._active_spawn_batch_has_remaining_capacity():
            return map_config

        active_batch = self.active_spawn_trajectory_batch
        fixed_spawn_location = tuple(float(value) for value in active_batch.fixed_spawn_location_cm)
        return replace(
            map_config,
            spawn=replace(
                map_config.spawn,
                fixed_spawn_locations_cm=(fixed_spawn_location,),
                preferred_spawn_locations_cm=(),
                respect_fixed_spawn_location_z=True,
                trust_fixed_spawn_ground_height=True,
            ),
        )

    def _count_rendered_trajectory_outputs_for_spawn(self, map_path: str, map_name: str, spawn_key: str) -> int:
        candidate_roots = [
            str(self.config.render.base_output_dir),
            *list(self.config.render.output_fallback_dirs),
        ]
        seen_trajectory_dirs = set()
        trajectory_count = 0
        safe_spawn_key = sanitize_identifier(str(spawn_key or "").strip()) or "spawn"

        for root_dir in candidate_roots:
            for candidate_map_name in map_name_aliases(map_path, map_name):
                spawn_dir = os.path.join(
                    os.path.abspath(root_dir),
                    str(candidate_map_name),
                    safe_spawn_key,
                )
                if not os.path.isdir(spawn_dir):
                    continue

                try:
                    trajectory_entries = list(os.scandir(spawn_dir))
                except Exception:
                    continue

                for trajectory_entry in trajectory_entries:
                    if not trajectory_entry.is_dir():
                        continue

                    trajectory_dir = os.path.abspath(trajectory_entry.path)
                    if trajectory_dir in seen_trajectory_dirs:
                        continue

                    try:
                        has_scene_output = any(
                            child_entry.is_dir() and str(child_entry.name).lower().startswith("scene_")
                            for child_entry in os.scandir(trajectory_dir)
                        )
                    except Exception:
                        continue

                    if not has_scene_output:
                        continue

                    seen_trajectory_dirs.add(trajectory_dir)
                    trajectory_count += 1

        return trajectory_count

    def _initialize_spawn_trajectory_batch_from_scene(self, scene_context: SceneExecutionContext) -> bool:
        if not self._spawn_batch_enabled() or scene_context is None:
            self._clear_active_spawn_trajectory_batch()
            return False

        max_consecutive_renders = max(
            1,
            int(getattr(self.config.camera_rig, "max_consecutive_trajectory_renders_per_spawn", 1)),
        )
        if max_consecutive_renders <= 1:
            self._clear_active_spawn_trajectory_batch()
            return False

        available_trajectory_count = scene_builder.count_banked_trajectory_entries_for_spawn(
            scene_context.map_name,
            scene_context.spawn_key,
            self.config.camera_rig,
            map_path=scene_context.map_path,
        )
        existing_rendered_trajectory_count = self._count_rendered_trajectory_outputs_for_spawn(
            scene_context.map_path,
            scene_context.map_name,
            scene_context.spawn_key,
        )
        remaining_render_slots = max(
            1,
            max_consecutive_renders - max(0, int(existing_rendered_trajectory_count) - 1),
        )
        target_count = min(
            max(1, int(available_trajectory_count)),
            int(remaining_render_slots),
        )
        if target_count <= 1:
            self._clear_active_spawn_trajectory_batch()
            return False

        actor_location = scene_context.character.actor.get_actor_location()
        self.active_spawn_trajectory_batch = _SpawnTrajectoryBatch(
            map_path=scene_context.map_path,
            spawn_key=scene_context.spawn_key,
            fixed_spawn_location_cm=(
                float(actor_location.x),
                float(actor_location.y),
                float(actor_location.z),
            ),
            target_count=int(target_count),
            used_trajectory_keys={str(scene_context.trajectory_key)},
            used_trajectory_comparison_pose_sets={
                str(scene_context.trajectory_key): list(scene_context.camera_rig.trajectory_comparison_poses)
            }
            if scene_context.camera_rig.trajectory_comparison_poses
            else {},
        )
        unreal.log(
            "[DatasetEngine] Continuing spawn "
            f"{scene_context.spawn_key} for up to {target_count} trajectory render(s)."
        )
        return True

    def _record_scene_result_in_spawn_trajectory_batch(
        self,
        scene_context: Optional[SceneExecutionContext],
        *,
        initialize_if_missing: bool = True,
    ) -> None:
        if scene_context is None or not self._spawn_batch_enabled():
            return

        active_batch = self.active_spawn_trajectory_batch
        trajectory_key = str(scene_context.trajectory_key or "").strip()
        if active_batch is None:
            if initialize_if_missing:
                self._initialize_spawn_trajectory_batch_from_scene(scene_context)
            return

        if active_batch.map_path != scene_context.map_path or active_batch.spawn_key != scene_context.spawn_key:
            self._clear_active_spawn_trajectory_batch()
            if initialize_if_missing:
                self._initialize_spawn_trajectory_batch_from_scene(scene_context)
            return

        if trajectory_key:
            if trajectory_key not in active_batch.used_trajectory_keys:
                active_batch.used_trajectory_keys.add(trajectory_key)
            if scene_context.camera_rig.trajectory_comparison_poses:
                active_batch.used_trajectory_comparison_pose_sets[trajectory_key] = list(
                    scene_context.camera_rig.trajectory_comparison_poses
                )
        if len(active_batch.used_trajectory_keys) >= max(1, int(active_batch.target_count)):
            unreal.log(
                "[DatasetEngine] Completed trajectory batch for "
                f"{scene_context.spawn_key} with {len(active_batch.used_trajectory_keys)} trajectory render(s)."
            )
            self._clear_active_spawn_trajectory_batch()

    def handle_queue_finished(self, executor, success: bool) -> None:
        scene_index = self.current_scene_number + 1
        scene_label = (
            self.current_scene_context.scene_label
            if self.current_scene_context is not None
            else f"{self.current_map_name} scene_{scene_index}"
        )
        self.executor = None
        self._schedule_post_mrq_continuation(
            lambda: self._finalize_queue_finished(success, scene_label, scene_index),
            f"finalize after {scene_label}",
        )

    def handle_individual_job_finished(self, params) -> None:
        job_name = str(getattr(getattr(params, "job", None), "job_name", "") or "").strip()
        unreal.log(f"[DatasetEngine] Completed MRQ job: {job_name}")

        if not self._render_postprocess_pipeline_enabled():
            return

        task, output_kind = self._resolve_camera_postprocess_task(job_name)
        if task is None or output_kind is None:
            return

        if output_kind == "RGB":
            task.rgb_done = True
        elif output_kind == "EXR":
            task.exr_done = True

        if self._camera_postprocess_ready(task):
            self._launch_camera_postprocess(task)

    def _attempt_build_scene_context(self, scene_index: int):
        scene_context = None
        build_errors = []
        max_build_attempts = self._max_scene_build_attempts_for_current_spawn_state()
        for build_attempt in range(1, max_build_attempts + 1):
            try:
                scene_context = self._build_scene_context(scene_index, build_attempt)
                break
            except Exception as exc:
                build_errors.append(str(exc))
                unreal.log_warning(
                    f"[DatasetEngine] Scene build attempt {build_attempt} failed "
                    f"for {self.current_map_name} scene_{scene_index}: {exc}"
                )
                self._cleanup_scene_context()
        return scene_context, build_errors

    def _max_scene_build_attempts_for_current_spawn_state(self) -> int:
        max_build_attempts = max(1, int(self.config.max_scene_generation_attempts))
        if not self._active_spawn_batch_has_remaining_capacity():
            return max_build_attempts

        spawn_batch_attempts = max(
            1,
            int(getattr(self.config.camera_rig, "max_spawn_batch_scene_build_attempts", max_build_attempts)),
        )
        capped_attempts = min(max_build_attempts, spawn_batch_attempts)
        active_batch = self.active_spawn_trajectory_batch
        if active_batch is not None and capped_attempts < max_build_attempts:
            unreal.log(
                "[DatasetEngine] Active spawn trajectory batch build attempts capped "
                f"at {capped_attempts}/{max_build_attempts} for {active_batch.spawn_key}."
            )
        return capped_attempts

    def _advance_to_next_map(self) -> None:
        next_map_index = self._next_map_index()
        self.current_scene_render_attempts = 0
        if next_map_index is None:
            self._clear_active_spawn_trajectory_batch()

        if next_map_index is None:
            if self.skipped_maps:
                unreal.log_warning(
                    "[DatasetEngine] Dataset generation finished with skipped maps: "
                    f"{', '.join(self.skipped_maps)}"
                )
            else:
                unreal.log("[DatasetEngine] All configured maps finished successfully.")
            self._wait_for_background_scene_postprocesses()
            self._clear_active_engine()
            return

        previous_map_path = self.current_map_path
        self.current_map_index = next_map_index
        self.current_scene_number = self.scene_counts_by_map[self.current_map_index]
        self.current_map_path = self.map_paths[self.current_map_index]
        self.current_map_name = resolved_map_name(self.current_map_path)
        if previous_map_path != self.current_map_path:
            self._clear_active_spawn_trajectory_batch()

        if self.current_map_path != previous_map_path:
            current_editor_map_path = self._current_editor_map_path()
            if current_editor_map_path == self.current_map_path:
                unreal.log(
                    f"[DatasetEngine] Reusing already loaded map {self.current_map_name}: {self.current_map_path} "
                    f"| quota={self.scene_quotas_by_map[self.current_map_index]} "
                    f"| completed_on_map={self.scene_counts_by_map[self.current_map_index]}"
                )
            else:
                unreal.log(
                    f"[DatasetEngine] Loading map {self.current_map_name}: {self.current_map_path} "
                    f"| quota={self.scene_quotas_by_map[self.current_map_index]} "
                    f"| completed_on_map={self.scene_counts_by_map[self.current_map_index]}"
                )
                self._load_map(self.current_map_path)

        self._queue_next_scene_for_current_map()

    def _queue_next_scene_for_current_map(self) -> None:
        if (
            self.config.total_scene_limit is not None
            and (self.existing_scene_count + self.completed_scene_count) >= self.config.total_scene_limit
        ):
            unreal.log(
                f"[DatasetEngine] Reached configured total scene limit: {self.config.total_scene_limit}."
            )
            self._wait_for_background_scene_postprocesses()
            self._clear_active_engine()
            return

        if self.current_map_index < 0 or self.current_map_index >= len(self.map_paths):
            self._advance_to_next_map()
            return

        current_map_scene_count = self.scene_counts_by_map[self.current_map_index]
        current_map_quota = self.scene_quotas_by_map[self.current_map_index]
        self.current_scene_number = current_map_scene_count
        if current_map_scene_count >= current_map_quota:
            self._advance_to_next_map()
            return

        scene_index = current_map_scene_count + 1
        self.current_scene_render_attempts += 1

        scene_context, build_errors = self._attempt_build_scene_context(scene_index)
        if scene_context is None and self._active_spawn_batch_has_remaining_capacity():
            exhausted_spawn_key = self.active_spawn_trajectory_batch.spawn_key
            unreal.log_warning(
                "[DatasetEngine] Active spawn trajectory batch for "
                f"{exhausted_spawn_key} could not build another valid scene. "
                "Clearing the batch and retrying with a fresh spawn."
            )
            self._clear_active_spawn_trajectory_batch()
            scene_context, retry_build_errors = self._attempt_build_scene_context(scene_index)
            build_errors.extend(retry_build_errors)

        if scene_context is None:
            failure_message = (
                f"[DatasetEngine] Failed to build a valid scene for {self.current_map_name} scene_{scene_index}. "
                f"Last errors: {build_errors[-3:]}"
            )
            if self.config.skip_maps_on_scene_build_failure:
                unmet_quota = max(0, current_map_quota - current_map_scene_count)
                unreal.log_warning(
                    f"{failure_message} Skipping remaining quota for this map and continuing with the batch."
                )
                if self.current_map_name not in self.skipped_maps:
                    self.skipped_maps.append(self.current_map_name)
                self.skipped_map_indices.add(self.current_map_index)
                self.scene_quotas_by_map[self.current_map_index] = self.scene_counts_by_map[self.current_map_index]
                redistributed = self._redistribute_unmet_quota(self.current_map_index, unmet_quota)
                if redistributed > 0:
                    unreal.log(
                        f"[DatasetEngine] Reassigned {redistributed} skipped scene quota(s) from "
                        f"{self.current_map_name} to remaining maps."
                    )
                self.current_scene_render_attempts = 0
                self._cleanup_scene_context()
                self._advance_to_next_map()
                return
            raise RuntimeError(failure_message)

        self.current_scene_context = scene_context
        self._initialize_scene_postprocess_pipeline(scene_context)
        unreal.log(
            f"[DatasetEngine] Submitting {scene_context.scene_label} to MRQ "
            f"(render attempt {self.current_scene_render_attempts}, "
            f"map_scene {scene_index}/{current_map_quota})."
        )
        self.executor = mrq_utils.submit_to_mrq(
            scene_context,
            self.config,
            on_queue_finished_callback,
            on_individual_job_finished_callback,
        )

    def _build_scene_context(self, scene_index: int, build_attempt: int) -> SceneExecutionContext:
        world = scene_builder.get_editor_world()
        global_scene_index = self.scene_index_offset + self.completed_scene_count
        scene_label = f"{sanitize_identifier(self.current_map_name)}_scene_{global_scene_index:03d}"
        sequence_attempt_suffix = f"render_{self.current_scene_render_attempts:02d}_build_{build_attempt:02d}"
        character_set: CharacterAnimationSet = self.random.choice(self.character_sets)
        map_config = scene_builder.build_spawn_config_for_map(
            self.config,
            map_path=self.current_map_path,
            map_name=self.current_map_name,
            scene_index=scene_index,
            build_attempt=build_attempt,
        )
        fixed_spawn_locations = tuple(getattr(map_config.spawn, "fixed_spawn_locations_cm", ()) or ())
        if fixed_spawn_locations and bool(getattr(map_config.spawn, "cycle_fixed_spawn_locations_per_scene", False)):
            selected_fixed_spawn_location = fixed_spawn_locations[(max(1, int(scene_index)) - 1) % len(fixed_spawn_locations)]
            map_config = replace(
                map_config,
                spawn=replace(
                    map_config.spawn,
                    fixed_spawn_locations_cm=(selected_fixed_spawn_location,),
                    preferred_spawn_locations_cm=(),
                ),
            )
        map_config = self._apply_active_spawn_batch_to_config(map_config)
        if self._active_spawn_batch_has_remaining_capacity():
            unreal.log(
                "[DatasetEngine] Reusing spawn batch "
                f"{self.active_spawn_trajectory_batch.spawn_key} with excluded trajectories "
                f"{sorted(self.active_spawn_trajectory_batch.used_trajectory_keys)}"
            )

        character = scene_builder.spawn_character(
            world=world,
            character_set=character_set,
            scene_label=scene_label,
            rng=self.random,
            config=map_config,
        )
        spawn_key = scene_builder.trajectory_spawn_key_for_character(character, map_config.camera_rig)
        persistent_excluded_trajectory_keys = self._persistent_trajectory_usage_keys_for_spawn(
            map_config,
            self.current_map_name,
            self.current_map_path,
            spawn_key,
        )
        excluded_trajectory_keys = set(self._active_spawn_batch_excluded_trajectory_keys())
        excluded_trajectory_keys.update(persistent_excluded_trajectory_keys)
        if persistent_excluded_trajectory_keys:
            unreal.log(
                "[DatasetEngine] Persistent trajectory usage registry excludes "
                f"{len(persistent_excluded_trajectory_keys)} trajectory key(s) for {spawn_key}."
            )
        try:
            camera_rig = scene_builder.build_camera_rig(
                world=world,
                character=character,
                scene_label=scene_label,
                rng=self.random,
                config=map_config,
                excluded_trajectory_keys=tuple(sorted(excluded_trajectory_keys)),
                existing_trajectory_pose_sets=self._active_spawn_batch_existing_trajectory_pose_sets(),
                prefer_live_generation=self._active_spawn_batch_prefers_live_generation(),
                map_path=self.current_map_path,
                map_name=self.current_map_name,
            )
        except Exception:
            self._destroy_actor(character.actor)
            raise

        try:
            scene_builder.orient_character_toward_initial_camera(
                character=character,
                camera_rig=camera_rig,
                config=map_config,
            )
        except Exception as exc:
            unreal.log_warning(
                "[DatasetEngine] Could not align the initial character pose toward the camera for "
                f"{scene_label}: {exc}"
            )

        try:
            output_directory = mrq_utils.build_output_directory(
                self.config.render.base_output_dir,
                self.current_map_name,
                global_scene_index,
                self.config,
                spawn_key=camera_rig.spawn_key,
                trajectory_key=camera_rig.trajectory_key,
            )
            sequence_set = sequence_builder.animate_sequence(
                map_path=self.current_map_path,
                map_name=self.current_map_name,
                scene_index=global_scene_index,
                scene_label=scene_label,
                character=character,
                camera_rig=camera_rig,
                config=self.config,
                attempt_suffix=sequence_attempt_suffix,
            )
        except Exception:
            self._destroy_spawned_actors([character.actor] + list(camera_rig.cameras))
            raise

        return SceneExecutionContext(
            map_path=self.current_map_path,
            map_name=self.current_map_name,
            scene_index=global_scene_index,
            scene_label=scene_label,
            output_directory=output_directory,
            spawn_key=camera_rig.spawn_key,
            trajectory_key=camera_rig.trajectory_key,
            character=character,
            camera_rig=camera_rig,
            sequence_set=sequence_set,
        )

    def _load_map(self, map_path: str) -> None:
        scene_builder.clear_map_caches()
        loaded_world = unreal.EditorLoadingAndSavingUtils.load_map(map_path)
        if loaded_world is None:
            raise RuntimeError(f"[DatasetEngine] Could not load map {map_path}")

    def _recover_from_failed_render(self) -> None:
        current_editor_map_path = self._current_editor_map_path()
        if current_editor_map_path != self.current_map_path:
            unreal.log_warning(
                "[DatasetEngine] Editor map changed after MRQ failure. "
                f"Reloading target map {self.current_map_path} from {current_editor_map_path or '<none>'}."
            )
            self._load_map(self.current_map_path)
        else:
            unreal.log(
                "[DatasetEngine] Reusing already loaded map after MRQ failure "
                f"to avoid reloading during PIE teardown: {self.current_map_path}"
            )
        self._queue_next_scene_for_current_map()

    def _finalize_queue_finished(self, success: bool, scene_label: str, scene_index: int) -> None:
        if success:
            try:
                if self.current_scene_context is not None:
                    mrq_utils.validate_render_outputs(self.current_scene_context, self.config)
                    if self._render_postprocess_pipeline_enabled():
                        if self._cross_scene_postprocess_pipeline_enabled():
                            self._detach_render_postprocess_pipeline(self.current_scene_context)
                        else:
                            self._finalize_render_postprocess_pipeline(self.current_scene_context)
                            mrq_utils.write_scene_completion_marker(self.current_scene_context, self.config)
                            scene_builder.record_pairwise_uniform_baseline_usage(
                                self.current_scene_context.camera_rig,
                                self.config.camera_rig,
                                scene_label=self.current_scene_context.scene_label,
                                scene_index=self.current_scene_context.scene_index,
                                output_directory=self.current_scene_context.output_directory,
                            )
                    else:
                        postprocess_bridge.maybe_postprocess_scene(self.current_scene_context, self.config)
                        mrq_utils.write_scene_completion_marker(self.current_scene_context, self.config)
                        scene_builder.record_pairwise_uniform_baseline_usage(
                            self.current_scene_context.camera_rig,
                            self.config.camera_rig,
                            scene_label=self.current_scene_context.scene_label,
                            scene_index=self.current_scene_context.scene_index,
                            output_directory=self.current_scene_context.output_directory,
                        )
                    self._record_persistent_trajectory_usage(self.current_scene_context)
                    self._record_scene_result_in_spawn_trajectory_batch(
                        self.current_scene_context,
                        initialize_if_missing=True,
                    )
                self.completed_scene_count += 1
                if 0 <= self.current_map_index < len(self.scene_counts_by_map):
                    self.scene_counts_by_map[self.current_map_index] += 1
                    self.current_scene_number = self.scene_counts_by_map[self.current_map_index]
                self.current_scene_render_attempts = 0
            except mrq_utils.SceneValidationError as exc:
                success = False
                unreal.log_warning(
                    f"[DatasetEngine] Scene rejected after render validation for {scene_label}: {exc}"
                )

        status_text = "succeeded" if success else "failed"
        unreal.log(
            f"[DatasetEngine] Render {status_text} for {scene_label} "
            f"(attempt {self.current_scene_render_attempts})."
        )

        if not success:
            self._record_scene_result_in_spawn_trajectory_batch(
                self.current_scene_context,
                initialize_if_missing=False,
            )
            self._terminate_scene_postprocess_pipeline()
            if self.current_scene_context is not None:
                mrq_utils.remove_scene_output_directory(self.current_scene_context)
            if self.current_scene_render_attempts >= self.config.max_render_retries_per_scene:
                if self.config.skip_scene_on_max_render_retries:
                    unreal.log_warning(
                        f"[DatasetEngine] Render failed for {scene_label} after "
                        f"{self.current_scene_render_attempts} attempt(s). "
                        "Discarding this failed scene candidate and continuing with a fresh scene."
                    )
                    self.current_scene_render_attempts = 0
                else:
                    raise RuntimeError(
                        f"[DatasetEngine] Render failed for {self.current_map_name} scene_{scene_index} "
                        f"after {self.current_scene_render_attempts} attempt(s)."
                    )

        self._cleanup_scene_context()
        if success and self._cross_scene_postprocess_pipeline_enabled():
            self._throttle_background_scene_postprocesses()

        if success:
            if self._active_spawn_batch_has_remaining_capacity():
                self._queue_next_scene_for_current_map()
            else:
                self._advance_to_next_map()
        else:
            self._recover_from_failed_render()

    def _schedule_post_mrq_continuation(self, action, label: str) -> None:
        self._clear_post_mrq_continuation()
        self._post_mrq_action = action
        self._post_mrq_action_label = label
        self._post_mrq_wait_frames = 1
        unreal.log(
            "[DatasetEngine] Deferring post-MRQ continuation until PIE teardown completes: "
            f"{label}"
        )
        self._post_mrq_tick_handle = unreal.register_slate_post_tick_callback(
            self._run_post_mrq_continuation
        )

    def _run_post_mrq_continuation(self, _delta_seconds: float) -> None:
        if self._post_mrq_wait_frames > 0:
            self._post_mrq_wait_frames -= 1
            return

        if _editor_is_in_play_mode():
            return

        action = self._post_mrq_action
        label = self._post_mrq_action_label or "post-MRQ continuation"
        self._clear_post_mrq_continuation()
        if action is None:
            return

        unreal.log(f"[DatasetEngine] Running deferred post-MRQ continuation: {label}")
        try:
            action()
        except Exception:
            unreal.log_error(traceback.format_exc())
            self._clear_active_engine()

    def _clear_post_mrq_continuation(self) -> None:
        if self._post_mrq_tick_handle is not None:
            try:
                unreal.unregister_slate_post_tick_callback(self._post_mrq_tick_handle)
            except Exception:
                pass
        self._post_mrq_tick_handle = None
        self._post_mrq_action = None
        self._post_mrq_action_label = ""
        self._post_mrq_wait_frames = 0

    def _current_editor_map_path(self) -> str:
        try:
            editor_world = scene_builder.get_editor_world()
        except Exception:
            return ""

        if editor_world is None:
            return ""

        try:
            return normalize_asset_path(editor_world.get_path_name())
        except Exception:
            return ""

    def _cleanup_scene_context(self) -> None:
        mrq_utils.clear_mrq_queue()
        self._terminate_scene_postprocess_pipeline()
        if self.current_scene_context is None:
            self._scene_postprocess_pipeline = None
            return

        if self.config.delete_spawned_actors_after_render:
            self._destroy_spawned_actors(self.current_scene_context.iter_spawned_actors())

        if self.config.delete_temporary_assets_after_render:
            for asset_path in reversed(self.current_scene_context.sequence_set.temporary_asset_paths):
                if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
                    try:
                        unreal.EditorAssetLibrary.delete_asset(asset_path)
                    except Exception as exc:
                        unreal.log_warning(
                            f"[DatasetEngine] Could not delete temporary sequence asset {asset_path}: {exc}"
                        )

        self.current_scene_context = None
        self._scene_postprocess_pipeline = None

    def _destroy_spawned_actors(self, actors) -> None:
        for actor in actors:
            self._destroy_actor(actor)

    @staticmethod
    def _destroy_actor(actor) -> None:
        if actor is None:
            return
        try:
            unreal.EditorLevelLibrary.destroy_actor(actor)
        except Exception:
            pass

    def _clear_active_engine(self) -> None:
        self._clear_post_mrq_continuation()
        self._terminate_scene_postprocess_pipeline()
        self._terminate_background_scene_postprocess_pipelines()
        global ACTIVE_ENGINE
        if ACTIVE_ENGINE is self:
            ACTIVE_ENGINE = None

    def _render_postprocess_pipeline_enabled(self) -> bool:
        return bool(
            self.config.postprocess.enabled
            and getattr(self.config.postprocess, "enable_render_postprocess_pipeline", False)
        )

    def _cross_scene_postprocess_pipeline_enabled(self) -> bool:
        return bool(
            self._render_postprocess_pipeline_enabled()
            and getattr(self.config.postprocess, "enable_cross_scene_postprocess_pipeline", False)
        )

    def _max_background_scene_postprocesses(self) -> int:
        return max(0, int(getattr(self.config.postprocess, "max_background_scene_postprocesses", 1)))

    def _initialize_scene_postprocess_pipeline(self, scene_context: SceneExecutionContext) -> None:
        self._scene_postprocess_pipeline = None
        if not self._render_postprocess_pipeline_enabled():
            return

        raw_pose_path, left_camera_name, right_camera_name = postprocess_bridge.export_raw_pose_data(
            scene_context,
            self.config,
        )
        tasks_by_camera = {
            str(camera_name): _CameraPostprocessTask(
                camera_name=str(camera_name),
                camera_index=camera_index,
            )
            for camera_index, camera_name in enumerate(scene_context.camera_rig.camera_names)
        }
        self._scene_postprocess_pipeline = _ScenePostprocessPipeline(
            scene_context=scene_context,
            raw_pose_path=raw_pose_path,
            left_camera_name=left_camera_name,
            right_camera_name=right_camera_name,
            tasks_by_camera=tasks_by_camera,
        )
        unreal.log(
            "[DatasetEngine] Prepared render/post-process pipeline for "
            f"{scene_context.scene_label} with {len(tasks_by_camera)} camera(s)."
        )

    def _resolve_camera_postprocess_task(self, job_name: str):
        pipeline = self._scene_postprocess_pipeline
        if pipeline is None or not job_name:
            return None, None

        if "__" in job_name:
            scene_label, camera_name, output_kind = _parse_scene_scoped_mrq_job_name(job_name)
            if scene_label and scene_label != pipeline.scene_context.scene_label:
                return None, None
        else:
            camera_name, separator, output_kind = job_name.rpartition("_")
            if not separator:
                return None, None
        if output_kind not in ("RGB", "EXR"):
            return None, None

        task = pipeline.tasks_by_camera.get(camera_name)
        if task is None:
            return None, None
        return task, output_kind

    def _camera_postprocess_ready(self, task: _CameraPostprocessTask) -> bool:
        requires_rgb = bool(self.config.render.write_rgb_png)
        return bool(task.exr_done and (task.rgb_done or not requires_rgb))

    def _launch_camera_postprocess(self, task: _CameraPostprocessTask) -> None:
        pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            return
        scene_context = pipeline.scene_context
        if task.launched:
            return
        if not self._camera_postprocess_ready(task):
            return

        command = postprocess_bridge.build_camera_postprocess_command(
            scene_context=scene_context,
            config=self.config,
            camera_name=task.camera_name,
            camera_index=task.camera_index,
            left_camera_name=pipeline.left_camera_name,
            right_camera_name=pipeline.right_camera_name,
            keep_render_sources=bool(
                getattr(
                    self.config.postprocess,
                    "keep_rendered_source_sequences_until_scene_finalize",
                    True,
                )
            ),
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            task.launch_error = ""
            task.process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            task.launched = True
            unreal.log(
                "[DatasetEngine] Started background camera post-process for "
                f"{scene_context.scene_label} | camera={task.camera_name}"
            )
        except Exception as exc:
            task.launch_error = str(exc)
            unreal.log_warning(
                "[DatasetEngine] Failed to start background camera post-process for "
                f"{scene_context.scene_label} | camera={task.camera_name} | error={exc}"
            )

    def _launch_remaining_camera_postprocesses(self) -> None:
        pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            return

        for task in pipeline.tasks_by_camera.values():
            if not task.exr_done:
                task.exr_done = True
            if self.config.render.write_rgb_png and not task.rgb_done:
                task.rgb_done = True
            self._launch_camera_postprocess(task)

    def _wait_for_camera_postprocesses(self, scene_context: SceneExecutionContext) -> None:
        pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            return

        failures = self._wait_for_postprocess_pipeline_tasks(pipeline)
        if failures:
            raise self._postprocess_failure_error(scene_context, failures)

    def _wait_for_postprocess_pipeline_tasks(self, pipeline: _ScenePostprocessPipeline):
        failures = []
        timeout_seconds = max(60, int(self.config.postprocess.subprocess_timeout_seconds))
        for task in pipeline.tasks_by_camera.values():
            if task.launch_error:
                failures.append(f"{task.camera_name}: launch failed: {task.launch_error}")
                continue
            if not task.launched or task.process is None:
                failures.append(f"{task.camera_name}: post-process was never launched")
                continue

            try:
                task.return_code = task.process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                self._terminate_camera_postprocess_task(task)
                failures.append(f"{task.camera_name}: post-process timed out after {timeout_seconds}s")
                continue
            except Exception as exc:
                failures.append(f"{task.camera_name}: wait failed: {exc}")
                continue

            if int(task.return_code) != 0:
                failures.append(f"{task.camera_name}: exited with code {task.return_code}")

        return failures

    def _postprocess_failure_error(self, scene_context: SceneExecutionContext, failures):
        postprocess_log_path = os.path.join(scene_context.output_directory, "postprocess.log")
        return RuntimeError(
            "; ".join(failures)
            + f". See {postprocess_log_path} for details."
        )

    def _detach_render_postprocess_pipeline(self, scene_context: SceneExecutionContext) -> None:
        pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            self._initialize_scene_postprocess_pipeline(scene_context)
            pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            return

        self._launch_remaining_camera_postprocesses()
        startup_failures = self._postprocess_pipeline_startup_failures(pipeline)
        if startup_failures:
            raise self._postprocess_failure_error(scene_context, startup_failures)

        pipeline.detached = True
        self._background_scene_postprocess_pipelines.append(pipeline)
        self._scene_postprocess_pipeline = None
        self._ensure_background_postprocess_tick()
        unreal.log(
            "[DatasetEngine] Detached post-process for cross-scene overlap: "
            f"{scene_context.scene_label} | pending_background_scenes="
            f"{len(self._background_scene_postprocess_pipelines)}"
        )

    def _postprocess_pipeline_startup_failures(self, pipeline: _ScenePostprocessPipeline):
        failures = []
        for task in pipeline.tasks_by_camera.values():
            if task.launch_error:
                failures.append(f"{task.camera_name}: launch failed: {task.launch_error}")
            elif not task.launched or task.process is None:
                failures.append(f"{task.camera_name}: post-process was never launched")
        return failures

    def _ensure_background_postprocess_tick(self) -> None:
        if self._background_postprocess_tick_handle is not None:
            return
        self._background_postprocess_tick_handle = unreal.register_slate_post_tick_callback(
            self._poll_background_scene_postprocesses
        )

    def _clear_background_postprocess_tick(self) -> None:
        if self._background_postprocess_tick_handle is not None:
            try:
                unreal.unregister_slate_post_tick_callback(self._background_postprocess_tick_handle)
            except Exception:
                pass
        self._background_postprocess_tick_handle = None

    def _poll_background_scene_postprocesses(self, _delta_seconds: float) -> None:
        try:
            self._finalize_ready_background_scene_postprocesses()
            if not self._background_scene_postprocess_pipelines:
                self._clear_background_postprocess_tick()
        except Exception:
            unreal.log_error(traceback.format_exc())
            self._clear_active_engine()

    def _finalize_ready_background_scene_postprocesses(self) -> None:
        for pipeline in list(self._background_scene_postprocess_pipelines):
            if not self._background_postprocess_pipeline_ready(pipeline):
                continue
            self._finalize_background_scene_postprocess_pipeline(pipeline)
            self._background_scene_postprocess_pipelines.remove(pipeline)

    def _background_postprocess_pipeline_ready(self, pipeline: _ScenePostprocessPipeline) -> bool:
        for task in pipeline.tasks_by_camera.values():
            if task.launch_error or not task.launched or task.process is None:
                return True
            return_code = task.process.poll()
            if return_code is None:
                return False
            task.return_code = return_code
        return True

    def _finalize_background_scene_postprocess_pipeline(self, pipeline: _ScenePostprocessPipeline) -> None:
        scene_context = pipeline.scene_context
        failures = self._completed_postprocess_pipeline_failures(pipeline)
        if failures:
            raise self._postprocess_failure_error(scene_context, failures)

        self._finish_scene_postprocess_outputs(pipeline)
        mrq_utils.write_scene_completion_marker(scene_context, self.config)
        scene_builder.record_pairwise_uniform_baseline_usage(
            scene_context.camera_rig,
            self.config.camera_rig,
            scene_label=scene_context.scene_label,
            scene_index=scene_context.scene_index,
            output_directory=scene_context.output_directory,
        )
        unreal.log(
            "[DatasetEngine] Background post-process finalized for "
            f"{scene_context.scene_label}; completion marker written."
        )

    def _completed_postprocess_pipeline_failures(self, pipeline: _ScenePostprocessPipeline):
        failures = []
        for task in pipeline.tasks_by_camera.values():
            if task.launch_error:
                failures.append(f"{task.camera_name}: launch failed: {task.launch_error}")
                continue
            if not task.launched or task.process is None:
                failures.append(f"{task.camera_name}: post-process was never launched")
                continue
            if task.return_code is None:
                task.return_code = task.process.poll()
            if task.return_code is None:
                failures.append(f"{task.camera_name}: post-process is still running")
            elif int(task.return_code) != 0:
                failures.append(f"{task.camera_name}: exited with code {task.return_code}")
        return failures

    def _finish_scene_postprocess_outputs(self, pipeline: _ScenePostprocessPipeline) -> None:
        scene_context = pipeline.scene_context
        postprocess_bridge.run_metadata_postprocess(
            scene_context,
            self.config,
            raw_pose_path=pipeline.raw_pose_path,
            left_camera_name=pipeline.left_camera_name,
            right_camera_name=pipeline.right_camera_name,
        )
        if bool(
            getattr(
                self.config.postprocess,
                "keep_rendered_source_sequences_until_scene_finalize",
                True,
            )
        ):
            mrq_utils.cleanup_render_source_sequences(scene_context, self.config)

    def _throttle_background_scene_postprocesses(self) -> None:
        max_pending = self._max_background_scene_postprocesses()
        while len(self._background_scene_postprocess_pipelines) > max_pending:
            pipeline = self._background_scene_postprocess_pipelines[0]
            unreal.log(
                "[DatasetEngine] Waiting for background post-process backlog before submitting more MRQ work: "
                f"pending={len(self._background_scene_postprocess_pipelines)} | max_pending={max_pending} | "
                f"oldest={pipeline.scene_context.scene_label}"
            )
            self._wait_for_background_scene_postprocess_pipeline(pipeline)

    def _wait_for_background_scene_postprocess_pipeline(self, pipeline: _ScenePostprocessPipeline) -> None:
        failures = self._wait_for_postprocess_pipeline_tasks(pipeline)
        if failures:
            raise self._postprocess_failure_error(pipeline.scene_context, failures)
        self._finalize_background_scene_postprocess_pipeline(pipeline)
        if pipeline in self._background_scene_postprocess_pipelines:
            self._background_scene_postprocess_pipelines.remove(pipeline)
        if not self._background_scene_postprocess_pipelines:
            self._clear_background_postprocess_tick()

    def _wait_for_background_scene_postprocesses(self) -> None:
        while self._background_scene_postprocess_pipelines:
            pipeline = self._background_scene_postprocess_pipelines[0]
            unreal.log(
                "[DatasetEngine] Waiting for outstanding background post-process before shutdown: "
                f"{pipeline.scene_context.scene_label}"
            )
            self._wait_for_background_scene_postprocess_pipeline(pipeline)
        self._clear_background_postprocess_tick()

    def _terminate_scene_postprocess_pipeline(self) -> None:
        pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            return

        for task in pipeline.tasks_by_camera.values():
            self._terminate_camera_postprocess_task(task)

    def _terminate_background_scene_postprocess_pipelines(self) -> None:
        for pipeline in list(self._background_scene_postprocess_pipelines):
            for task in pipeline.tasks_by_camera.values():
                self._terminate_camera_postprocess_task(task)
        self._background_scene_postprocess_pipelines = []
        self._clear_background_postprocess_tick()

    def _terminate_camera_postprocess_task(self, task: _CameraPostprocessTask) -> None:
        process = task.process
        if process is None:
            return

        polled_return_code = process.poll()
        if polled_return_code is not None:
            task.return_code = polled_return_code
            return

        try:
            process.terminate()
            process.wait(timeout=10)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=10)
            except Exception:
                pass
        finally:
            task.return_code = process.poll()

    def _finalize_render_postprocess_pipeline(self, scene_context: SceneExecutionContext) -> None:
        pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            self._initialize_scene_postprocess_pipeline(scene_context)
            pipeline = self._scene_postprocess_pipeline
        if pipeline is None:
            return

        self._launch_remaining_camera_postprocesses()
        self._wait_for_camera_postprocesses(scene_context)
        self._finish_scene_postprocess_outputs(pipeline)

    def _resolve_scene_quotas(self, map_count: int):
        if map_count <= 0:
            return []

        configured_quotas = self.config.map_scene_quotas
        if configured_quotas:
            normalized = [max(0, int(value)) for value in configured_quotas[:map_count]]
            if len(normalized) < map_count:
                normalized.extend([0] * (map_count - len(normalized)))
            return normalized

        return [max(0, int(self.config.scenes_per_map)) for _ in range(map_count)]

    def _next_map_index(self):
        if not self.map_paths:
            return None

        if not self.config.round_robin_maps:
            if (
                0 <= self.current_map_index < len(self.map_paths)
                and self.scene_counts_by_map[self.current_map_index] < self.scene_quotas_by_map[self.current_map_index]
            ):
                return self.current_map_index

            start_index = self.current_map_index + 1 if self.current_map_index >= 0 else 0
            for map_index in range(start_index, len(self.map_paths)):
                if self.scene_counts_by_map[map_index] < self.scene_quotas_by_map[map_index]:
                    return map_index
            return None

        start_index = self.current_map_index + 1 if self.current_map_index >= 0 else 0
        for offset in range(len(self.map_paths)):
            map_index = (start_index + offset) % len(self.map_paths)
            if self.scene_counts_by_map[map_index] < self.scene_quotas_by_map[map_index]:
                return map_index
        return None

    def _redistribute_unmet_quota(self, skipped_map_index: int, unmet_quota: int) -> int:
        if unmet_quota <= 0 or not self.map_paths:
            return 0

        if self.config.total_scene_limit is not None:
            current_total_quota = sum(self.scene_quotas_by_map)
            headroom = max(0, int(self.config.total_scene_limit) - current_total_quota)
            unmet_quota = min(unmet_quota, headroom)
            if unmet_quota <= 0:
                return 0

        per_map_cap = max(0, int(self.config.scenes_per_map))
        if per_map_cap <= 0:
            return 0

        redistributed = 0
        cursor = skipped_map_index
        for _ in range(unmet_quota):
            recipient_index = None
            for offset in range(1, len(self.map_paths) + 1):
                candidate_index = (cursor + offset) % len(self.map_paths)
                if candidate_index in self.skipped_map_indices:
                    continue
                if self.scene_quotas_by_map[candidate_index] >= per_map_cap:
                    continue
                recipient_index = candidate_index
                break

            if recipient_index is None:
                break

            self.scene_quotas_by_map[recipient_index] += 1
            redistributed += 1
            cursor = recipient_index

        return redistributed


def start_engine(config: Optional[EngineConfig] = None) -> AutonomousDatasetEngine:
    global ACTIVE_ENGINE
    ACTIVE_ENGINE = AutonomousDatasetEngine(config or build_default_config())
    return ACTIVE_ENGINE.start()


def _build_map_name_aliases_by_primary(map_paths) -> dict:
    aliases_by_primary = {}
    for map_path in map_paths or ():
        primary_name = resolved_map_name(map_path)
        if not primary_name:
            continue
        merged_aliases = aliases_by_primary.setdefault(primary_name, [])
        for alias in map_name_aliases(map_path, primary_name):
            if alias not in merged_aliases:
                merged_aliases.append(alias)
    return aliases_by_primary


def _extend_unique(target_list, values) -> None:
    for value in values:
        if value not in target_list:
            target_list.append(value)


def _parse_scene_scoped_mrq_job_name(job_name: str):
    parts = str(job_name or "").rsplit("__", 2)
    if len(parts) != 3:
        return "", "", ""
    return parts[0], parts[1], parts[2]


def _editor_is_in_play_mode() -> bool:
    try:
        level_editor = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        if level_editor and level_editor.is_in_play_in_editor():
            return True
    except Exception:
        pass

    try:
        pie_worlds = unreal.EditorLevelLibrary.get_pie_worlds(False)
        if pie_worlds:
            return True
    except Exception:
        pass

    try:
        editor_world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        if editor_world is None:
            return False
        world_type = getattr(editor_world, "world_type", None)
        if world_type in (
            getattr(unreal.WorldType, "PIE", None),
            getattr(unreal.WorldType, "GAME", None),
        ):
            return True
    except Exception:
        pass

    return False
