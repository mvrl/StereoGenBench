"""Run a generation config inside Unreal Editor."""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import unreal

from . import user_config
from .user_config import UserConfig


CONFIG_ENV = "STEREOGEN_CONFIG"
QUIT_ENV = "STEREOGEN_QUIT_ON_FINISH"
STATUS_FILE_NAME = "run_status.json"
REGISTRY_FILE_NAME = "spawn_point_registry.json"

_LOG_PREFIX = "[StereoGenRig]"
_STARTUP_SETTLE_FRAMES = 30
# A map counts as ready once the same number of probe traces has hit collision
# for this many consecutive editor frames, or after the time limit.
_MAP_READY_STABLE_FRAMES = 10
_MAP_READY_TIMEOUT_SECONDS = 180.0
_MAP_READY_PROBE_COUNT = 24
_active_run: Optional["_MapSequence"] = None
_pending_start = None


def run(config_path, quit_on_finish: bool = False) -> None:
    """Start generation for ``config_path``; progress continues on editor ticks."""
    global _active_run
    if _active_run is not None:
        raise RuntimeError(f"{_LOG_PREFIX} A generation run is already active in this editor session.")

    config = user_config.load_config(config_path)
    os.makedirs(config.state_dir, exist_ok=True)
    _write_status(config, "starting")
    try:
        engine_module, scene_builder = _prepare_engine(config)
    except Exception:
        _write_status(config, "failed", error=traceback.format_exc())
        raise
    unreal.log(
        f"{_LOG_PREFIX} Starting {config.requested_scene_count} scene(s) across {len(config.maps)} map(s) "
        f"with {config.camera_count} cameras at {config.resolution[0]}x{config.resolution[1]}, "
        f"{config.frame_count} frames at {config.fps} fps. Output: {config.output_dir}"
    )
    _active_run = _MapSequence(config, engine_module, scene_builder, quit_on_finish)


def schedule_run_from_environment() -> None:
    """Start the run named by ``STEREOGEN_CONFIG`` once the editor has loaded."""
    global _pending_start
    config_path = os.environ.get(CONFIG_ENV, "").strip()
    if not config_path or _pending_start is not None:
        return
    quit_on_finish = os.environ.get(QUIT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
    _pending_start = _DeferredStart(config_path, quit_on_finish)


def spawn_points_block(actor_class_name: str = "TargetPoint") -> str:
    """Return and log a ``[spawn]`` config block for the map open in the editor.

    The points are the locations of the selected actors, or of every actor of
    ``actor_class_name`` when nothing is selected.
    """
    actor_subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actors = list(actor_subsystem.get_selected_level_actors())
    if not actors:
        actors = [
            actor
            for actor in actor_subsystem.get_all_level_actors()
            if actor.get_class().get_name() == actor_class_name
        ]
    if not actors:
        raise RuntimeError(
            f"{_LOG_PREFIX} Select the actors that mark spawn points, or place {actor_class_name} actors in the map."
        )
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    map_path = str(world.get_path_name()).split(".", 1)[0]
    points = []
    for actor in actors:
        location = actor.get_actor_location()
        points.append((location.x, location.y, location.z))
    block = user_config.format_spawn_block(map_path, points)
    unreal.log(f"{_LOG_PREFIX} Spawn points for {map_path}:\n{block}")
    return block


def _prepare_engine(config: UserConfig):
    import ue_dataset_engine.asset_utils as asset_utils
    import ue_dataset_engine.engine as engine_module
    import ue_dataset_engine.scene_builder as scene_builder

    content_dir = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir())
    _bind_engine_to_project(config, asset_utils, scene_builder, content_dir)
    return engine_module, scene_builder


def _bind_engine_to_project(config: UserConfig, asset_utils, scene_builder, content_dir: str) -> None:
    """Point the engine's project lookups at this project's maps and this config's spawn points."""
    maps_by_root = _project_maps_by_root(content_dir, config.maps, asset_utils)
    asset_utils._discover_project_map_paths_by_root = lambda: maps_by_root

    registry_path = Path(config.state_dir) / REGISTRY_FILE_NAME
    registry_path.write_text(
        json.dumps(user_config.spawn_point_registry(config), indent=2),
        encoding="utf-8",
    )
    scene_builder._SPAWN_POINT_REGISTRY_PATH = str(registry_path)
    scene_builder.reload_spawn_point_registry()


def _project_maps_by_root(content_dir: str, configured_maps, asset_utils) -> Dict[str, tuple]:
    """Group the project's maps by top-level content folder.

    The engine names a map after that folder, or after the map itself when the
    folder holds several maps. Listing every map in the project keeps each
    name the same from one config to the next.
    """
    from ue_dataset_engine.config import is_auto_excluded_map_name, is_auto_excluded_map_path

    map_paths = set(configured_maps)
    for folder, folder_names, file_names in os.walk(content_dir):
        folder_names[:] = [
            name
            for name in folder_names
            if name not in ("PackedLevels", "Sub-Levels") and not name.startswith("__External")
        ]
        for file_name in file_names:
            stem, extension = os.path.splitext(file_name)
            if extension.lower() != ".umap" or is_auto_excluded_map_name(stem):
                continue
            relative_folder = os.path.relpath(folder, content_dir).replace("\\", "/")
            map_path = "/Game/" + (stem if relative_folder == "." else f"{relative_folder}/{stem}")
            if not is_auto_excluded_map_path(map_path):
                map_paths.add(map_path)

    grouped: Dict[str, list] = {}
    for map_path in sorted(map_paths):
        grouped.setdefault(asset_utils.map_root_name(map_path), []).append(map_path)
    return {root: tuple(paths) for root, paths in grouped.items()}


def _write_status(config: UserConfig, state: str, **details: Any) -> None:
    payload = {
        "state": state,
        "config": config.source_path,
        "output_dir": config.output_dir,
        "requested_scenes": config.requested_scene_count,
        "updated_unix": time.time(),
    }
    payload.update(details)
    status_path = Path(config.state_dir) / STATUS_FILE_NAME
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _quit_editor() -> None:
    unreal.log(f"{_LOG_PREFIX} Closing the editor.")
    unreal.SystemLibrary.quit_editor()


def _collision_probe_hits(world) -> Optional[int]:
    """Count sampled static-mesh actors that a vertical trace through them hits.

    Returns ``None`` for a level without static-mesh actors.
    """
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    static_actors = [actor for actor in actors if isinstance(actor, unreal.StaticMeshActor)]
    if not static_actors:
        return None
    step = max(1, len(static_actors) // _MAP_READY_PROBE_COUNT)
    hits = 0
    for actor in static_actors[::step][:_MAP_READY_PROBE_COUNT]:
        origin, extent = actor.get_actor_bounds(False)
        reach = float(extent.z) + 50.0
        hit = unreal.SystemLibrary.line_trace_single(
            world,
            unreal.Vector(origin.x, origin.y, origin.z + reach),
            unreal.Vector(origin.x, origin.y, origin.z - reach),
            unreal.TraceTypeQuery.TRACE_TYPE_QUERY1,
            True,
            [],
            unreal.DrawDebugTrace.NONE,
            False,
        )
        if hit is not None and bool(hit.to_tuple()[0]):
            hits += 1
    return hits


class _MapSequence:
    """Render the configured maps one at a time.

    Each map is opened here and handed to the engine once its collision
    answers scene queries. A large level needs several editor frames after
    loading before traces hit anything, and the engine places characters and
    cameras by tracing.
    """

    def __init__(self, config: UserConfig, engine_module, scene_builder, quit_on_finish: bool):
        self.config = config
        self.engine_module = engine_module
        self.scene_builder = scene_builder
        self.quit_on_finish = quit_on_finish
        self.pending = list(enumerate(config.maps))
        self.engine = None
        self.opening = None
        self.opened_at = 0.0
        self.frames_waited = 0
        self.stable_frames = 0
        self.last_hits = None
        self.rendered = 0
        self.existing = None
        self.skipped_maps = []
        self.advancing = False
        self.handle = unreal.register_slate_post_tick_callback(self._tick)

    def _tick(self, _delta_seconds: float) -> None:
        # Building a scene pumps editor ticks, so this callback can fire again
        # while the engine is still starting.
        if self.advancing:
            return
        self.advancing = True
        try:
            self._advance()
        except Exception:
            error = traceback.format_exc()
            unreal.log_error(f"{_LOG_PREFIX} Run failed:\n{error}")
            self._finish("failed", error=error)
        finally:
            self.advancing = False

    def _advance(self) -> None:
        if self.engine is not None:
            if self.engine_module.ACTIVE_ENGINE is self.engine:
                return
            if self.existing is None:
                self.existing = int(self.engine.existing_scene_count)
            self.rendered += int(self.engine.completed_scene_count)
            self.skipped_maps.extend(self.engine.skipped_maps)
            self.engine = None

        if self.opening is None:
            scene_budget_met = (
                self.existing is not None
                and self.existing + self.rendered >= self.config.requested_scene_count
            )
            if not self.pending or scene_budget_met:
                self._finish("completed" if scene_budget_met else "incomplete")
                return
            self.opening = self.pending.pop(0)
            self._open_map(self.opening[1])
            return

        self.frames_waited += 1
        if not self._map_ready():
            return
        map_index, map_path = self.opening
        self.opening = None
        from .engine_config import build_map_engine_config

        _write_status(self.config, "running", current_map=map_path, rendered_scenes=self.rendered)
        self.engine = self.engine_module.start_engine(build_map_engine_config(self.config, map_index))

    def _open_map(self, map_path: str) -> None:
        self.opened_at = time.monotonic()
        self.frames_waited = 0
        self.stable_frames = 0
        self.last_hits = None
        world = self.scene_builder.get_editor_world()
        if str(world.get_path_name()).split(".", 1)[0] == map_path:
            return
        unreal.log(f"{_LOG_PREFIX} Opening map {map_path}")
        self.scene_builder.clear_map_caches()
        if unreal.EditorLoadingAndSavingUtils.load_map(map_path) is None:
            raise RuntimeError(f"{_LOG_PREFIX} Could not open map {map_path}")

    def _map_ready(self) -> bool:
        hits = _collision_probe_hits(self.scene_builder.get_editor_world())
        self.stable_frames = self.stable_frames + 1 if hits == self.last_hits else 0
        self.last_hits = hits
        waited_seconds = time.monotonic() - self.opened_at
        if (hits is None or hits > 0) and self.stable_frames >= _MAP_READY_STABLE_FRAMES:
            unreal.log(
                f"{_LOG_PREFIX} Map {self.opening[1]} ready after {self.frames_waited} frame(s), "
                f"{waited_seconds:.1f} s."
            )
            return True
        if waited_seconds >= _MAP_READY_TIMEOUT_SECONDS:
            unreal.log_warning(
                f"{_LOG_PREFIX} Collision in {self.opening[1]} did not answer probe traces within "
                f"{_MAP_READY_TIMEOUT_SECONDS:.0f} s; continuing."
            )
            return True
        return False

    def _finish(self, state: str, **details: Any) -> None:
        global _active_run
        unreal.unregister_slate_post_tick_callback(self.handle)
        _active_run = None
        existing = self.existing or 0
        _write_status(
            self.config,
            state,
            rendered_scenes=self.rendered,
            existing_scenes=existing,
            skipped_maps=self.skipped_maps,
            **details,
        )
        unreal.log(
            f"{_LOG_PREFIX} Run {state}: rendered {self.rendered} scene(s), "
            f"{existing} already present, skipped maps: {self.skipped_maps or 'none'}."
        )
        if self.quit_on_finish:
            _quit_editor()


class _DeferredStart:
    """Wait for the asset registry and the first editor frames, then start."""

    def __init__(self, config_path: str, quit_on_finish: bool):
        self.config_path = config_path
        self.quit_on_finish = quit_on_finish
        self.settle_frames = _STARTUP_SETTLE_FRAMES
        self.handle = unreal.register_slate_post_tick_callback(self._tick)

    def _tick(self, _delta_seconds: float) -> None:
        if unreal.AssetRegistryHelpers.get_asset_registry().is_loading_assets():
            return
        self.settle_frames -= 1
        if self.settle_frames > 0:
            return
        global _pending_start
        unreal.unregister_slate_post_tick_callback(self.handle)
        _pending_start = None
        try:
            run(self.config_path, quit_on_finish=self.quit_on_finish)
        except Exception:
            unreal.log_error(f"{_LOG_PREFIX} Run failed to start:\n{traceback.format_exc()}")
            if self.quit_on_finish:
                _quit_editor()
