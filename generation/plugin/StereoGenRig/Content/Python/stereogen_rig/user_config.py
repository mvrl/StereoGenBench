"""Load and validate a StereoGenRig generation config (TOML or JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


BASELINE_MODES = ("gaussian", "uniform", "pairwise_uniform")
ADVANCED_SECTIONS = (
    "engine",
    "sequence",
    "camera_rig",
    "spawn",
    "render",
    "source_import",
    "postprocess",
)
STATE_DIR_NAME = "_stereogen"

# Release values per baseline mode: clamp range (gaussian), adjacent-gap range
# (uniform), and camera-pair distance range (pairwise_uniform).
DEFAULT_BASELINE_RANGE_CM = {
    "gaussian": (4.5, 8.5),
    "uniform": (1.0, 150.0),
    "pairwise_uniform": (10.0, 200.0),
}

_SECTION_KEYS = {
    "project": ("uproject", "engine_root"),
    "assets": ("maps", "characters", "animations"),
    "cameras": (
        "count",
        "baseline_mode",
        "baseline_range_cm",
        "baseline_mean_cm",
        "baseline_std_cm",
        "focal_length_range_mm",
        "sensor_width_mm",
        "resolution",
    ),
    "sequence": ("frame_count", "fps"),
    "run": (
        "output_dir",
        "scenes_per_map",
        "total_scenes",
        "seed",
        "host_python",
        "ffmpeg",
        "ffprobe",
    ),
    "spawn": None,
    "advanced": None,
}
_SPAWN_KEYS = ("points_cm", "trusted")


class ConfigError(ValueError):
    """The config file is malformed or describes an impossible setup."""


@dataclass(frozen=True)
class MapSpawn:
    """Fixed character spawn points for one map, in Unreal centimetres."""

    points_cm: Tuple[Tuple[float, float, float], ...]
    trusted: bool = False


@dataclass(frozen=True)
class UserConfig:
    source_path: str
    uproject: str
    engine_root: str
    maps: Tuple[str, ...]
    characters: Tuple[str, ...]
    animations: Tuple[str, ...]
    camera_count: int
    baseline_mode: str
    baseline_range_cm: Tuple[float, float]
    baseline_mean_cm: float
    baseline_std_cm: float
    focal_length_range_mm: Tuple[float, float]
    sensor_width_mm: float
    resolution: Tuple[int, int]
    frame_count: int
    fps: int
    output_dir: str
    scenes_per_map: int
    total_scenes: Optional[int]
    seed: Optional[int]
    host_python: str
    ffmpeg: str
    ffprobe: str
    spawn: Mapping[str, MapSpawn] = field(default_factory=dict)
    advanced: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def state_dir(self) -> str:
        """Run status, generated spawn registry, and the trajectory bank."""
        return str(Path(self.output_dir) / STATE_DIR_NAME)

    @property
    def requested_scene_count(self) -> int:
        if self.total_scenes is not None:
            return self.total_scenes
        return self.scenes_per_map * len(self.maps)


def load_config(path) -> UserConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"Config file does not exist: {config_path}")
    return parse_config(_read_raw(config_path), config_path)


def parse_config(raw: Mapping[str, Any], config_path) -> UserConfig:
    """Validate a decoded config; relative paths resolve against the file."""
    config_path = Path(config_path)
    base_dir = config_path.parent
    if not isinstance(raw, Mapping):
        raise ConfigError("The config root must be a table.")
    _reject_unknown_keys("config", raw, tuple(_SECTION_KEYS))

    sections = {name: _section(raw, name) for name in _SECTION_KEYS}
    for name, allowed in _SECTION_KEYS.items():
        if allowed is not None:
            _reject_unknown_keys(f"[{name}]", sections[name], allowed)

    project, assets, cameras = sections["project"], sections["assets"], sections["cameras"]
    sequence, run = sections["sequence"], sections["run"]

    maps = _asset_paths(assets, "maps", required=True)
    characters = _asset_paths(assets, "characters", required=True)
    animations = _asset_paths(assets, "animations", required=True)

    camera_count = _int(cameras, "count", default=6, minimum=2)
    baseline_mode = str(cameras.get("baseline_mode", "uniform")).strip().lower().replace("-", "_")
    if baseline_mode not in BASELINE_MODES:
        raise ConfigError(
            f"[cameras] baseline_mode must be one of {', '.join(BASELINE_MODES)}; got {baseline_mode!r}."
        )
    baseline_range_cm = _float_pair(
        cameras, "baseline_range_cm", DEFAULT_BASELINE_RANGE_CM[baseline_mode]
    )
    if baseline_range_cm[0] <= 0.0:
        raise ConfigError("[cameras] baseline_range_cm must be positive.")
    if baseline_mode == "pairwise_uniform":
        minimum_span_cm = (camera_count - 1) * baseline_range_cm[0]
        if minimum_span_cm > baseline_range_cm[1]:
            raise ConfigError(
                f"[cameras] {camera_count} cameras spaced at least {baseline_range_cm[0]:g} cm apart "
                f"span {minimum_span_cm:g} cm, beyond the {baseline_range_cm[1]:g} cm maximum pair distance."
            )
    focal_length_range_mm = _float_pair(cameras, "focal_length_range_mm", (18.0, 85.0))
    if focal_length_range_mm[0] <= 0.0:
        raise ConfigError("[cameras] focal_length_range_mm must be positive.")
    resolution = _int_pair(cameras, "resolution", (1280, 1280))
    if min(resolution) < 16:
        raise ConfigError("[cameras] resolution must be at least 16 pixels per side.")

    output_dir = _path(run.get("output_dir", ""), base_dir)
    if not output_dir:
        raise ConfigError("[run] output_dir is required.")
    total_scenes = run.get("total_scenes")
    seed = run.get("seed")

    return UserConfig(
        source_path=str(config_path),
        uproject=_path(project.get("uproject", ""), base_dir),
        engine_root=_path(project.get("engine_root", ""), base_dir),
        maps=maps,
        characters=characters,
        animations=animations,
        camera_count=camera_count,
        baseline_mode=baseline_mode,
        baseline_range_cm=baseline_range_cm,
        baseline_mean_cm=_float(cameras, "baseline_mean_cm", default=6.38, minimum=0.0),
        baseline_std_cm=_float(cameras, "baseline_std_cm", default=0.5, minimum=0.0),
        focal_length_range_mm=focal_length_range_mm,
        sensor_width_mm=_float(cameras, "sensor_width_mm", default=23.76, minimum=1e-3),
        resolution=resolution,
        frame_count=_int(sequence, "frame_count", default=81, minimum=5),
        fps=_int(sequence, "fps", default=15, minimum=1),
        output_dir=output_dir,
        scenes_per_map=_int(run, "scenes_per_map", default=15, minimum=1),
        total_scenes=None if total_scenes is None else _int(run, "total_scenes", default=0, minimum=1),
        seed=None if seed is None else _int(run, "seed", default=0),
        host_python=str(run.get("host_python", "python")).strip() or "python",
        ffmpeg=str(run.get("ffmpeg", "ffmpeg")).strip() or "ffmpeg",
        ffprobe=str(run.get("ffprobe", "ffprobe")).strip() or "ffprobe",
        spawn=_spawn_entries(sections["spawn"], maps),
        advanced=_advanced_entries(sections["advanced"]),
    )


def spawn_point_registry(config: UserConfig) -> Dict[str, Any]:
    """Per-map spawn points in the engine's spawn-point registry schema."""
    maps: Dict[str, Any] = {}
    for index, (map_path, entry) in enumerate(config.spawn.items()):
        record: Dict[str, Any] = {
            "map_paths": [map_path],
            "fixed_spawn_locations_cm": [list(point) for point in entry.points_cm],
            "cycle_fixed_spawn_locations_per_scene": True,
        }
        if entry.trusted:
            record.update(
                respect_fixed_spawn_location_z=True,
                trust_fixed_spawn_ground_height=True,
                bypass_fixed_spawn_validation=True,
                validate_grounded_reachable_spawn_location=False,
                reject_actor_ground_snap_without_mesh_support=False,
                reject_initial_floor_trace_failure=False,
            )
        # The engine also matches registry keys against map names by substring.
        # A key made of "#" matches no map name, so entries apply by map path.
        maps["#" * (index + 1)] = record
    return {"version": 1, "maps": maps}


def format_spawn_block(map_path: str, points_cm: Sequence[Sequence[float]]) -> str:
    """A ``[spawn]`` TOML block for one map, ready to paste into a config."""
    rows = ",\n".join(
        "  [" + ", ".join(f"{float(value):.1f}" for value in point) + "]" for point in points_cm
    )
    return f'[spawn."{map_path}"]\npoints_cm = [\n{rows},\n]\n'


def _read_raw(config_path: Path) -> Mapping[str, Any]:
    suffix = config_path.suffix.lower()
    try:
        if suffix == ".json":
            return json.loads(config_path.read_text(encoding="utf-8"))
        if suffix == ".toml":
            import tomllib

            with config_path.open("rb") as handle:
                return tomllib.load(handle)
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"Could not parse {config_path}: {exc}") from exc
    raise ConfigError(f"Config must be a .toml or .json file: {config_path}")


def _section(raw: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"[{name}] must be a table.")
    return value


def _reject_unknown_keys(label: str, table: Mapping[str, Any], allowed: Sequence[str]) -> None:
    unknown = sorted(str(key) for key in table if key not in allowed)
    if unknown:
        raise ConfigError(
            f"{label} has unknown key(s): {', '.join(unknown)}. Allowed: {', '.join(allowed)}."
        )


def _path(value: Any, base_dir: Path) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve()).replace("\\", "/")


def _asset_paths(table: Mapping[str, Any], key: str, *, required: bool) -> Tuple[str, ...]:
    value = table.get(key, [])
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ConfigError(f"[assets] {key} must be a list of Unreal asset paths.")
    paths = []
    for item in value:
        asset_path = str(item).strip().replace("\\", "/").rstrip("/")
        asset_path = asset_path.split(".", 1)[0]
        if not asset_path.startswith("/"):
            raise ConfigError(
                f"[assets] {key}: {item!r} must be an Unreal path such as /Game/Folder/Asset."
            )
        if asset_path not in paths:
            paths.append(asset_path)
    if required and not paths:
        raise ConfigError(f"[assets] {key} must list at least one entry.")
    return tuple(paths)


def _int(table: Mapping[str, Any], key: str, *, default: int, minimum: Optional[int] = None) -> int:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{key} must be an integer; got {value!r}.")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{key} must be at least {minimum}; got {value}.")
    return value


def _float(table: Mapping[str, Any], key: str, *, default: float, minimum: Optional[float] = None) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{key} must be a number; got {value!r}.")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{key} must be at least {minimum:g}; got {value:g}.")
    return float(value)


def _float_pair(table: Mapping[str, Any], key: str, default: Tuple[float, float]) -> Tuple[float, float]:
    value = table.get(key, default)
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value)
    ):
        raise ConfigError(f"{key} must be [min, max]; got {value!r}.")
    low, high = float(value[0]), float(value[1])
    if low > high:
        raise ConfigError(f"{key} must be ordered [min, max]; got {value!r}.")
    return low, high


def _int_pair(table: Mapping[str, Any], key: str, default: Tuple[int, int]) -> Tuple[int, int]:
    value = table.get(key, default)
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ConfigError(f"{key} must be [width, height] in pixels; got {value!r}.")
    return int(value[0]), int(value[1])


def _spawn_entries(table: Mapping[str, Any], maps: Sequence[str]) -> Dict[str, MapSpawn]:
    entries: Dict[str, MapSpawn] = {}
    for raw_map_path, raw_entry in table.items():
        map_path = str(raw_map_path).strip().replace("\\", "/").split(".", 1)[0]
        label = f'[spawn."{raw_map_path}"]'
        if map_path not in maps:
            raise ConfigError(f"{label} names a map that [assets] maps does not list.")
        if not isinstance(raw_entry, Mapping):
            raise ConfigError(f"{label} must be a table.")
        _reject_unknown_keys(label, raw_entry, _SPAWN_KEYS)
        raw_points = raw_entry.get("points_cm", [])
        points = []
        for point in raw_points if isinstance(raw_points, (list, tuple)) else [None]:
            if (
                not isinstance(point, (list, tuple))
                or len(point) != 3
                or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in point)
            ):
                raise ConfigError(f"{label} points_cm must be a list of [x, y, z] points.")
            points.append((float(point[0]), float(point[1]), float(point[2])))
        if not points:
            raise ConfigError(f"{label} points_cm must list at least one point.")
        trusted = raw_entry.get("trusted", False)
        if not isinstance(trusted, bool):
            raise ConfigError(f"{label} trusted must be true or false.")
        entries[map_path] = MapSpawn(points_cm=tuple(points), trusted=trusted)
    return entries


def _advanced_entries(table: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    _reject_unknown_keys("[advanced]", table, ADVANCED_SECTIONS)
    entries: Dict[str, Dict[str, Any]] = {}
    for section_name, overrides in table.items():
        if not isinstance(overrides, Mapping):
            raise ConfigError(f"[advanced.{section_name}] must be a table.")
        entries[section_name] = dict(overrides)
    return entries
