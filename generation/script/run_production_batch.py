import importlib
import importlib.util
import os
import sys
from pathlib import Path


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)


def _load_local_batch_module():
    module_path = os.path.join(SCRIPT_DIR, "run_render_process_delete_batch.py")
    spec = importlib.util.spec_from_file_location("_local_run_render_process_delete_batch", module_path)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"Could not load batch module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def _env_optional_int(name: str, default):
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return default
    try:
        return int(str(raw_value).strip())
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return float(default)
    try:
        return float(str(raw_value).strip())
    except Exception:
        return float(default)


def _env_str(name: str, default: str) -> str:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return str(default)
    return str(raw_value).strip() or str(default)


def _env_list(name: str, default, *, path_list: bool = False):
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return list(default)
    normalized_value = str(raw_value).strip()
    if path_list:
        parts = normalized_value.split(os.pathsep)
    else:
        parts = normalized_value.replace(";", ",").split(",")
    return [part.strip() for part in parts if part.strip()]


def _env_float_list(name: str, default):
    values = _env_list(name, default)
    parsed_values = []
    for value in values:
        try:
            parsed_values.append(float(str(value).strip()))
        except Exception:
            continue
    return parsed_values if parsed_values else list(default)


def _project_content_root_path() -> Path:
    configured_root = os.environ.get("STEREO_PROJECT_CONTENT_ROOT", "").strip()
    if configured_root:
        return Path(configured_root)

    repo_root = Path(SCRIPT_DIR).parent
    nested_content_root = repo_root / "StereoDataset" / "Content"
    if nested_content_root.is_dir():
        return nested_content_root
    return repo_root / "Content"


# Production v4 defaults. Edit these constants, then run this script in Unreal's Python environment.
USE_DISCOVERED_MAPS = _env_bool("STEREO_USE_DISCOVERED_MAPS", True)
MAP_PATHS = _env_list("STEREO_MAP_PATHS", [])
EXCLUDED_MAP_PATHS = _env_list("STEREO_EXCLUDED_MAP_PATHS", [])
EXCLUDED_MAP_PATH_PREFIXES = _env_list("STEREO_EXCLUDED_MAP_PATH_PREFIXES", [
    "/Game/AbandonedPowerPlant",
    "/Game/ParagonProps",
    "/Game/ROCKY_SAND_PACK",
])
MAP_GROUP_SCENE_QUOTA = _env_int("STEREO_MAP_GROUP_SCENE_QUOTA", 40)
TOTAL_SCENE_LIMIT = _env_optional_int("STEREO_TOTAL_SCENE_LIMIT", None)
RANDOM_SEED = _env_optional_int("STEREO_RANDOM_SEED", None)
OUTPUT_DIR = _env_str("STEREO_OUTPUT_DIR", "./_workspace/OutputProduction_v4")
FALLBACK_OUTPUT_DIRS = _env_list("STEREO_FALLBACK_OUTPUT_DIRS", [
    "./_workspace_alt/OutputProduction_v4",
    "./_workspace/OutputProduction_v4",
], path_list=True)
PRIORITY_SCAN_OUTPUT_DIR = _env_str("STEREO_PRIORITY_SCAN_OUTPUT_DIR", "./_workspace/OutputProduction_v3")
PRIORITY_SCAN_FALLBACK_OUTPUT_DIRS = _env_list("STEREO_PRIORITY_SCAN_FALLBACK_OUTPUT_DIRS", [
    "./_workspace_alt/OutputProduction_v3",
    "./_workspace/OutputProduction_v3",
], path_list=True)
OUTPUT_MIN_FREE_GB = _env_float("STEREO_OUTPUT_MIN_FREE_GB", 10.0)
RESUME_FROM_EXISTING_OUTPUT = _env_bool("STEREO_RESUME_FROM_EXISTING_OUTPUT", True)
HOST_PYTHON_EXECUTABLE = _env_str("STEREO_HOST_PYTHON_EXECUTABLE", "python")
RGB_CRF = _env_int("STEREO_RGB_CRF", 18)
CAMERA_COUNT = _env_int("STEREO_CAMERA_COUNT", 6)
IMPORT_LOCAL_FBX_ASSETS = _env_bool("STEREO_IMPORT_LOCAL_FBX_ASSETS", True)
REIMPORT_LOCAL_FBX_ASSETS = _env_bool("STEREO_REIMPORT_LOCAL_FBX_ASSETS", False)
MAX_SCENE_GENERATION_ATTEMPTS = _env_int("STEREO_MAX_SCENE_GENERATION_ATTEMPTS", 120)
MAX_SPAWN_BATCH_SCENE_BUILD_ATTEMPTS = _env_int("STEREO_MAX_SPAWN_BATCH_SCENE_BUILD_ATTEMPTS", 4)
MAX_RENDER_RETRIES_PER_SCENE = _env_int("STEREO_MAX_RENDER_RETRIES_PER_SCENE", 6)
PREFERRED_FIRST_MAP = _env_str("STEREO_PREFERRED_FIRST_MAP", "")
BASELINE_DISTRIBUTION_MODE = _env_str("STEREO_BASELINE_DISTRIBUTION_MODE", "uniform")
BASELINE_UNIFORM_MIN_CM = _env_float("STEREO_BASELINE_UNIFORM_MIN_CM", 1.0)
BASELINE_UNIFORM_MAX_CM = _env_float("STEREO_BASELINE_UNIFORM_MAX_CM", 150.0)
PAIRWISE_UNIFORM_MIN_CM = _env_float("STEREO_PAIRWISE_UNIFORM_MIN_CM", 10.0)
PAIRWISE_UNIFORM_MAX_CM = _env_float("STEREO_PAIRWISE_UNIFORM_MAX_CM", 200.0)
PAIRWISE_UNIFORM_BIN_SIZE_CM = _env_float("STEREO_PAIRWISE_UNIFORM_BIN_SIZE_CM", 10.0)
PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM = _env_float("STEREO_PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM", 10.0)
PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM = _env_float("STEREO_PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM", 200.0)
PAIRWISE_UNIFORM_CANDIDATE_COUNT = _env_int("STEREO_PAIRWISE_UNIFORM_CANDIDATE_COUNT", 96)
PAIRWISE_UNIFORM_HISTOGRAM_PATH = _env_str("STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH", "")
CHARACTER_GROUND_OFFSET_CM = _env_float("STEREO_CHARACTER_GROUND_OFFSET_CM", 0.0)
VALIDATE_GROUND_CONTACT = _env_bool("STEREO_VALIDATE_GROUND_CONTACT", True)
GROUND_CONTACT_CLEARANCE_CM = _env_float("STEREO_GROUND_CONTACT_CLEARANCE_CM", -1.0)
MAX_GROUND_HOVER_CM = _env_float("STEREO_MAX_GROUND_HOVER_CM", 2.0)
MAX_SUPPORT_FOOT_HOVER_CM = _env_float("STEREO_MAX_SUPPORT_FOOT_HOVER_CM", 2.0)
FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG = _env_bool(
    "STEREO_FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG",
    False,
)
CHARACTER_CAMERA_FACING_YAW_OFFSET_DEG = _env_float(
    "STEREO_CHARACTER_CAMERA_FACING_YAW_OFFSET_DEG",
    0.0,
)
FIXED_CHARACTER_YAW_OFFSET_AFTER_RIG_DEG = _env_float(
    "STEREO_FIXED_CHARACTER_YAW_OFFSET_AFTER_RIG_DEG",
    0.0,
)
ALIGN_CHARACTER_YAW_TO_INITIAL_CAMERA_FORWARD_AFTER_RIG = _env_bool(
    "STEREO_ALIGN_CHARACTER_YAW_TO_INITIAL_CAMERA_FORWARD_AFTER_RIG",
    False,
)
CHARACTER_CAMERA_FORWARD_RELATIVE_YAW_OFFSET_DEG = _env_float(
    "STEREO_CHARACTER_CAMERA_FORWARD_RELATIVE_YAW_OFFSET_DEG",
    -90.0,
)
REJECT_INITIAL_FLOOR_TRACE_FAILURE = _env_bool(
    "STEREO_REJECT_INITIAL_FLOOR_TRACE_FAILURE",
    _env_bool("STEREO_BETA_SPAWN_GRID_FALLBACK", False),
)
GLOBAL_CAMERA_TRAJECTORY_LIBRARY_PATH = _env_str(
    "STEREO_GLOBAL_TRAJECTORY_LIBRARY_PATH",
    str(Path(SCRIPT_DIR).parent / "all_camera_trajectories_camera_major.json"),
)
GLOBAL_CAMERA_TRAJECTORY_LIBRARY_SAMPLE_COUNT = _env_int("STEREO_GLOBAL_TRAJECTORY_LIBRARY_SAMPLE_COUNT", 8)
ENABLE_SPAWN_POINT_TRAJECTORY_BANK = _env_bool("STEREO_ENABLE_SPAWN_POINT_TRAJECTORY_BANK", True)
ENABLE_PERSISTENT_TRAJECTORY_KEY_REGISTRY = _env_bool(
    "STEREO_ENABLE_PERSISTENT_TRAJECTORY_KEY_REGISTRY",
    False,
)
PERSISTENT_TRAJECTORY_KEY_REGISTRY_DIR = _env_str(
    "STEREO_PERSISTENT_TRAJECTORY_KEY_REGISTRY_DIR",
    "",
)
PERSISTENT_TRAJECTORY_KEY_REGISTRY_SCAN_EXISTING_OUTPUTS = _env_bool(
    "STEREO_PERSISTENT_TRAJECTORY_KEY_REGISTRY_SCAN_EXISTING_OUTPUTS",
    True,
)
BETA_SPAWN_GRID_FALLBACK_ENABLED = _env_bool("STEREO_BETA_SPAWN_GRID_FALLBACK", False)
BETA_SPAWN_GRID_RADIUS_CM = _env_float("STEREO_BETA_SPAWN_GRID_RADIUS_CM", 12000.0)
BETA_SPAWN_GRID_SPACING_CM = _env_float("STEREO_BETA_SPAWN_GRID_SPACING_CM", 500.0)
BETA_SPAWN_GRID_CANDIDATE_Z_CM = _env_float("STEREO_BETA_SPAWN_GRID_CANDIDATE_Z_CM", 0.0)
BETA_SPAWN_GRID_MAX_CANDIDATES = _env_int("STEREO_BETA_SPAWN_GRID_MAX_CANDIDATES", 3000)
BETA_SPAWN_GRID_RESPECT_CENTRAL_AREA = _env_bool("STEREO_BETA_SPAWN_GRID_RESPECT_CENTRAL_AREA", False)
BETA_SPAWN_GRID_TRACE_CHANNELS = _env_list(
    "STEREO_BETA_SPAWN_GRID_TRACE_CHANNELS",
    ["VISIBILITY", "CAMERA"],
)
BETA_SPAWN_GRID_OBJECT_TYPES = _env_list(
    "STEREO_BETA_SPAWN_GRID_OBJECT_TYPES",
    ["WORLD_STATIC", "WORLD_DYNAMIC", "PHYSICS_BODY"],
)
BETA_SPAWN_GRID_SPHERE_OBJECT_TYPES = _env_list(
    "STEREO_BETA_SPAWN_GRID_SPHERE_OBJECT_TYPES",
    ["WORLD_STATIC"],
)
BETA_SPAWN_GRID_SPHERE_RADII_CM = _env_float_list(
    "STEREO_BETA_SPAWN_GRID_SPHERE_RADII_CM",
    [10.0, 25.0],
)
BETA_SPAWN_GRID_USE_NAV_PROJECTION = _env_bool("STEREO_BETA_SPAWN_GRID_USE_NAV_PROJECTION", True)
BETA_SPAWN_GRID_DETAIL_LOG_COUNT = _env_int("STEREO_BETA_SPAWN_GRID_DETAIL_LOG_COUNT", 20)
BETA_SPAWN_GRID_CACHE_ENABLED = _env_bool("STEREO_BETA_SPAWN_GRID_CACHE_ENABLED", True)
BETA_AUTO_DROP_FLOATING_POSE = _env_bool(
    "STEREO_BETA_AUTO_DROP_FLOATING_POSE",
    BETA_SPAWN_GRID_FALLBACK_ENABLED,
)
BETA_AUTO_DROP_MAX_CM = _env_float("STEREO_BETA_AUTO_DROP_MAX_CM", 30.0)
BETA_AUTO_LIFT_PENETRATING_POSE = _env_bool("STEREO_BETA_AUTO_LIFT_PENETRATING_POSE", False)
BETA_AUTO_LIFT_MAX_CM = _env_float("STEREO_BETA_AUTO_LIFT_MAX_CM", 30.0)
BETA_ALLOW_SUPPORT_FOOT_PENETRATION_DEBUG = _env_bool(
    "STEREO_BETA_ALLOW_SUPPORT_FOOT_PENETRATION_DEBUG",
    False,
)
BETA_SUPPORT_FOOT_PENETRATION_DEBUG_MAX_CM = _env_float(
    "STEREO_BETA_SUPPORT_FOOT_PENETRATION_DEBUG_MAX_CM",
    15.0,
)
USE_CANONICAL_FOOT_CONTACT_BOTTOM = _env_bool("STEREO_USE_CANONICAL_FOOT_CONTACT_BOTTOM", True)
FALLBACK_FOOT_BONE_TO_SOLE_OFFSET_CM = _env_float("STEREO_FALLBACK_FOOT_BONE_TO_SOLE_OFFSET_CM", 0.0)
SKIP_MESH_BOUNDS_GROUND_ALIGNMENT_WITH_FOOT_CONTACTS = _env_bool(
    "STEREO_SKIP_MESH_BOUNDS_GROUND_ALIGNMENT_WITH_FOOT_CONTACTS",
    True,
)
REJECT_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT = _env_bool(
    "STEREO_REJECT_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT",
    True,
)
ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT_MIN_CM = _env_float(
    "STEREO_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT_MIN_CM",
    2.0,
)
PREFER_GROUND_HIT_NEAREST_CANDIDATE_Z = _env_bool(
    "STEREO_PREFER_GROUND_HIT_NEAREST_CANDIDATE_Z",
    True,
)
GROUND_HIT_ABOVE_CANDIDATE_TOLERANCE_CM = _env_float(
    "STEREO_GROUND_HIT_ABOVE_CANDIDATE_TOLERANCE_CM",
    150.0,
)
APPLY_SHADOW_STABILITY_CVARS = _env_bool("STEREO_APPLY_SHADOW_STABILITY_CVARS", True)
DISABLE_DEPTH_OF_FIELD = _env_bool("STEREO_DISABLE_DEPTH_OF_FIELD", True)
RENDER_ENGINE_WARM_UP_COUNT = _env_int("STEREO_RENDER_ENGINE_WARM_UP_COUNT", 0)
RENDER_WARM_UP_COUNT = _env_int("STEREO_RENDER_WARM_UP_COUNT", 0)
RENDER_USE_CAMERA_CUT_FOR_WARM_UP = _env_bool("STEREO_RENDER_USE_CAMERA_CUT_FOR_WARM_UP", False)
RENDER_RGB_DISABLE_MULTISAMPLE_EFFECTS = _env_bool(
    "STEREO_RENDER_RGB_DISABLE_MULTISAMPLE_EFFECTS",
    False,
)
RENDER_OVERRIDE_ANTI_ALIASING = _env_bool("STEREO_RENDER_OVERRIDE_ANTI_ALIASING", False)
RENDER_ANTI_ALIASING_METHOD = _env_str("STEREO_RENDER_ANTI_ALIASING_METHOD", "")
RENDER_TEMPORAL_SAMPLE_COUNT = _env_int("STEREO_RENDER_TEMPORAL_SAMPLE_COUNT", 0)
RENDER_SPATIAL_SAMPLE_COUNT = _env_int("STEREO_RENDER_SPATIAL_SAMPLE_COUNT", 0)
RENDER_APPLY_CLEAN_SNAPSHOT_CVARS = _env_bool(
    "STEREO_RENDER_APPLY_CLEAN_SNAPSHOT_CVARS",
    False,
)

_AUTO_EXCLUDED_NAME_TOKENS = (
    "overview",
    "preview",
    "showroom",
    "breakdown",
    "lighting",
    "asset_overview",
    "asset_showcase",
    "example",
)
_AUTO_EXCLUDED_PATH_PARTS = (
    "PackedLevels",
    "Sub-Levels",
)


def _reload_dataset_engine_modules():
    module_names = (
        "ue_dataset_engine.models",
        "ue_dataset_engine.config",
        "ue_dataset_engine.asset_utils",
        "ue_dataset_engine.source_importer",
        "ue_dataset_engine.scene_builder",
        "ue_dataset_engine.sequence_builder",
        "ue_dataset_engine.mrq_utils",
        "ue_dataset_engine.postprocess_bridge",
        "ue_dataset_engine.engine",
    )

    for module_name in module_names:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
        else:
            importlib.import_module(module_name)


def _normalize_asset_path(asset_path: str) -> str:
    normalized_path = str(asset_path or "").strip().replace("\\", "/")
    if "." in normalized_path:
        normalized_path = normalized_path.split(".", 1)[0]
    return normalized_path


def _is_v4_auto_excluded_map_name(map_name: str) -> bool:
    normalized_map_name = str(map_name or "").strip().lower()
    if not normalized_map_name:
        return False
    return any(token in normalized_map_name for token in _AUTO_EXCLUDED_NAME_TOKENS)


def _discover_v4_project_map_paths():
    project_content_root = _project_content_root_path()
    if not project_content_root.is_dir():
        raise RuntimeError(f"Project Content directory does not exist: {project_content_root}")

    discovered_paths = []
    seen = set()
    for umap_path in sorted(project_content_root.rglob("*.umap")):
        if any(excluded_part in umap_path.parts for excluded_part in _AUTO_EXCLUDED_PATH_PARTS):
            continue
        if _is_v4_auto_excluded_map_name(umap_path.stem):
            continue
        relative_path = umap_path.relative_to(project_content_root).with_suffix("")
        normalized_map_path = _normalize_asset_path("/Game/" + str(relative_path))
        if not normalized_map_path or normalized_map_path in seen:
            continue
        seen.add(normalized_map_path)
        discovered_paths.append(normalized_map_path)

    if not discovered_paths:
        raise RuntimeError(f"No eligible .umap files were found under: {project_content_root}")
    return discovered_paths


def resolve_map_paths():
    if USE_DISCOVERED_MAPS:
        candidate_paths = _discover_v4_project_map_paths()
    elif MAP_PATHS:
        candidate_paths = list(MAP_PATHS)
    else:
        candidate_paths = _discover_v4_project_map_paths()

    normalized_excluded_paths = {
        _normalize_asset_path(map_path)
        for map_path in EXCLUDED_MAP_PATHS
        if _normalize_asset_path(map_path)
    }
    normalized_excluded_prefixes = tuple(
        _normalize_asset_path(map_path_prefix).lower().rstrip("/")
        for map_path_prefix in EXCLUDED_MAP_PATH_PREFIXES
        if _normalize_asset_path(map_path_prefix)
    )
    filtered_paths = []
    seen = set()
    for map_path in candidate_paths:
        normalized_map_path = _normalize_asset_path(map_path)
        if not normalized_map_path or normalized_map_path in seen:
            continue
        if normalized_map_path in normalized_excluded_paths:
            print(f"[DatasetEngine] Excluding map from production v4 pool: {normalized_map_path}")
            continue
        normalized_map_path_lower = normalized_map_path.lower()
        if any(
            normalized_map_path_lower == excluded_prefix
            or normalized_map_path_lower.startswith(excluded_prefix + "/")
            for excluded_prefix in normalized_excluded_prefixes
        ):
            print(f"[DatasetEngine] Excluding map family from production v4 pool: {normalized_map_path}")
            continue
        seen.add(normalized_map_path)
        filtered_paths.append(normalized_map_path)
    return filtered_paths


def _build_map_name_aliases_by_primary(map_paths, asset_utils_module):
    aliases_by_primary = {}
    for map_path in map_paths or ():
        primary_name = asset_utils_module.resolved_map_name(map_path)
        if not primary_name:
            continue
        merged_aliases = aliases_by_primary.setdefault(primary_name, [])
        for alias in asset_utils_module.map_name_aliases(map_path, primary_name):
            if alias not in merged_aliases:
                merged_aliases.append(alias)
    return aliases_by_primary


def _scan_outputproduction_v3_scene_counts(map_paths, asset_utils_module, config_module, mrq_utils_module):
    aliases_by_primary = _build_map_name_aliases_by_primary(map_paths, asset_utils_module)
    scan_config = config_module.build_default_config()
    scan_config.render.output_fallback_dirs = list(PRIORITY_SCAN_FALLBACK_OUTPUT_DIRS)
    scan_config.render.resume_scene_index_from_existing_output = True
    output_state = mrq_utils_module.scan_existing_output_state(
        PRIORITY_SCAN_OUTPUT_DIR,
        scan_config,
        map_names=list(aliases_by_primary.keys()),
        map_name_aliases_by_primary=aliases_by_primary,
    )
    return dict(output_state.get("scene_counts_by_map", {}))


def _build_v4_grouped_schedule(map_paths, batch_module, asset_utils_module, v3_scene_counts_by_primary):
    grouped_paths = {}
    for map_path in map_paths:
        group_key = str(asset_utils_module.map_root_name(map_path) or "").strip()
        if not group_key:
            group_key = str(asset_utils_module.resolved_map_name(map_path) or map_path).strip()
        grouped_paths.setdefault(group_key, []).append(map_path)

    group_records = []
    for group_key, group_map_paths in grouped_paths.items():
        path_records = []
        for map_path in group_map_paths:
            primary_name = str(asset_utils_module.resolved_map_name(map_path) or map_path).strip()
            existing_scene_count = int(v3_scene_counts_by_primary.get(primary_name, 0))
            path_records.append(
                {
                    "map_path": map_path,
                    "primary_name": primary_name,
                    "existing_scene_count": existing_scene_count,
                }
            )

        path_records.sort(
            key=lambda record: (
                0 if int(record["existing_scene_count"]) <= 0 else 1,
                int(record["existing_scene_count"]),
                str(record["primary_name"]).lower(),
                str(record["map_path"]).lower(),
            )
        )
        path_count = len(path_records)
        group_quotas = batch_module.distribute_scene_quotas(
            map_count=path_count,
            total_scenes=int(MAP_GROUP_SCENE_QUOTA),
            max_scenes_per_map=int(MAP_GROUP_SCENE_QUOTA),
        )
        group_records.append(
            {
                "group_key": group_key,
                "path_records": path_records,
                "quotas": group_quotas,
                "unrun_path_count": sum(
                    1 for record in path_records if int(record["existing_scene_count"]) <= 0
                ),
                "minimum_existing_scene_count": min(
                    int(record["existing_scene_count"]) for record in path_records
                ),
                "total_existing_scene_count": sum(
                    int(record["existing_scene_count"]) for record in path_records
                ),
            }
        )

    group_records.sort(
        key=lambda record: (
            0 if int(record["unrun_path_count"]) > 0 else 1,
            -int(record["unrun_path_count"]),
            int(record["minimum_existing_scene_count"]),
            int(record["total_existing_scene_count"]),
            str(record["group_key"]).lower(),
        )
    )

    ordered_map_paths = []
    ordered_map_quotas = []
    for group_record in group_records:
        for path_record, quota in zip(group_record["path_records"], group_record["quotas"]):
            ordered_map_paths.append(str(path_record["map_path"]))
            ordered_map_quotas.append(int(quota))

    return ordered_map_paths, ordered_map_quotas, group_records


def _log_v4_schedule(group_records):
    total_groups = len(group_records)
    total_maps = sum(len(group_record["path_records"]) for group_record in group_records)
    total_scenes = sum(sum(group_record["quotas"]) for group_record in group_records)
    print(
        "[DatasetEngine] Production v4 grouped schedule prepared | "
        f"groups={total_groups} | map_paths={total_maps} | total_scenes={total_scenes} | "
        f"total_limit={TOTAL_SCENE_LIMIT if TOTAL_SCENE_LIMIT is not None else total_scenes} | "
        f"group_quota={int(MAP_GROUP_SCENE_QUOTA)} | baseline_mode={BASELINE_DISTRIBUTION_MODE} | "
        f"beta_spawn_grid_fallback={BETA_SPAWN_GRID_FALLBACK_ENABLED}"
    )
    for group_record in group_records:
        quota_summary = ", ".join(
            f"{path_record['primary_name']}:{int(quota)}"
            f"(v3={int(path_record['existing_scene_count'])})"
            for path_record, quota in zip(group_record["path_records"], group_record["quotas"])
        )
        print(
            "[DatasetEngine] v4 group | "
            f"group={group_record['group_key']} | "
            f"unrun_paths={int(group_record['unrun_path_count'])} | "
            f"existing_total={int(group_record['total_existing_scene_count'])} | "
            f"quota_plan=[{quota_summary}]"
        )


def build_production_config():
    _reload_dataset_engine_modules()
    batch_module = _load_local_batch_module()
    config_module = importlib.import_module("ue_dataset_engine.config")
    asset_utils_module = importlib.import_module("ue_dataset_engine.asset_utils")
    mrq_utils_module = importlib.import_module("ue_dataset_engine.mrq_utils")

    discovered_map_paths = resolve_map_paths()
    if not discovered_map_paths:
        raise RuntimeError("No map paths were resolved for production v4.")

    v3_scene_counts_by_primary = _scan_outputproduction_v3_scene_counts(
        discovered_map_paths,
        asset_utils_module,
        config_module,
        mrq_utils_module,
    )
    ordered_map_paths, ordered_map_quotas, group_records = _build_v4_grouped_schedule(
        discovered_map_paths,
        batch_module,
        asset_utils_module,
        v3_scene_counts_by_primary,
    )
    total_scenes = int(sum(ordered_map_quotas))
    configured_total_scene_limit = (
        max(0, int(TOTAL_SCENE_LIMIT)) if TOTAL_SCENE_LIMIT is not None else total_scenes
    )
    per_map_cap = max([int(MAP_GROUP_SCENE_QUOTA)] + [int(quota) for quota in ordered_map_quotas])

    config = batch_module.build_render_process_delete_config(
        map_paths=ordered_map_paths,
        total_scenes=configured_total_scene_limit,
        scenes_per_map=per_map_cap,
        random_seed=RANDOM_SEED,
        output_dir=OUTPUT_DIR,
        host_python_executable=HOST_PYTHON_EXECUTABLE,
        rgb_crf=RGB_CRF,
        camera_count=CAMERA_COUNT,
    )

    config.map_candidates = list(ordered_map_paths)
    config.map_scene_quotas = [int(quota) for quota in ordered_map_quotas]
    config.total_scene_limit = configured_total_scene_limit
    config.scenes_per_map = per_map_cap
    config.round_robin_maps = False
    config.max_scene_generation_attempts = MAX_SCENE_GENERATION_ATTEMPTS
    config.max_render_retries_per_scene = MAX_RENDER_RETRIES_PER_SCENE
    config.preferred_first_map = PREFERRED_FIRST_MAP or (ordered_map_paths[0] if ordered_map_paths else "")
    config.preferred_map_order = list(ordered_map_paths)
    config.source_import.enabled = IMPORT_LOCAL_FBX_ASSETS
    config.source_import.replace_existing_assets = REIMPORT_LOCAL_FBX_ASSETS
    config.render.overwrite_existing_output = False
    config.render.output_fallback_dirs = list(FALLBACK_OUTPUT_DIRS)
    config.render.output_min_free_bytes = int(OUTPUT_MIN_FREE_GB * (1024 ** 3))
    config.render.resume_scene_index_from_existing_output = RESUME_FROM_EXISTING_OUTPUT
    config.postprocess.host_python_executable = HOST_PYTHON_EXECUTABLE
    config.postprocess.rgb_crf = RGB_CRF
    config.camera_rig.camera_count = int(CAMERA_COUNT)
    config.camera_rig.baseline_distribution_mode = str(BASELINE_DISTRIBUTION_MODE or "gaussian")
    config.camera_rig.baseline_uniform_min_cm = float(BASELINE_UNIFORM_MIN_CM)
    config.camera_rig.baseline_uniform_max_cm = float(BASELINE_UNIFORM_MAX_CM)
    config.camera_rig.pairwise_uniform_min_cm = float(PAIRWISE_UNIFORM_MIN_CM)
    config.camera_rig.pairwise_uniform_max_cm = float(PAIRWISE_UNIFORM_MAX_CM)
    config.camera_rig.pairwise_uniform_bin_size_cm = float(PAIRWISE_UNIFORM_BIN_SIZE_CM)
    config.camera_rig.pairwise_uniform_min_adjacent_gap_cm = float(PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM)
    config.camera_rig.pairwise_uniform_max_total_span_cm = float(PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM)
    config.camera_rig.pairwise_uniform_candidate_count = int(PAIRWISE_UNIFORM_CANDIDATE_COUNT)
    config.camera_rig.pairwise_uniform_histogram_path = (
        PAIRWISE_UNIFORM_HISTOGRAM_PATH
        or str(Path(OUTPUT_DIR) / "_pairwise_uniform_baseline_histogram.json")
    )
    config.camera_rig.enable_spawn_point_trajectory_bank = bool(ENABLE_SPAWN_POINT_TRAJECTORY_BANK)
    config.camera_rig.enable_persistent_trajectory_key_registry = bool(
        ENABLE_PERSISTENT_TRAJECTORY_KEY_REGISTRY
    )
    config.camera_rig.persistent_trajectory_key_registry_dir = PERSISTENT_TRAJECTORY_KEY_REGISTRY_DIR
    config.camera_rig.persistent_trajectory_key_registry_scan_existing_outputs = bool(
        PERSISTENT_TRAJECTORY_KEY_REGISTRY_SCAN_EXISTING_OUTPUTS
    )
    config.camera_rig.enable_global_camera_trajectory_library = True
    config.camera_rig.global_camera_trajectory_library_path = GLOBAL_CAMERA_TRAJECTORY_LIBRARY_PATH
    config.camera_rig.global_camera_trajectory_library_sample_count = GLOBAL_CAMERA_TRAJECTORY_LIBRARY_SAMPLE_COUNT
    config.camera_rig.max_spawn_batch_scene_build_attempts = MAX_SPAWN_BATCH_SCENE_BUILD_ATTEMPTS
    config.spawn.hard_lock_character_actor_and_mesh_rotation_zero = True
    config.spawn.auto_correct_mesh_component_rotation = False
    config.spawn.align_character_to_initial_camera_after_rig = bool(FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG)
    config.spawn.align_character_to_camera_trajectory_after_rig = bool(FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG)
    config.spawn.force_character_camera_facing_after_rig = bool(FORCE_CHARACTER_CAMERA_FACING_AFTER_RIG)
    config.spawn.character_camera_facing_yaw_offset_deg = float(CHARACTER_CAMERA_FACING_YAW_OFFSET_DEG)
    config.spawn.fixed_character_yaw_offset_after_rig_deg = float(FIXED_CHARACTER_YAW_OFFSET_AFTER_RIG_DEG)
    config.spawn.align_character_yaw_to_initial_camera_forward_after_rig = bool(
        ALIGN_CHARACTER_YAW_TO_INITIAL_CAMERA_FORWARD_AFTER_RIG
    )
    config.spawn.character_camera_forward_relative_yaw_offset_deg = float(
        CHARACTER_CAMERA_FORWARD_RELATIVE_YAW_OFFSET_DEG
    )
    config.spawn.validate_grounded_reachable_spawn_location = False
    config.spawn.character_ground_offset_cm = float(CHARACTER_GROUND_OFFSET_CM)
    config.spawn.validate_ground_contact = bool(VALIDATE_GROUND_CONTACT)
    config.spawn.ground_contact_clearance_cm = float(GROUND_CONTACT_CLEARANCE_CM)
    config.spawn.max_ground_hover_cm = float(MAX_GROUND_HOVER_CM)
    config.spawn.max_support_foot_hover_cm = float(MAX_SUPPORT_FOOT_HOVER_CM)
    config.spawn.reject_initial_floor_trace_failure = bool(REJECT_INITIAL_FLOOR_TRACE_FAILURE)
    config.spawn.beta_auto_drop_floating_pose_enabled = bool(BETA_AUTO_DROP_FLOATING_POSE)
    config.spawn.beta_auto_drop_max_cm = float(BETA_AUTO_DROP_MAX_CM)
    config.spawn.beta_auto_lift_penetrating_pose_enabled = bool(BETA_AUTO_LIFT_PENETRATING_POSE)
    config.spawn.beta_auto_lift_max_cm = float(BETA_AUTO_LIFT_MAX_CM)
    config.spawn.beta_allow_support_foot_penetration_debug = bool(BETA_ALLOW_SUPPORT_FOOT_PENETRATION_DEBUG)
    config.spawn.beta_support_foot_penetration_debug_max_cm = float(BETA_SUPPORT_FOOT_PENETRATION_DEBUG_MAX_CM)
    config.spawn.use_canonical_foot_contact_bottom = bool(USE_CANONICAL_FOOT_CONTACT_BOTTOM)
    config.spawn.fallback_foot_bone_to_sole_offset_cm = float(FALLBACK_FOOT_BONE_TO_SOLE_OFFSET_CM)
    config.spawn.skip_mesh_bounds_ground_alignment_when_foot_contacts_available = bool(
        SKIP_MESH_BOUNDS_GROUND_ALIGNMENT_WITH_FOOT_CONTACTS
    )
    config.spawn.reject_actor_ground_snap_without_mesh_support = bool(
        REJECT_ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT
    )
    config.spawn.actor_ground_snap_without_mesh_support_min_cm = float(
        ACTOR_GROUND_SNAP_WITHOUT_MESH_SUPPORT_MIN_CM
    )
    config.spawn.prefer_ground_hit_nearest_candidate_z = bool(
        PREFER_GROUND_HIT_NEAREST_CANDIDATE_Z
    )
    config.spawn.ground_hit_above_candidate_tolerance_cm = float(
        GROUND_HIT_ABOVE_CANDIDATE_TOLERANCE_CM
    )
    config.spawn.central_spawn_area_ratio = 0.70
    config.spawn.beta_ground_trace_grid_fallback_enabled = BETA_SPAWN_GRID_FALLBACK_ENABLED
    config.spawn.beta_ground_trace_grid_radius_cm = float(BETA_SPAWN_GRID_RADIUS_CM)
    config.spawn.beta_ground_trace_grid_spacing_cm = float(BETA_SPAWN_GRID_SPACING_CM)
    config.spawn.beta_ground_trace_grid_candidate_z_cm = float(BETA_SPAWN_GRID_CANDIDATE_Z_CM)
    config.spawn.beta_ground_trace_grid_max_candidates = int(BETA_SPAWN_GRID_MAX_CANDIDATES)
    config.spawn.beta_ground_trace_grid_respect_central_spawn_area = BETA_SPAWN_GRID_RESPECT_CENTRAL_AREA
    config.spawn.beta_ground_trace_grid_trace_channels = tuple(BETA_SPAWN_GRID_TRACE_CHANNELS)
    config.spawn.beta_ground_trace_grid_object_types = tuple(BETA_SPAWN_GRID_OBJECT_TYPES)
    config.spawn.beta_ground_trace_grid_sphere_object_types = tuple(BETA_SPAWN_GRID_SPHERE_OBJECT_TYPES)
    config.spawn.beta_ground_trace_grid_sphere_radii_cm = tuple(float(value) for value in BETA_SPAWN_GRID_SPHERE_RADII_CM)
    config.spawn.beta_ground_trace_grid_use_nav_projection = bool(BETA_SPAWN_GRID_USE_NAV_PROJECTION)
    config.spawn.beta_ground_trace_grid_detail_log_count = int(BETA_SPAWN_GRID_DETAIL_LOG_COUNT)
    config.spawn.beta_ground_trace_grid_cache_enabled = bool(BETA_SPAWN_GRID_CACHE_ENABLED)
    config.render.apply_shadow_stability_cvars = bool(APPLY_SHADOW_STABILITY_CVARS)
    config.render.disable_depth_of_field = bool(DISABLE_DEPTH_OF_FIELD)
    config.render.engine_warm_up_count = max(0, int(RENDER_ENGINE_WARM_UP_COUNT))
    config.render.render_warm_up_count = max(0, int(RENDER_WARM_UP_COUNT))
    config.render.use_camera_cut_for_warm_up = bool(RENDER_USE_CAMERA_CUT_FOR_WARM_UP)
    config.render.rgb_disable_multisample_effects = bool(
        RENDER_RGB_DISABLE_MULTISAMPLE_EFFECTS
    )
    config.render.override_anti_aliasing = bool(RENDER_OVERRIDE_ANTI_ALIASING)
    config.render.anti_aliasing_method = str(RENDER_ANTI_ALIASING_METHOD or "").strip()
    config.render.temporal_sample_count = max(0, int(RENDER_TEMPORAL_SAMPLE_COUNT))
    config.render.spatial_sample_count = max(0, int(RENDER_SPATIAL_SAMPLE_COUNT))
    config.render.apply_clean_snapshot_cvars = bool(RENDER_APPLY_CLEAN_SNAPSHOT_CVARS)
    baseline_mode_normalized = str(BASELINE_DISTRIBUTION_MODE or "gaussian").strip().lower().replace("-", "_")
    if baseline_mode_normalized in {"uniform", "pairwise_uniform"}:
        config.max_scene_generation_attempts = min(int(config.max_scene_generation_attempts), 48)
        config.camera_rig.enable_multicamera_anchor_precheck = True
        config.camera_rig.require_subject_framing_for_keyframe_candidates = True
        config.camera_rig.validate_dense_subject_framing = True
        config.camera_rig.adjust_candidate_distance_for_framing = True
        config.camera_rig.subject_safe_framing_include_feet = True
        config.camera_rig.subject_safe_framing_include_bounds = True
        config.camera_rig.subject_horizontal_screen_bias_ratio = 0.18
        config.camera_rig.prefer_farther_candidate_distance_for_framing = True
        config.camera_rig.subject_framing_distance_padding_ratio = 0.12
        config.camera_rig.max_pose_attempts_per_key = 12
        config.camera_rig.hemisphere_azimuth_sample_count = 36
        config.camera_rig.hemisphere_distance_sample_count = 5
        config.camera_rig.sphere_elevation_sample_count = 9
        config.camera_rig.hemisphere_max_candidates_per_keyframe = 72
        config.camera_rig.preserve_all_legal_camera_candidates = False
        config.camera_rig.trajectory_candidate_branch_factor = 6
        config.camera_rig.trajectory_variant_count = 12
        config.camera_rig.trajectory_search_beam_width = 96

    _log_v4_schedule(group_records)
    return config


def run_production_batch():
    config = build_production_config()
    engine_module = importlib.import_module("ue_dataset_engine.engine")
    return engine_module.start_engine(config)


if __name__ == "__main__":
    run_production_batch()
