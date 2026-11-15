from functools import lru_cache
import os
import re
from typing import Iterable, List

import unreal

from ue_dataset_engine.config import EngineConfig, is_auto_excluded_map_name, is_auto_excluded_map_path
from ue_dataset_engine.models import CharacterAnimationSet


def normalize_asset_path(asset_path: str) -> str:
    if "." in asset_path:
        return asset_path.split(".", 1)[0]
    return asset_path


def asset_leaf_name(asset_path: str) -> str:
    return normalize_asset_path(asset_path).rstrip("/").split("/")[-1]


def asset_path_parts(asset_path: str) -> List[str]:
    normalized = normalize_asset_path(asset_path).replace("\\", "/").strip()
    return [part for part in normalized.split("/") if part]


def map_root_name(asset_path: str) -> str:
    parts = asset_path_parts(asset_path)
    if len(parts) >= 2 and parts[0].lower() == "game":
        return parts[1]
    if parts:
        return parts[0]
    return asset_leaf_name(asset_path)


@lru_cache(maxsize=1)
def _discover_project_map_paths_by_root() -> dict:
    excluded_path_parts = {"PackedLevels", "Sub-Levels"}
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )
    project_content_root = os.path.join(repo_root, "StereoDataset", "Content")
    maps_by_root = {}

    if not os.path.isdir(project_content_root):
        return maps_by_root

    for current_root, _dir_names, file_names in os.walk(project_content_root):
        normalized_root = current_root.replace("\\", "/")
        if any(f"/{excluded_part}/" in f"{normalized_root}/" for excluded_part in excluded_path_parts):
            continue

        for file_name in sorted(file_names):
            if not file_name.lower().endswith(".umap"):
                continue

            map_stem = os.path.splitext(file_name)[0]
            asset_relative_path = os.path.relpath(
                os.path.join(current_root, file_name),
                project_content_root,
            )
            asset_relative_path = asset_relative_path.replace("\\", "/")
            asset_path = normalize_asset_path("/Game/" + os.path.splitext(asset_relative_path)[0])

            if is_auto_excluded_map_name(map_stem) or is_auto_excluded_map_path(asset_path):
                continue

            root_name = map_root_name(asset_path)
            if not root_name:
                continue
            maps_by_root.setdefault(root_name, []).append(asset_path)

    return {
        root_name: tuple(sorted(dict.fromkeys(asset_paths)))
        for root_name, asset_paths in maps_by_root.items()
    }


def resolved_map_name(asset_path: str) -> str:
    normalized_asset_path = normalize_asset_path(asset_path)
    root_name = str(map_root_name(asset_path) or "").strip()
    leaf_name = str(asset_leaf_name(asset_path) or "").strip()
    if not root_name:
        return leaf_name

    if leaf_name and (
        is_auto_excluded_map_name(leaf_name)
        or is_auto_excluded_map_path(normalized_asset_path)
    ):
        if root_name.lower() in leaf_name.lower():
            return leaf_name
        return f"{root_name}_{leaf_name}"

    candidate_paths = _discover_project_map_paths_by_root().get(root_name, ())
    if len(candidate_paths) <= 1:
        return root_name

    if not leaf_name:
        return root_name
    if root_name.lower() in leaf_name.lower():
        return leaf_name
    return f"{root_name}_{leaf_name}"


def map_name_aliases(asset_path: str, explicit_map_name: str = "") -> List[str]:
    aliases: List[str] = []
    seen = set()
    for candidate in (
        explicit_map_name,
        resolved_map_name(asset_path),
        map_root_name(asset_path),
        asset_leaf_name(asset_path),
    ):
        candidate_name = str(candidate or "").strip()
        if not candidate_name or candidate_name in seen:
            continue
        aliases.append(candidate_name)
        seen.add(candidate_name)
    return aliases


def sanitize_identifier(raw_value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", raw_value).strip("_")


def ensure_asset_directory(package_path: str) -> None:
    if not unreal.EditorAssetLibrary.does_directory_exist(package_path):
        unreal.EditorAssetLibrary.make_directory(package_path)


def resolve_map_paths(candidate_paths: Iterable[str]) -> List[str]:
    valid_maps: List[str] = []
    for map_path in candidate_paths:
        normalized = normalize_asset_path(map_path)
        if unreal.EditorAssetLibrary.does_asset_exist(normalized):
            valid_maps.append(normalized)
        else:
            unreal.log_warning(f"[DatasetEngine] Skipping missing map asset: {normalized}")
    return valid_maps


def _unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item in seen:
            continue
        ordered.append(item)
        seen.add(item)
    return ordered


def _list_assets_from_roots(root_paths: Iterable[str]) -> List[str]:
    discovered: List[str] = []
    for root in root_paths:
        if not unreal.EditorAssetLibrary.does_directory_exist(root):
            continue
        for asset_path in unreal.EditorAssetLibrary.list_assets(root, recursive=True, include_folder=False):
            discovered.append(normalize_asset_path(asset_path))
    return _unique_preserve_order(discovered)


def _load_assets_of_type(asset_paths: Iterable[str], expected_type) -> List[object]:
    valid_assets: List[object] = []
    for asset_path in asset_paths:
        asset = unreal.load_asset(normalize_asset_path(asset_path))
        if asset and isinstance(asset, expected_type):
            valid_assets.append(asset)
    return valid_assets


def _get_skeleton_path(asset: object) -> str:
    try:
        skeleton = asset.get_editor_property("skeleton")
    except Exception:
        skeleton = None
    if skeleton:
        return normalize_asset_path(skeleton.get_path_name())
    return ""


def _filter_dynamic_animations(animations: Iterable[object]) -> List[object]:
    filtered_animations: List[object] = []
    excluded_messages: List[str] = []

    for animation in animations:
        exclusion_reason = _animation_exclusion_reason(animation)
        if exclusion_reason is not None:
            excluded_messages.append(exclusion_reason)
            continue
        filtered_animations.append(animation)

    for message in excluded_messages:
        unreal.log_warning(f"[DatasetEngine] Excluding animation from pool: {message}")

    return filtered_animations


def _animation_exclusion_reason(animation: object) -> str:
    asset_path = ""
    asset_name = ""
    try:
        asset_path = normalize_asset_path(animation.get_path_name())
    except Exception:
        pass
    try:
        asset_name = str(animation.get_name())
    except Exception:
        asset_name = asset_path.rsplit("/", 1)[-1]

    normalized_path = asset_path.lower()
    normalized_name = asset_name.lower()
    if "/poses/" in normalized_path or "pose" in normalized_name:
        return f"{asset_name} ({asset_path}): pose-like asset"

    play_length_seconds = _try_get_animation_play_length_seconds(animation)
    if play_length_seconds is not None and play_length_seconds <= 0.10:
        return (
            f"{asset_name} ({asset_path}): play length too short "
            f"({play_length_seconds:.3f}s)"
        )

    sampled_key_count = _try_get_animation_integer_value(
        animation,
        method_names=("get_number_of_sampled_keys", "get_number_of_keys"),
        property_names=("number_of_sampled_keys", "number_of_keys"),
    )
    if sampled_key_count is not None and sampled_key_count <= 1:
        return f"{asset_name} ({asset_path}): only {sampled_key_count} sampled key"

    frame_count = _try_get_animation_integer_value(
        animation,
        method_names=("get_number_of_frames",),
        property_names=("number_of_frames",),
    )
    if frame_count is not None and frame_count <= 1:
        return f"{asset_name} ({asset_path}): only {frame_count} frame"

    return None


def _try_get_animation_play_length_seconds(animation: object):
    try:
        return float(animation.get_play_length())
    except Exception:
        return None


def _try_get_animation_integer_value(animation: object, method_names, property_names):
    for method_name in method_names:
        try:
            value = getattr(animation, method_name)()
            if value is not None:
                return int(value)
        except Exception:
            pass

    for property_name in property_names:
        try:
            value = animation.get_editor_property(property_name)
            if value is not None:
                return int(value)
        except Exception:
            pass

    return None


def build_character_animation_sets(config: EngineConfig) -> List[CharacterAnimationSet]:
    excluded_mesh_paths = {
        normalize_asset_path(str(asset_path).strip())
        for asset_path in (getattr(config, "character_mesh_excluded_paths", None) or [])
        if str(asset_path).strip()
    }
    mesh_paths = _unique_preserve_order(
        list(config.character_mesh_candidates) + _list_assets_from_roots(config.character_discovery_roots)
    )
    if excluded_mesh_paths:
        filtered_mesh_paths = []
        for mesh_path in mesh_paths:
            normalized_mesh_path = normalize_asset_path(mesh_path)
            if normalized_mesh_path in excluded_mesh_paths:
                unreal.log_warning(
                    f"[DatasetEngine] Excluding character mesh from pool: {normalized_mesh_path}"
                )
                continue
            filtered_mesh_paths.append(mesh_path)
        mesh_paths = filtered_mesh_paths
    anim_paths = _unique_preserve_order(
        list(config.animation_candidates) + _list_assets_from_roots(config.animation_discovery_roots)
    )

    skeletal_meshes = _load_assets_of_type(mesh_paths, unreal.SkeletalMesh)
    animations = _load_assets_of_type(anim_paths, unreal.AnimSequenceBase)
    animations = _filter_dynamic_animations(animations)

    animations_by_skeleton = {}
    for animation in animations:
        skeleton_path = _get_skeleton_path(animation)
        if not skeleton_path:
            continue
        animations_by_skeleton.setdefault(skeleton_path, []).append(animation)

    character_sets: List[CharacterAnimationSet] = []
    for skeletal_mesh in skeletal_meshes:
        skeleton_path = _get_skeleton_path(skeletal_mesh)
        compatible_animations = animations_by_skeleton.get(skeleton_path, [])
        if not compatible_animations:
            continue

        compatible_animations.sort(key=lambda asset: asset.get_name())
        animation_paths = [normalize_asset_path(asset.get_path_name()) for asset in compatible_animations]
        character_sets.append(
            CharacterAnimationSet(
                skeletal_mesh_path=normalize_asset_path(skeletal_mesh.get_path_name()),
                skeletal_mesh=skeletal_mesh,
                skeleton_path=skeleton_path,
                animation_paths=animation_paths,
                animation_assets=compatible_animations,
            )
        )

    if not character_sets:
        raise RuntimeError(
            "[DatasetEngine] No compatible SkeletalMesh/AnimSequenceBase pairs were discovered. "
            "Update the candidate lists or import matching animations."
        )

    return character_sets
