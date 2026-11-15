import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import unreal

from ue_dataset_engine.asset_utils import ensure_asset_directory, normalize_asset_path, sanitize_identifier
from ue_dataset_engine.config import EngineConfig, SourceImportConfig


@dataclass
class ImportedSourceAssets:
    character_mesh_paths: List[str] = field(default_factory=list)
    animation_paths: List[str] = field(default_factory=list)
    shared_skeleton_path: str = ""


def ensure_local_source_assets(config: EngineConfig) -> ImportedSourceAssets:
    import_cfg = config.source_import
    result = ImportedSourceAssets()

    if not import_cfg.enabled:
        return result

    character_fbx_files = _list_fbx_files(import_cfg.character_source_dir)
    animation_fbx_files = _list_fbx_files(import_cfg.animation_source_dir)

    if not character_fbx_files and not animation_fbx_files:
        unreal.log_warning(
            "[DatasetEngine] Local FBX import is enabled but no source FBX files were found in "
            f"{import_cfg.character_source_dir} or {import_cfg.animation_source_dir}."
        )
        return result

    ensure_asset_directory(import_cfg.character_destination_root)
    ensure_asset_directory(import_cfg.animation_destination_root)

    shared_skeleton, base_character_fbx_path, base_character_mesh = _resolve_shared_skeleton(
        character_fbx_files,
        import_cfg,
    )
    if shared_skeleton is not None:
        result.shared_skeleton_path = normalize_asset_path(shared_skeleton.get_path_name())

    if base_character_mesh is not None:
        result.character_mesh_paths.append(normalize_asset_path(base_character_mesh.get_path_name()))

    for character_fbx_path in character_fbx_files:
        if base_character_fbx_path and os.path.normcase(character_fbx_path) == os.path.normcase(base_character_fbx_path):
            continue

        skeletal_mesh = _import_character_mesh(
            character_fbx_path,
            import_cfg,
            shared_skeleton=shared_skeleton,
        )
        if skeletal_mesh is not None:
            result.character_mesh_paths.append(normalize_asset_path(skeletal_mesh.get_path_name()))

    if shared_skeleton is None:
        unreal.log_warning(
            "[DatasetEngine] No shared skeleton was resolved, so local animation FBXs were skipped."
        )
    else:
        for animation_fbx_path in animation_fbx_files:
            animation_asset = _import_animation_asset(
                animation_fbx_path,
                import_cfg,
                shared_skeleton,
            )
            if animation_asset is not None:
                result.animation_paths.append(normalize_asset_path(animation_asset.get_path_name()))

    result.character_mesh_paths = _unique_preserve_order(result.character_mesh_paths)
    result.animation_paths = _unique_preserve_order(result.animation_paths)

    unreal.log(
        "[DatasetEngine] Local source import summary | "
        f"characters={len(result.character_mesh_paths)} | "
        f"animations={len(result.animation_paths)} | "
        f"shared_skeleton={result.shared_skeleton_path or 'None'}"
    )
    return result


def _resolve_shared_skeleton(
    character_fbx_files: Sequence[str],
    import_cfg: SourceImportConfig,
) -> Tuple[Optional[object], Optional[str], Optional[object]]:
    preferred_skeleton = _load_asset_if_type(
        import_cfg.preferred_shared_skeleton_asset,
        unreal.Skeleton,
    )
    if preferred_skeleton is not None:
        unreal.log(
            "[DatasetEngine] Reusing shared skeleton for local imports: "
            f"{normalize_asset_path(preferred_skeleton.get_path_name())}"
        )
        return preferred_skeleton, None, None

    if not character_fbx_files:
        return None, None, None

    base_character_fbx_path = _choose_base_character_fbx(character_fbx_files, import_cfg.preferred_base_character_fbx)
    skeletal_mesh, skeleton = _import_character_mesh(
        base_character_fbx_path,
        import_cfg,
        shared_skeleton=None,
        create_shared_skeleton=True,
    )
    if skeletal_mesh is None or skeleton is None:
        raise RuntimeError(
            f"[DatasetEngine] Failed to import a base skeletal mesh and skeleton from {base_character_fbx_path}"
        )

    unreal.log(
        "[DatasetEngine] Created shared skeleton from local base character: "
        f"{normalize_asset_path(skeleton.get_path_name())}"
    )
    return skeleton, base_character_fbx_path, skeletal_mesh


def _choose_base_character_fbx(character_fbx_files: Sequence[str], preferred_base_filename: str) -> str:
    preferred_lower = preferred_base_filename.lower()
    for fbx_path in character_fbx_files:
        if os.path.basename(fbx_path).lower() == preferred_lower:
            return fbx_path
    return character_fbx_files[0]


def _import_character_mesh(
    character_fbx_path: str,
    import_cfg: SourceImportConfig,
    shared_skeleton,
    create_shared_skeleton: bool = False,
):
    stem = sanitize_identifier(os.path.splitext(os.path.basename(character_fbx_path))[0])
    asset_name = f"SK_{stem}"
    destination_path = f"{import_cfg.character_destination_root}/{stem}"
    expected_mesh_path = f"{destination_path}/{asset_name}"

    ensure_asset_directory(destination_path)

    if not import_cfg.replace_existing_assets:
        existing_mesh = _load_asset_if_type(expected_mesh_path, unreal.SkeletalMesh)
        if existing_mesh is not None:
            if create_shared_skeleton:
                existing_skeleton = _find_first_asset_of_type(destination_path, unreal.Skeleton)
                if existing_skeleton is not None:
                    unreal.log(f"[DatasetEngine] Reusing imported character mesh: {expected_mesh_path}")
                    return existing_mesh, existing_skeleton
            else:
                unreal.log(f"[DatasetEngine] Reusing imported character mesh: {expected_mesh_path}")
                return existing_mesh

    import_options = unreal.FbxImportUI()
    import_options.set_editor_property("automated_import_should_detect_type", False)
    import_options.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_SKELETAL_MESH)
    import_options.set_editor_property("original_import_type", unreal.FBXImportType.FBXIT_SKELETAL_MESH)
    import_options.set_editor_property("import_as_skeletal", True)
    import_options.set_editor_property("import_mesh", True)
    import_options.set_editor_property("import_animations", False)
    import_options.set_editor_property("import_materials", import_cfg.import_materials)
    import_options.set_editor_property("import_textures", import_cfg.import_textures)
    import_options.set_editor_property("create_physics_asset", import_cfg.create_physics_asset)
    if shared_skeleton is not None:
        import_options.set_editor_property("skeleton", shared_skeleton)

    _safe_set_editor_property(import_options.skeletal_mesh_import_data, "convert_scene", True)
    _safe_set_editor_property(import_options.skeletal_mesh_import_data, "convert_scene_unit", True)
    _safe_set_editor_property(import_options.skeletal_mesh_import_data, "force_front_x_axis", False)
    _safe_set_editor_property(import_options.skeletal_mesh_import_data, "import_meshes_in_bone_hierarchy", False)

    imported_objects = _run_import_task(
        filename=character_fbx_path,
        destination_path=destination_path,
        destination_name=asset_name,
        import_options=import_options,
        replace_existing=import_cfg.replace_existing_assets,
    )

    skeletal_mesh = _pick_first_of_type(imported_objects, unreal.SkeletalMesh)
    if skeletal_mesh is None:
        skeletal_mesh = _load_asset_if_type(expected_mesh_path, unreal.SkeletalMesh)
    if skeletal_mesh is None:
        skeletal_mesh = _find_first_asset_of_type(destination_path, unreal.SkeletalMesh)
    if skeletal_mesh is None:
        unreal.log_warning(f"[DatasetEngine] Character import produced no SkeletalMesh: {character_fbx_path}")
        return (None, None) if create_shared_skeleton else None

    if not create_shared_skeleton:
        return skeletal_mesh

    skeleton = _pick_first_of_type(imported_objects, unreal.Skeleton)
    if skeleton is None:
        skeleton = _find_first_asset_of_type(destination_path, unreal.Skeleton)
    if skeleton is None:
        unreal.log_warning(f"[DatasetEngine] Character import produced no Skeleton: {character_fbx_path}")
        return None, None

    return skeletal_mesh, skeleton


def _import_animation_asset(animation_fbx_path: str, import_cfg: SourceImportConfig, shared_skeleton):
    stem = sanitize_identifier(os.path.splitext(os.path.basename(animation_fbx_path))[0])
    asset_name = f"AN_{stem}"
    destination_path = import_cfg.animation_destination_root
    expected_animation_path = f"{destination_path}/{asset_name}"

    if not import_cfg.replace_existing_assets:
        existing_animation = _load_asset_if_type(expected_animation_path, unreal.AnimSequenceBase)
        if existing_animation is not None:
            unreal.log(f"[DatasetEngine] Reusing imported animation: {expected_animation_path}")
            return existing_animation

    import_options = unreal.FbxImportUI()
    import_options.set_editor_property("automated_import_should_detect_type", False)
    import_options.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_ANIMATION)
    import_options.set_editor_property("original_import_type", unreal.FBXImportType.FBXIT_ANIMATION)
    import_options.set_editor_property("import_as_skeletal", True)
    import_options.set_editor_property("import_mesh", False)
    import_options.set_editor_property("import_animations", True)
    import_options.set_editor_property("import_materials", False)
    import_options.set_editor_property("import_textures", False)
    import_options.set_editor_property("skeleton", shared_skeleton)
    import_options.set_editor_property("override_animation_name", asset_name)

    _safe_set_editor_property(import_options.anim_sequence_import_data, "convert_scene", True)
    _safe_set_editor_property(import_options.anim_sequence_import_data, "convert_scene_unit", True)
    _safe_set_editor_property(import_options.anim_sequence_import_data, "force_front_x_axis", False)
    _safe_set_editor_property(import_options.anim_sequence_import_data, "use_default_sample_rate", False)
    _safe_set_editor_property(import_options.anim_sequence_import_data, "custom_sample_rate", 0)
    _safe_set_editor_property(import_options.anim_sequence_import_data, "import_bone_tracks", True)

    imported_objects = _run_import_task(
        filename=animation_fbx_path,
        destination_path=destination_path,
        destination_name=asset_name,
        import_options=import_options,
        replace_existing=import_cfg.replace_existing_assets,
    )

    animation_asset = _pick_first_of_type(imported_objects, unreal.AnimSequenceBase)
    if animation_asset is None:
        animation_asset = _load_asset_if_type(expected_animation_path, unreal.AnimSequenceBase)
    if animation_asset is None:
        animation_asset = _find_first_asset_of_type(destination_path, unreal.AnimSequenceBase, expected_name=asset_name)
    if animation_asset is None:
        unreal.log_warning(f"[DatasetEngine] Animation import produced no AnimSequence: {animation_fbx_path}")
        return None

    return animation_asset


def _run_import_task(
    filename: str,
    destination_path: str,
    destination_name: str,
    import_options,
    replace_existing: bool,
) -> List[object]:
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", filename)
    task.set_editor_property("destination_path", destination_path)
    task.set_editor_property("destination_name", destination_name)
    task.set_editor_property("automated", True)
    task.set_editor_property("async_", False)
    task.set_editor_property("save", True)
    task.set_editor_property("replace_existing", replace_existing)
    task.set_editor_property("replace_existing_settings", replace_existing)
    task.set_editor_property("options", import_options)

    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])

    try:
        return list(task.get_objects())
    except Exception:
        return []


def _list_fbx_files(root_dir: str) -> List[str]:
    if not root_dir or not os.path.isdir(root_dir):
        return []

    fbx_files: List[str] = []
    for current_root, _, files in os.walk(root_dir):
        for filename in files:
            if filename.lower().endswith(".fbx"):
                fbx_files.append(os.path.join(current_root, filename))
    fbx_files.sort(key=lambda value: value.lower())
    return fbx_files


def _find_first_asset_of_type(asset_folder: str, expected_type, expected_name: str = ""):
    if not unreal.EditorAssetLibrary.does_directory_exist(asset_folder):
        return None

    assets_in_folder = unreal.EditorAssetLibrary.list_assets(asset_folder, recursive=False, include_folder=False)
    for asset_path in assets_in_folder:
        normalized_path = normalize_asset_path(asset_path)
        asset = unreal.load_asset(normalized_path)
        if asset is None or not isinstance(asset, expected_type):
            continue
        if expected_name and asset.get_name() != expected_name:
            continue
        return asset
    return None


def _pick_first_of_type(imported_objects: Sequence[object], expected_type):
    for imported_object in imported_objects:
        if imported_object is not None and isinstance(imported_object, expected_type):
            return imported_object
    return None


def _load_asset_if_type(asset_path: str, expected_type):
    if not asset_path:
        return None
    asset = unreal.load_asset(normalize_asset_path(asset_path))
    if asset is not None and isinstance(asset, expected_type):
        return asset
    return None


def _safe_set_editor_property(target, property_name: str, value) -> None:
    try:
        target.set_editor_property(property_name, value)
    except Exception:
        pass


def _unique_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item in seen:
            continue
        ordered.append(item)
        seen.add(item)
    return ordered
