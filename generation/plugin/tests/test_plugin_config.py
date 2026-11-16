import json
from pathlib import Path

import pytest

from stereogen_rig import cli, user_config
from stereogen_rig.engine_config import build_engine_config
from stereogen_rig.user_config import ConfigError
from ue_dataset_engine.config import EngineConfig


def _raw(**overrides):
    raw = {
        "project": {"uproject": "Project/Project.uproject"},
        "assets": {
            "maps": ["/Game/Maps/Street"],
            "characters": ["/Game/Characters"],
            "animations": ["/Game/Animations"],
        },
        "run": {"output_dir": "out"},
    }
    for section, values in overrides.items():
        raw.setdefault(section, {}).update(values)
    return raw


def _parse(tmp_path, **overrides):
    return user_config.parse_config(_raw(**overrides), tmp_path / "run.toml")


def test_defaults_reproduce_the_release_clip_and_rig(tmp_path):
    config = build_engine_config(_parse(tmp_path))
    reference = EngineConfig()

    assert config.camera_rig.camera_count == 6
    assert (config.sequence.start_frame, config.sequence.end_frame, config.sequence.fps) == (0, 80, 15)
    assert config.sequence.key_frames == (0, 20, 40, 60, 80)
    assert (config.render.output_resolution_x, config.render.output_resolution_y) == (1280, 1280)
    assert config.camera_rig.sensor_height_mm == pytest.approx(23.76)
    assert config.render.depth_validation_sample_frames == (0, 40, 80)
    assert config.render.rgb_brightness_sample_frames == (0, 20, 40, 60, 80)
    # At 81 frames and 15 fps every rescaled threshold keeps its engine value.
    for name in (
        "edge_window_frame_span",
        "min_trajectory_path_length_cm",
        "min_trajectory_orientation_delta_deg",
        "max_translation_per_frame_cm",
        "max_yaw_delta_per_frame_deg",
        "max_pitch_delta_per_frame_deg",
    ):
        assert getattr(config.camera_rig, name) == getattr(reference.camera_rig, name)
    for name in (
        "depth_edge_occlusion_window_frame_span",
        "rgb_edge_occlusion_window_frame_span",
    ):
        assert getattr(config.render, name) == getattr(reference.render, name)
    assert config.spawn.max_consecutive_airborne_frames == reference.spawn.max_consecutive_airborne_frames


def test_user_assets_replace_every_bundled_asset_reference(tmp_path):
    config = build_engine_config(_parse(tmp_path))

    assert config.map_candidates == ["/Game/Maps/Street"]
    assert config.character_mesh_candidates == ["/Game/Characters"]
    assert config.character_discovery_roots == ["/Game/Characters"]
    assert config.animation_candidates == ["/Game/Animations"]
    assert config.animation_discovery_roots == ["/Game/Animations"]
    assert config.character_mesh_excluded_paths == []
    assert config.spawn.animation_name_allowlist_substrings == ()
    assert config.spawn.require_loop_whitelist_membership is False
    assert config.source_import.enabled is False
    assert config.camera_rig.global_camera_trajectory_library_path == ""


def test_paths_resolve_against_the_config_file(tmp_path):
    config = _parse(tmp_path)

    assert Path(config.output_dir) == (tmp_path / "out").resolve()
    assert Path(config.uproject) == (tmp_path / "Project" / "Project.uproject").resolve()
    assert Path(config.state_dir) == (tmp_path / "out" / "_stereogen").resolve()
    engine = build_engine_config(config)
    assert Path(engine.render.base_output_dir) == (tmp_path / "out").resolve()
    assert Path(engine.camera_rig.trajectory_bank_registry_dir).parent == Path(config.state_dir)


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("gaussian", {"baseline_min_cm": 5.0, "baseline_max_cm": 9.0}),
        ("uniform", {"baseline_uniform_min_cm": 5.0, "baseline_uniform_max_cm": 9.0}),
        (
            "pairwise_uniform",
            {
                "pairwise_uniform_min_cm": 5.0,
                "pairwise_uniform_max_cm": 9.0,
                "pairwise_uniform_min_adjacent_gap_cm": 5.0,
                "pairwise_uniform_max_total_span_cm": 9.0,
            },
        ),
    ],
)
def test_baseline_range_maps_to_the_selected_mode(tmp_path, mode, expected):
    user = _parse(tmp_path, cameras={"count": 2, "baseline_mode": mode, "baseline_range_cm": [5, 9]})
    rig = build_engine_config(user).camera_rig

    assert rig.baseline_distribution_mode == mode
    assert rig.camera_count == 2
    for name, value in expected.items():
        assert getattr(rig, name) == value


def test_pairwise_range_must_fit_the_camera_count(tmp_path):
    with pytest.raises(ConfigError, match="span 50 cm"):
        _parse(tmp_path, cameras={"count": 6, "baseline_mode": "pairwise_uniform", "baseline_range_cm": [10, 40]})


def test_non_square_resolution_sets_the_sensor_aspect(tmp_path):
    user = _parse(tmp_path, cameras={"resolution": [1920, 1080], "sensor_width_mm": 36.0})
    config = build_engine_config(user)

    assert (config.render.output_resolution_x, config.render.output_resolution_y) == (1920, 1080)
    assert config.camera_rig.sensor_width_mm == 36.0
    assert config.camera_rig.sensor_height_mm == pytest.approx(20.25)


def test_clip_length_and_frame_rate_rescale_thresholds(tmp_path):
    reference = EngineConfig()
    config = build_engine_config(_parse(tmp_path, sequence={"frame_count": 41, "fps": 30}))

    assert config.sequence.end_frame == 40
    assert config.sequence.key_frames == (0, 10, 20, 30, 40)
    assert config.render.depth_validation_sample_frames == (0, 20, 40)
    assert config.camera_rig.edge_window_frame_span == 20
    # 40 intervals at 30 fps last a quarter of the 80-interval, 15 fps clip.
    assert config.camera_rig.min_trajectory_path_length_cm == pytest.approx(
        reference.camera_rig.min_trajectory_path_length_cm / 4
    )
    assert config.camera_rig.max_translation_per_frame_cm == pytest.approx(
        reference.camera_rig.max_translation_per_frame_cm / 2
    )
    assert config.spawn.max_consecutive_airborne_frames == 60


def test_scene_budget(tmp_path):
    user = _parse(
        tmp_path,
        assets={"maps": ["/Game/Maps/A", "/Game/Maps/B"]},
        run={"scenes_per_map": 3, "seed": 7},
    )
    config = build_engine_config(user)
    assert (config.scenes_per_map, config.total_scene_limit, config.random_seed) == (3, 6, 7)

    capped = build_engine_config(_parse(tmp_path, run={"scenes_per_map": 3, "total_scenes": 2}))
    assert capped.total_scene_limit == 2


def test_each_map_gets_its_own_engine_run_and_seed(tmp_path):
    from stereogen_rig.engine_config import build_map_engine_config

    user = _parse(
        tmp_path,
        assets={"maps": ["/Game/Maps/A", "/Game/Maps/B"]},
        run={"scenes_per_map": 3, "seed": 7},
    )
    second = build_map_engine_config(user, 1)

    assert second.map_candidates == ["/Game/Maps/B"]
    assert second.random_seed == 8
    # The scene budget stays global: the engine counts scenes of every map
    # already in the output directory against it.
    assert (second.scenes_per_map, second.total_scene_limit) == (3, 6)
    assert build_map_engine_config(_parse(tmp_path), 0).random_seed is None


def test_advanced_overrides_reach_engine_fields(tmp_path):
    user = _parse(
        tmp_path,
        advanced={
            "camera_rig": {"orbit_distance_max_cm": 320.0, "max_aperture_by_focal_length": [[18, 2.8], [85, 1.2]]},
            "render": {"spatial_sample_count": 4},
            "engine": {"max_render_retries_per_scene": 2},
        },
    )
    config = build_engine_config(user)

    assert config.camera_rig.orbit_distance_max_cm == 320.0
    assert config.camera_rig.max_aperture_by_focal_length == ((18, 2.8), (85, 1.2))
    assert config.render.spatial_sample_count == 4
    assert config.max_render_retries_per_scene == 2


@pytest.mark.parametrize(
    "advanced",
    [
        {"camera_rig": {"no_such_setting": 1}},
        {"engine": {"camera_rig": {}}},
    ],
)
def test_unknown_advanced_setting_is_rejected(tmp_path, advanced):
    with pytest.raises(ConfigError, match="no setting named"):
        build_engine_config(_parse(tmp_path, advanced=advanced))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"cameras": {"count": 1}}, "count must be at least 2"),
        ({"cameras": {"baseline_mode": "ring"}}, "baseline_mode must be one of"),
        ({"cameras": {"zoom": 2}}, "unknown key"),
        ({"sequence": {"frame_count": 3}}, "frame_count must be at least 5"),
        ({"assets": {"maps": []}}, "maps must list at least one entry"),
        ({"assets": {"maps": ["Maps/Street"]}}, "must be an Unreal path"),
        ({"spawn": {"/Game/Maps/Other": {"points_cm": [[0, 0, 0]]}}}, "does not list"),
        ({"spawn": {"/Game/Maps/Street": {"points_cm": [[0, 0]]}}}, r"\[x, y, z\]"),
    ],
)
def test_invalid_configs_are_rejected(tmp_path, overrides, message):
    with pytest.raises(ConfigError, match=message):
        _parse(tmp_path, **overrides)


@pytest.mark.parametrize("key", ["characters", "animations"])
def test_characters_and_animations_are_required(tmp_path, key):
    raw = _raw()
    raw["assets"].pop(key)
    with pytest.raises(ConfigError, match=f"{key} must list at least one entry"):
        user_config.parse_config(raw, tmp_path / "run.toml")


def test_spawn_points_use_the_engine_registry_schema(tmp_path):
    user = _parse(
        tmp_path,
        assets={"maps": ["/Game/Maps/Street", "/Game/Maps/Plaza"]},
        spawn={
            "/Game/Maps/Street": {"points_cm": [[0, 0, 10], [500, 200, 10]]},
            "/Game/Maps/Plaza": {"points_cm": [[1, 2, 3]], "trusted": True},
        },
    )
    registry = user_config.spawn_point_registry(user)
    by_map = {entry["map_paths"][0]: entry for entry in registry["maps"].values()}

    street = by_map["/Game/Maps/Street"]
    assert street["fixed_spawn_locations_cm"] == [[0.0, 0.0, 10.0], [500.0, 200.0, 10.0]]
    assert "bypass_fixed_spawn_validation" not in street
    plaza = by_map["/Game/Maps/Plaza"]
    assert plaza["bypass_fixed_spawn_validation"] is True
    assert plaza["respect_fixed_spawn_location_z"] is True


def _bind(tmp_path, monkeypatch, project_maps, **overrides):
    """Bind the engine to a project whose Content folder holds ``project_maps``."""
    import ue_dataset_engine.asset_utils as asset_utils
    import ue_dataset_engine.scene_builder as scene_builder
    from stereogen_rig import editor

    monkeypatch.setattr(asset_utils, "_discover_project_map_paths_by_root", lambda: {})
    monkeypatch.setattr(scene_builder, "_SPAWN_POINT_REGISTRY_PATH", "")
    monkeypatch.setattr(scene_builder, "_SPAWN_POINT_REGISTRY_CACHE", None)
    content_dir = tmp_path / "Project" / "Content"
    for relative_path in project_maps:
        map_file = content_dir / f"{relative_path}.umap"
        map_file.parent.mkdir(parents=True, exist_ok=True)
        map_file.write_bytes(b"")
    user = _parse(tmp_path, **overrides)
    Path(user.state_dir).mkdir(parents=True, exist_ok=True)
    editor._bind_engine_to_project(user, asset_utils, scene_builder, str(content_dir))
    return asset_utils, scene_builder


_PROJECT_MAPS = (
    "Maps/Street",
    "Maps/Plaza",
    "Harbor/Maps/Dock",
    "Plaza/Night",
    "Maps/Sub-Levels/Street_Props",
    "__ExternalActors__/Maps/Street/Actor",
)


def test_map_names_come_from_the_project_and_stay_fixed_across_configs(tmp_path, monkeypatch):
    for configured in (["/Game/Maps/Street"], ["/Game/Maps/Street", "/Game/Maps/Plaza", "/Game/Harbor/Maps/Dock"]):
        asset_utils, _scene_builder = _bind(tmp_path, monkeypatch, _PROJECT_MAPS, assets={"maps": configured})

        # Street shares the Maps folder with Plaza in the project, so it keeps
        # its own name whether or not this config lists Plaza.
        assert asset_utils.resolved_map_name("/Game/Maps/Street") == "Maps_Street"
        assert asset_utils.resolved_map_name("/Game/Maps/Plaza") == "Maps_Plaza"
        assert asset_utils.resolved_map_name("/Game/Harbor/Maps/Dock") == "Harbor"
        assert asset_utils._discover_project_map_paths_by_root()["Maps"] == (
            "/Game/Maps/Plaza",
            "/Game/Maps/Street",
        )


def test_spawn_points_apply_to_their_own_map_only(tmp_path, monkeypatch):
    asset_utils, scene_builder = _bind(
        tmp_path,
        monkeypatch,
        _PROJECT_MAPS,
        assets={"maps": ["/Game/Maps/Street", "/Game/Maps/Plaza", "/Game/Plaza/Night"]},
        spawn={"/Game/Maps/Plaza": {"points_cm": [[1, 2, 3]]}},
    )

    entry = scene_builder._registry_entry_for_map("/Game/Maps/Plaza", "Maps_Plaza")
    assert entry["fixed_spawn_locations_cm"] == [[1.0, 2.0, 3.0]]
    assert scene_builder._registry_entry_for_map("/Game/Maps/Street", "Maps_Street") is None
    # The map named "Plaza" occurs inside the configured map's path.
    assert asset_utils.resolved_map_name("/Game/Plaza/Night") == "Plaza"
    assert scene_builder._registry_entry_for_map("/Game/Plaza/Night", "Plaza") is None


def test_spawn_block_from_the_editor_pastes_into_a_config(tmp_path):
    import tomllib

    block = user_config.format_spawn_block("/Game/Maps/Street", [(0, 0, 10), (512.345, -200.5, 10.04)])
    raw = _raw()
    raw["spawn"] = tomllib.loads(block)["spawn"]
    config = user_config.parse_config(raw, tmp_path / "run.toml")

    assert config.spawn["/Game/Maps/Street"].points_cm == ((0.0, 0.0, 10.0), (512.3, -200.5, 10.0))
    assert config.spawn["/Game/Maps/Street"].trusted is False


def test_toml_and_json_files_load_identically(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps(_raw(cameras={"count": 4})), encoding="utf-8")
    (tmp_path / "run.toml").write_text(
        "\n".join(
            [
                "[project]",
                'uproject = "Project/Project.uproject"',
                "[assets]",
                'maps = ["/Game/Maps/Street"]',
                'characters = ["/Game/Characters"]',
                'animations = ["/Game/Animations"]',
                "[cameras]",
                "count = 4",
                "[run]",
                'output_dir = "out"',
            ]
        ),
        encoding="utf-8",
    )
    from_json = user_config.load_config(tmp_path / "run.json")
    from_toml = user_config.load_config(tmp_path / "run.toml")

    assert from_toml.camera_count == from_json.camera_count == 4
    assert from_toml.maps == from_json.maps
    assert from_toml.output_dir == from_json.output_dir


def test_install_assembles_a_plugin_the_engine_can_run_from(tmp_path):
    project_dir = tmp_path / "Project"
    project_dir.mkdir()
    uproject = project_dir / "Project.uproject"
    uproject.write_text('{"FileVersion": 3, "EngineAssociation": "5.5"}', encoding="utf-8")

    assert cli.main(["install", "--project", str(uproject)]) == 0

    plugin = project_dir / "Plugins" / "StereoGenRig"
    python_dir = plugin / "Content" / "Python"
    for relative_path in (
        "StereoGenRig.uplugin",
        "Content/Python/init_unreal.py",
        "Content/Python/stereogen_rig/editor.py",
        "Content/Python/ue_dataset_engine/engine.py",
        "Content/Python/postprocess_scene.py",
        "Content/Python/postprocess_camera.py",
        "Content/Python/postprocess_metadata.py",
        "Content/Python/convert_depth_archives_uint16_m.py",
        "Content/Python/depth_archive_utils.py",
        "Content/Python/launch_config.py",
        "Content/tools/depth_npz_ffv1_roundtrip.py",
        "Content/stereogenbench_io/depth.py",
    ):
        assert (plugin / relative_path).is_file(), relative_path
    # The release spawn points and loop whitelist describe the release assets.
    assert not (python_dir / "spawn_point_registry.json").exists()
    assert not (python_dir / "ue_dataset_engine" / "loop_animation_whitelist.json").exists()
    assert cli._installed_plugin_state(uproject) == (True, "StereoGenRig plugin installed and current")
