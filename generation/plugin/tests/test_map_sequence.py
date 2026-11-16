"""The editor-side map sequence, driven with a stand-in engine."""

import pytest

from stereogen_rig import editor, user_config


class _Engine:
    def __init__(self, existing, rendered, skipped_maps):
        self.existing_scene_count = existing
        self.completed_scene_count = rendered
        self.skipped_maps = list(skipped_maps)


class _EngineModule:
    """Finishes each engine run during ``start_engine``, as a short run does."""

    def __init__(self, scenes_by_map, existing=0, on_start=None, skipped=()):
        self.ACTIVE_ENGINE = None
        self.scenes_by_map = scenes_by_map
        self.rendered_total = 0
        self.existing = existing
        self.on_start = on_start
        self.skipped = set(skipped)
        self.started = []

    def start_engine(self, config):
        map_path = config.map_candidates[0]
        self.started.append((map_path, config.random_seed))
        if self.on_start is not None:
            self.on_start()
        remaining = config.total_scene_limit - self.existing - self.rendered_total
        rendered = 0 if map_path in self.skipped else max(0, min(self.scenes_by_map[map_path], remaining))
        engine = _Engine(
            self.existing + self.rendered_total,
            rendered,
            [map_path] if map_path in self.skipped else [],
        )
        self.rendered_total += rendered
        return engine


class _World:
    def __init__(self, path):
        self.path = path

    def get_path_name(self):
        return self.path


class _SceneBuilder:
    def __init__(self):
        self.world = _World("/Game/Start.Start")
        self.cache_clears = 0

    def get_editor_world(self):
        return self.world

    def clear_map_caches(self):
        self.cache_clears += 1


@pytest.fixture
def harness(tmp_path, monkeypatch):
    statuses = []
    monkeypatch.setattr(editor, "_write_status", lambda config, state, **details: statuses.append((state, details)))
    monkeypatch.setattr(editor, "_collision_probe_hits", lambda world: 3)
    monkeypatch.setattr(editor, "_active_run", None)

    def build(engine_module, **run):
        raw = {
            "assets": {
                "maps": ["/Game/Maps/A", "/Game/Maps/B"],
                "characters": ["/Game/Characters"],
                "animations": ["/Game/Animations"],
            },
            "run": {"output_dir": "out", "scenes_per_map": 2, "seed": 5, **run},
        }
        config = user_config.parse_config(raw, tmp_path / "run.toml")
        return editor._MapSequence(config, engine_module, _SceneBuilder(), quit_on_finish=False)

    def drive(sequence, ticks=80):
        for _ in range(ticks):
            if statuses and statuses[-1][0] in ("completed", "incomplete", "failed"):
                break
            sequence._tick(0.0)
        return statuses[-1]

    return build, drive, statuses


def test_maps_run_one_at_a_time_after_their_collision_settles(harness):
    build, drive, statuses = harness
    module = _EngineModule({"/Game/Maps/A": 2, "/Game/Maps/B": 2})
    sequence = build(module)

    for _ in range(editor._MAP_READY_STABLE_FRAMES):
        sequence._tick(0.0)
    assert module.started == []

    state, details = drive(sequence)
    assert module.started == [("/Game/Maps/A", 5), ("/Game/Maps/B", 6)]
    assert sequence.scene_builder.cache_clears == 2
    assert (state, details["rendered_scenes"], details["existing_scenes"]) == ("completed", 4, 0)


def test_a_tick_during_engine_start_leaves_the_run_active(harness):
    build, drive, statuses = harness
    module = _EngineModule({"/Game/Maps/A": 2, "/Game/Maps/B": 2})
    sequence = build(module)
    module.on_start = lambda: sequence._tick(0.0)

    state, details = drive(sequence)
    assert [name for name, _details in statuses if name != "running"] == ["completed"]
    assert details["rendered_scenes"] == 4


def test_the_scene_budget_ends_the_run_before_the_next_map(harness):
    build, drive, _statuses = harness
    module = _EngineModule({"/Game/Maps/A": 2, "/Game/Maps/B": 2}, existing=1)
    sequence = build(module, total_scenes=3)

    state, details = drive(sequence)
    assert [map_path for map_path, _seed in module.started] == ["/Game/Maps/A"]
    assert (state, details["rendered_scenes"], details["existing_scenes"]) == ("completed", 2, 1)


def test_a_skipped_map_reports_an_incomplete_run(harness):
    build, drive, _statuses = harness
    module = _EngineModule({"/Game/Maps/A": 2, "/Game/Maps/B": 2}, skipped=["/Game/Maps/B"])
    sequence = build(module)

    state, details = drive(sequence)
    assert (state, details["rendered_scenes"], details["skipped_maps"]) == ("incomplete", 2, ["/Game/Maps/B"])


def test_an_engine_error_reports_a_failed_run(harness):
    build, drive, _statuses = harness
    module = _EngineModule({"/Game/Maps/A": 2, "/Game/Maps/B": 2})

    def fail():
        raise RuntimeError("no compatible animation")

    module.on_start = fail
    sequence = build(module)

    state, details = drive(sequence)
    assert state == "failed"
    assert "no compatible animation" in details["error"]


def test_a_level_whose_probes_miss_keeps_waiting(harness, monkeypatch):
    build, drive, statuses = harness
    monkeypatch.setattr(editor, "_collision_probe_hits", lambda world: 0)
    module = _EngineModule({"/Game/Maps/A": 2, "/Game/Maps/B": 2})
    sequence = build(module)

    for _ in range(editor._MAP_READY_STABLE_FRAMES * 5):
        sequence._tick(0.0)
    assert module.started == []
    assert statuses == []
