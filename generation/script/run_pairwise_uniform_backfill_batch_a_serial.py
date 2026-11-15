import importlib
import os
import sys
import time
from dataclasses import dataclass

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_HISTOGRAM_PATH = "./_workspace/last_dance/_pairwise_uniform_baseline_histogram.json"
DEFAULT_SCENES_PER_TRUSTED_SPAWN = 15
DEFAULT_INCLUDE_ROCKY = False
DEFAULT_ROCKY_TOTAL_SCENES = 30
DEFAULT_STAGE_SETTLE_SECONDS = 3.0


@dataclass(frozen=True)
class BatchStage:
    name: str
    module_name: str
    completion_mode: str


BASE_STAGES = (
    BatchStage(
        name="Downtown_West -> UndergroundSciFi -> Stylized_Egypt",
        module_name="run_downtown_west_then_underground_scifi_trusted_spawn_pairwise",
        completion_mode="trusted_priority",
    ),
    BatchStage(
        name="OWD_Yucca_Pack",
        module_name="run_owd_yucca_pack_trusted_spawn_pairwise",
        completion_mode="trusted_priority",
    ),
    BatchStage(
        name="AbandonedPowerPlant",
        module_name="run_abandoned_powerplant_trusted_spawn_pairwise",
        completion_mode="trusted_priority",
    ),
)

ROCKY_STAGE = BatchStage(
    name="ROCKY_SAND_PACK",
    module_name="run_rocky_sand_pack_pairwise_random_30",
    completion_mode="engine_idle",
)


_PREVIOUS_STATE = globals().get("_SERIAL_STATE")

_SERIAL_STATE = {
    "running": False,
    "tick_handle": None,
    "stage_index": 0,
    "stages": (),
    "current_stage": None,
    "stage_started_at": 0.0,
    "saw_active_engine": False,
    "output_dir": DEFAULT_OUTPUT_DIR,
    "histogram_path": DEFAULT_HISTOGRAM_PATH,
    "trusted_scenes_per_spawn": DEFAULT_SCENES_PER_TRUSTED_SPAWN,
    "rocky_total_scenes": DEFAULT_ROCKY_TOTAL_SCENES,
}


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        return int(default)
    try:
        return int(str(raw_value).strip())
    except Exception:
        return int(default)


def _env_str(name: str, default: str) -> str:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return str(default)
    return str(raw_value).strip() or str(default)


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return bool(default)
    normalized = str(raw_value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _get_active_engine():
    try:
        engine_module = importlib.import_module("ue_dataset_engine.engine")
        return getattr(engine_module, "ACTIVE_ENGINE", None)
    except Exception:
        return None


def _trusted_priority_finished() -> bool:
    try:
        trusted_module = importlib.import_module("run_trusted_spawn_priority")
        stage_count = len(getattr(trusted_module, "STAGES", ()))
        state = getattr(trusted_module, "_STATE", {})
        stage_index = int(state.get("stage_index", 0))
        running = bool(state.get("running", False))
        return (not running) and stage_index >= stage_count
    except Exception:
        return False


def _stage_finished(stage: BatchStage) -> bool:
    active_engine = _get_active_engine()
    if active_engine is not None:
        _SERIAL_STATE["saw_active_engine"] = True
        return False

    if not _SERIAL_STATE.get("saw_active_engine", False):
        return False

    if (time.time() - float(_SERIAL_STATE.get("stage_started_at", 0.0))) < DEFAULT_STAGE_SETTLE_SECONDS:
        return False

    if stage.completion_mode == "trusted_priority":
        return _trusted_priority_finished()

    if stage.completion_mode == "engine_idle":
        return True

    return False


def _unregister_previous_tick() -> None:
    if not _PREVIOUS_STATE:
        return
    tick_handle = _PREVIOUS_STATE.get("tick_handle")
    if tick_handle is None:
        return
    try:
        unreal.unregister_slate_post_tick_callback(tick_handle)
    except Exception:
        pass
    _PREVIOUS_STATE["tick_handle"] = None


def _unregister_current_tick() -> None:
    tick_handle = _SERIAL_STATE.get("tick_handle")
    if tick_handle is None:
        return
    try:
        unreal.unregister_slate_post_tick_callback(tick_handle)
    except Exception:
        pass
    _SERIAL_STATE["tick_handle"] = None


def _configure_shared_environment() -> None:
    output_dir = str(_SERIAL_STATE["output_dir"])
    histogram_path = str(_SERIAL_STATE["histogram_path"])
    scenes_per_trusted_spawn = int(_SERIAL_STATE["trusted_scenes_per_spawn"])
    rocky_total_scenes = int(_SERIAL_STATE["rocky_total_scenes"])

    os.environ["STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_HISTOGRAM_PATH"] = histogram_path
    os.environ["STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_SCENES_PER_SPAWN_POINT"] = str(
        scenes_per_trusted_spawn
    )

    os.environ["STEREO_OWD_YUCCA_PACK_TRUSTED_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_OWD_YUCCA_PACK_TRUSTED_HISTOGRAM_PATH"] = histogram_path
    os.environ["STEREO_OWD_YUCCA_PACK_TRUSTED_SCENES_PER_SPAWN_POINT"] = str(
        scenes_per_trusted_spawn
    )

    os.environ["STEREO_ABANDONED_POWERPLANT_TRUSTED_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_ABANDONED_POWERPLANT_TRUSTED_HISTOGRAM_PATH"] = histogram_path
    os.environ["STEREO_ABANDONED_POWERPLANT_TRUSTED_SCENES_PER_SPAWN_POINT"] = str(
        scenes_per_trusted_spawn
    )

    os.environ["STEREO_ROCKY_SAND_PACK_PAIRWISE_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_ROCKY_SAND_PACK_PAIRWISE_HISTOGRAM_PATH"] = histogram_path
    os.environ["STEREO_ROCKY_SAND_PACK_PAIRWISE_TARGET_SCENES"] = str(rocky_total_scenes)


def _launch_stage(stage: BatchStage) -> None:
    _configure_shared_environment()
    module = importlib.import_module(stage.module_name)
    module = importlib.reload(module)

    _SERIAL_STATE["current_stage"] = stage
    _SERIAL_STATE["stage_started_at"] = time.time()
    _SERIAL_STATE["saw_active_engine"] = _get_active_engine() is not None

    unreal.log(
        "[DatasetEngine] Pairwise backfill batch A serial | "
        f"starting stage {_SERIAL_STATE['stage_index'] + 1}/{len(_SERIAL_STATE['stages'])} | "
        f"name={stage.name} | module={stage.module_name}"
    )
    module.run()


def _start_next_stage() -> None:
    stage_index = int(_SERIAL_STATE["stage_index"])
    stages = tuple(_SERIAL_STATE["stages"])

    if stage_index >= len(stages):
        unreal.log("[DatasetEngine] Pairwise backfill batch A serial finished.")
        _SERIAL_STATE["running"] = False
        _SERIAL_STATE["current_stage"] = None
        _unregister_current_tick()
        return

    _launch_stage(stages[stage_index])


def _tick_serial_batch(_delta_seconds: float) -> None:
    if not _SERIAL_STATE.get("running", False):
        return

    current_stage = _SERIAL_STATE.get("current_stage")
    if current_stage is None:
        return

    if not _stage_finished(current_stage):
        return

    elapsed_seconds = max(0.0, time.time() - float(_SERIAL_STATE["stage_started_at"]))
    unreal.log(
        "[DatasetEngine] Pairwise backfill batch A serial | "
        f"finished stage {_SERIAL_STATE['stage_index'] + 1}/{len(_SERIAL_STATE['stages'])} | "
        f"name={current_stage.name} | elapsed_seconds={elapsed_seconds:.1f}"
    )
    _SERIAL_STATE["stage_index"] = int(_SERIAL_STATE["stage_index"]) + 1
    _SERIAL_STATE["current_stage"] = None
    _SERIAL_STATE["saw_active_engine"] = False
    _start_next_stage()


def run():
    include_rocky = _env_bool(
        "STEREO_PAIRWISE_BACKFILL_BATCH_INCLUDE_ROCKY",
        DEFAULT_INCLUDE_ROCKY,
    )
    stages = list(BASE_STAGES)
    if include_rocky:
        stages.append(ROCKY_STAGE)

    _unregister_previous_tick()
    _SERIAL_STATE["running"] = True
    _SERIAL_STATE["tick_handle"] = None
    _SERIAL_STATE["stage_index"] = 0
    _SERIAL_STATE["stages"] = tuple(stages)
    _SERIAL_STATE["current_stage"] = None
    _SERIAL_STATE["stage_started_at"] = 0.0
    _SERIAL_STATE["saw_active_engine"] = False
    _SERIAL_STATE["output_dir"] = _env_str(
        "STEREO_PAIRWISE_BACKFILL_BATCH_OUTPUT_DIR",
        DEFAULT_OUTPUT_DIR,
    )
    _SERIAL_STATE["histogram_path"] = _env_str(
        "STEREO_PAIRWISE_BACKFILL_BATCH_HISTOGRAM_PATH",
        DEFAULT_HISTOGRAM_PATH,
    )
    _SERIAL_STATE["trusted_scenes_per_spawn"] = max(
        1,
        _env_int(
            "STEREO_PAIRWISE_BACKFILL_BATCH_SCENES_PER_TRUSTED_SPAWN",
            DEFAULT_SCENES_PER_TRUSTED_SPAWN,
        ),
    )
    _SERIAL_STATE["rocky_total_scenes"] = max(
        1,
        _env_int(
            "STEREO_PAIRWISE_BACKFILL_BATCH_ROCKY_TOTAL_SCENES",
            DEFAULT_ROCKY_TOTAL_SCENES,
        ),
    )

    _SERIAL_STATE["tick_handle"] = unreal.register_slate_post_tick_callback(
        _tick_serial_batch
    )

    unreal.log(
        "[DatasetEngine] Starting pairwise backfill batch A serial | "
        f"trusted_scenes_per_spawn={_SERIAL_STATE['trusted_scenes_per_spawn']} | "
        f"output={_SERIAL_STATE['output_dir']} | histogram={_SERIAL_STATE['histogram_path']} | "
        f"include_rocky={int(include_rocky)} | rocky_total_scenes={_SERIAL_STATE['rocky_total_scenes']}"
    )
    _start_next_stage()


if __name__ == "__main__":
    run()
