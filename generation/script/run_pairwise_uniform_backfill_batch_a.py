import importlib
import os
import sys

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_HISTOGRAM_PATH = "./_workspace/last_dance/_pairwise_uniform_baseline_histogram.json"
DEFAULT_SCENES_PER_TRUSTED_SPAWN = 15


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


def _run_module(module_name: str):
    module = importlib.import_module(module_name)
    module = importlib.reload(module)
    return module.run()


def run():
    output_dir = _env_str(
        "STEREO_PAIRWISE_BACKFILL_BATCH_OUTPUT_DIR",
        DEFAULT_OUTPUT_DIR,
    )
    histogram_path = _env_str(
        "STEREO_PAIRWISE_BACKFILL_BATCH_HISTOGRAM_PATH",
        DEFAULT_HISTOGRAM_PATH,
    )
    scenes_per_trusted_spawn = max(
        1,
        _env_int(
            "STEREO_PAIRWISE_BACKFILL_BATCH_SCENES_PER_TRUSTED_SPAWN",
            DEFAULT_SCENES_PER_TRUSTED_SPAWN,
        ),
    )
    os.environ["STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_HISTOGRAM_PATH"] = histogram_path
    os.environ["STEREO_DOWNTOWN_UNDERGROUND_PAIRWISE_SCENES_PER_SPAWN_POINT"] = str(
        int(scenes_per_trusted_spawn)
    )

    os.environ["STEREO_OWD_YUCCA_PACK_TRUSTED_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_OWD_YUCCA_PACK_TRUSTED_HISTOGRAM_PATH"] = histogram_path
    os.environ["STEREO_OWD_YUCCA_PACK_TRUSTED_SCENES_PER_SPAWN_POINT"] = str(
        int(scenes_per_trusted_spawn)
    )

    os.environ["STEREO_ABANDONED_POWERPLANT_TRUSTED_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_ABANDONED_POWERPLANT_TRUSTED_HISTOGRAM_PATH"] = histogram_path
    os.environ["STEREO_ABANDONED_POWERPLANT_TRUSTED_SCENES_PER_SPAWN_POINT"] = str(
        int(scenes_per_trusted_spawn)
    )

    unreal.log(
        "[DatasetEngine] Starting pairwise backfill batch A | "
        f"trusted_scenes_per_spawn={scenes_per_trusted_spawn} | "
        f"output={output_dir} | histogram={histogram_path} | "
        "rocky_enabled=0"
    )

    results = []

    unreal.log("[DatasetEngine] Batch A step 1/3 | Downtown_West -> UndergroundSciFi -> Stylized_Egypt")
    results.append(
        (
            "downtown_underground_stylized",
            _run_module("run_downtown_west_then_underground_scifi_trusted_spawn_pairwise"),
        )
    )

    unreal.log("[DatasetEngine] Batch A step 2/3 | OWD_Yucca_Pack")
    results.append(
        (
            "owd_yucca_pack",
            _run_module("run_owd_yucca_pack_trusted_spawn_pairwise"),
        )
    )

    unreal.log("[DatasetEngine] Batch A step 3/3 | AbandonedPowerPlant")
    results.append(
        (
            "abandoned_powerplant",
            _run_module("run_abandoned_powerplant_trusted_spawn_pairwise"),
        )
    )

    unreal.log(f"[DatasetEngine] Pairwise backfill batch A relaunched with async map-level overlap | results={results}")
    return results


if __name__ == "__main__":
    run()
