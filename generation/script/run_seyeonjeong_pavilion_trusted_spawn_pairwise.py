import importlib
import os
import sys
from collections import Counter

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_SCENES_PER_SPAWN_POINT = 100
DEFAULT_HISTOGRAM_PATH = "./_workspace/last_dance/_pairwise_uniform_baseline_histogram.json"

SEYEONJEONG_PAVILION_MAP = "/Game/SeyeonjeongPavilion/Level/Demo"
SEYEONJEONG_PAVILION_TRUSTED_SPAWN_LOCATIONS_CM = (
    (-556.166246, -4042.811113, 1340.147138),
    (-556.166247, -3397.119103, 1340.147138),
    (-2994.113347, -4546.487658, 1397.621854),
    (206.91589, -957.562456, 1338.040472),
    (844.528657, -1720.599768, 1340.290678),
    (738.44296, -38.05838, 1300.769857),
    (-654.786537, 1069.287911, 1339.578005),
)

POSITION_QUANTIZATION_CM = 50.0
YAW_QUANTIZATION_DEG = 15.0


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


def _signed_bucket(bucket_value: int) -> str:
    prefix = "m" if int(bucket_value) < 0 else "p"
    return f"{prefix}{abs(int(bucket_value)):05d}"


def _spawn_key_from_location_cm(location_cm, *, yaw_degrees: float = 0.0) -> str:
    quantized_x = int(round(float(location_cm[0]) / POSITION_QUANTIZATION_CM))
    quantized_y = int(round(float(location_cm[1]) / POSITION_QUANTIZATION_CM))
    quantized_z = int(round(float(location_cm[2]) / POSITION_QUANTIZATION_CM))
    quantized_yaw = int(round(float(yaw_degrees) / YAW_QUANTIZATION_DEG))
    return (
        f"spawn_x{_signed_bucket(quantized_x)}"
        f"_y{_signed_bucket(quantized_y)}"
        f"_z{_signed_bucket(quantized_z)}"
        f"_yaw{_signed_bucket(quantized_yaw)}"
    )


def _map_output_key_from_map_path(map_path: str) -> str:
    normalized = str(map_path or "").replace("\\", "/").strip("/")
    parts = [part for part in normalized.split("/") if part]
    if len(parts) >= 2 and parts[0].lower() == "game":
        return parts[1]
    if parts:
        return parts[0]
    return "UnknownMap"


def _scan_existing_scene_counts(output_dir: str):
    map_counts = Counter()
    map_spawn_counts = Counter()

    if not os.path.isdir(output_dir):
        return map_counts, map_spawn_counts

    for current_root, _dir_names, file_names in os.walk(output_dir):
        if "_scene_complete.json" not in file_names:
            continue

        relative_root = os.path.relpath(current_root, output_dir)
        path_parts = [part for part in relative_root.split(os.sep) if part]
        if len(path_parts) < 2:
            continue

        map_key = str(path_parts[0])
        spawn_key = str(path_parts[1])
        map_counts[map_key] += 1
        map_spawn_counts[(map_key, spawn_key)] += 1

    return map_counts, map_spawn_counts


def _build_underfilled_stages(trusted_module, scenes_per_spawn_point: int, output_dir: str):
    stage_class = trusted_module.TrustedSpawnStage
    map_key = _map_output_key_from_map_path(SEYEONJEONG_PAVILION_MAP)
    existing_map_counts, existing_spawn_counts = _scan_existing_scene_counts(output_dir)

    underfilled_entries = []
    for spawn_index, spawn_location in enumerate(SEYEONJEONG_PAVILION_TRUSTED_SPAWN_LOCATIONS_CM):
        spawn_location = tuple(float(value) for value in spawn_location)
        spawn_key = _spawn_key_from_location_cm(spawn_location)
        current_count = int(existing_spawn_counts.get((map_key, spawn_key), 0))
        if current_count >= scenes_per_spawn_point:
            continue

        underfilled_entries.append(
            {
                "spawn_index": int(spawn_index),
                "spawn_location": spawn_location,
                "spawn_key": spawn_key,
                "current_count": current_count,
                "remaining_scene_count": int(scenes_per_spawn_point - current_count),
            }
        )

    underfilled_entries.sort(
        key=lambda entry: (
            int(entry["current_count"]),
            int(entry["spawn_index"]),
        )
    )

    running_map_quota = int(existing_map_counts.get(map_key, 0))
    stages = []
    for entry in underfilled_entries:
        running_map_quota += int(entry["remaining_scene_count"])
        stages.append(
            stage_class(
                name=(
                    f"SeyeonjeongPavilion_{entry['spawn_key']}"
                    "_pairwise_uniform_global_fill"
                ),
                map_path=SEYEONJEONG_PAVILION_MAP,
                spawn_locations_cm=(entry["spawn_location"],),
                target_scene_count=int(entry["remaining_scene_count"]),
                baseline_mode="pairwise_uniform",
                absolute_map_quota=int(running_map_quota),
            )
        )

    return tuple(stages), underfilled_entries, int(existing_map_counts.get(map_key, 0))


def run():
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_SEYEONJEONG_PAVILION_TRUSTED_SCENES_PER_SPAWN_POINT",
            DEFAULT_SCENES_PER_SPAWN_POINT,
        ),
    )
    output_dir = _env_str(
        "STEREO_SEYEONJEONG_PAVILION_TRUSTED_OUTPUT_DIR",
        DEFAULT_OUTPUT_DIR,
    )
    histogram_path = _env_str(
        "STEREO_SEYEONJEONG_PAVILION_TRUSTED_HISTOGRAM_PATH",
        DEFAULT_HISTOGRAM_PATH,
    )

    os.environ["STEREO_TRUSTED_SPAWN_OUTPUT_DIR"] = output_dir
    os.environ["STEREO_TRUSTED_CONTINUE_RANDOM_AFTER_PRIORITY"] = "0"
    os.environ["STEREO_BASELINE_DISTRIBUTION_MODE"] = "pairwise_uniform"
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_BIN_SIZE_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MIN_ADJACENT_GAP_CM", "10")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_MAX_TOTAL_SPAN_CM", "200")
    os.environ.setdefault("STEREO_PAIRWISE_UNIFORM_CANDIDATE_COUNT", "96")
    os.environ["STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH"] = histogram_path

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)

    stages, underfilled_entries, existing_map_count = _build_underfilled_stages(
        trusted_module,
        scenes_per_spawn_point,
        output_dir,
    )

    if not stages:
        unreal.log(
            "[DatasetEngine] SeyeonjeongPavilion trusted-spawn pairwise launcher found no "
            f"underfilled spawn points at target={scenes_per_spawn_point} | output={output_dir}"
        )
        return None

    trusted_module.STAGES = stages
    trusted_module.SCENES_PER_SPAWN_POINT = scenes_per_spawn_point
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    if not os.path.isfile(histogram_path):
        unreal.log_warning(
            "[DatasetEngine] Pairwise histogram file does not exist yet. "
            f"A new histogram will be started at: {histogram_path}"
        )

    additional_scene_target = sum(
        int(entry["remaining_scene_count"]) for entry in underfilled_entries
    )
    total_completed_target = existing_map_count + additional_scene_target
    unreal.log(
        "[DatasetEngine] Starting SeyeonjeongPavilion trusted-spawn pairwise launcher | "
        f"underfilled_spawn_points={len(stages)} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"existing_map_scene_count={existing_map_count} | "
        f"additional_scene_target={additional_scene_target} | "
        f"target_map_scene_count={total_completed_target} | "
        f"output={output_dir} | histogram={histogram_path}"
    )

    for preview_index, entry in enumerate(underfilled_entries):
        unreal.log(
            "[DatasetEngine] Trusted spawn queue preview | "
            f"rank={preview_index + 1}/{len(underfilled_entries)} | "
            f"spawn={entry['spawn_key']} | "
            f"current={entry['current_count']} | "
            f"remaining={entry['remaining_scene_count']}"
        )

    return trusted_module.run(stages=stages)


if __name__ == "__main__":
    run()
