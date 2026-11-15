import importlib
import os
import sys
from collections import Counter, defaultdict

import unreal


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


from assetsville_trusted_spawn_points import ASSETSVILLE_USER_PRIORITY_TRUSTED_SPAWN_LOCATIONS_CM


DEFAULT_OUTPUT_DIR = "./_workspace/last_dance"
DEFAULT_SCENES_PER_SPAWN_POINT = 100
ASSETSVILLE_MAP = "/Game/AssetsvilleTown/Maps/Demonstration"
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


def _build_balanced_stages(trusted_module, uniform_module, scenes_per_spawn_point: int, output_dir: str):
    stage_class = trusted_module.TrustedSpawnStage
    user_priority_locations = {
        tuple(float(value) for value in location)
        for location in ASSETSVILLE_USER_PRIORITY_TRUSTED_SPAWN_LOCATIONS_CM
    }

    uniform_stages = uniform_module._build_uniform_stages(  # pylint: disable=protected-access
        stage_class,
        scenes_per_spawn_point,
    )
    existing_map_counts, existing_spawn_counts = _scan_existing_scene_counts(output_dir)

    underfilled_entries = []
    for stage_index, stage in enumerate(uniform_stages):
        map_key = _map_output_key_from_map_path(stage.map_path)
        for spawn_index, spawn_location in enumerate(stage.spawn_locations_cm):
            spawn_location = tuple(float(value) for value in spawn_location)
            spawn_key = _spawn_key_from_location_cm(spawn_location)
            current_count = int(existing_spawn_counts.get((map_key, spawn_key), 0))
            if current_count >= scenes_per_spawn_point:
                continue

            remaining_scene_count = int(scenes_per_spawn_point - current_count)
            is_user_priority_location = (
                stage.map_path == ASSETSVILLE_MAP and spawn_location in user_priority_locations
            )
            underfilled_entries.append(
                {
                    "stage": stage,
                    "stage_index": int(stage_index),
                    "spawn_index": int(spawn_index),
                    "map_key": map_key,
                    "spawn_key": spawn_key,
                    "spawn_location": spawn_location,
                    "current_count": current_count,
                    "remaining_scene_count": remaining_scene_count,
                    "is_user_priority_location": is_user_priority_location,
                }
            )

    underfilled_entries.sort(
        key=lambda entry: (
            int(entry["current_count"]),
            0 if bool(entry["is_user_priority_location"]) else 1,
            str(entry["map_key"]),
            int(entry["stage_index"]),
            int(entry["spawn_index"]),
        )
    )

    running_map_quotas = defaultdict(int)
    for map_key, current_count in existing_map_counts.items():
        running_map_quotas[str(map_key)] = int(current_count)

    balanced_stages = []
    for entry in underfilled_entries:
        running_map_quotas[entry["map_key"]] += int(entry["remaining_scene_count"])
        stage = entry["stage"]
        balanced_stages.append(
            stage_class(
                name=(
                    f"{entry['map_key']}_{entry['spawn_key']}"
                    "_pairwise_uniform_global_fill"
                ),
                map_path=stage.map_path,
                spawn_locations_cm=(entry["spawn_location"],),
                target_scene_count=int(entry["remaining_scene_count"]),
                baseline_mode="pairwise_uniform",
                camera_x_min_cm=stage.camera_x_min_cm,
                camera_x_max_cm=stage.camera_x_max_cm,
                absolute_map_quota=int(running_map_quotas[entry["map_key"]]),
            )
        )

    return tuple(balanced_stages), underfilled_entries


def run():
    scenes_per_spawn_point = max(
        1,
        _env_int(
            "STEREO_SAFE_PAIRWISE_GLOBAL_BALANCED_SCENES_PER_SPAWN_POINT",
            _env_int(
                "STEREO_SAFE_PAIRWISE_UNIFORM_SCENES_PER_SPAWN_POINT",
                DEFAULT_SCENES_PER_SPAWN_POINT,
            ),
        ),
    )
    output_dir = _env_str(
        "STEREO_SAFE_PAIRWISE_GLOBAL_BALANCED_OUTPUT_DIR",
        _env_str("STEREO_SAFE_PAIRWISE_UNIFORM_OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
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
    os.environ["STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH"] = _env_str(
        "STEREO_SAFE_PAIRWISE_GLOBAL_BALANCED_HISTOGRAM_PATH",
        os.path.join(output_dir, "_pairwise_uniform_baseline_histogram.json").replace("\\", "/"),
    )

    trusted_module = importlib.import_module("run_trusted_spawn_priority")
    trusted_module = importlib.reload(trusted_module)
    uniform_module = importlib.import_module("run_safe_spawn_uniform_priority")
    uniform_module = importlib.reload(uniform_module)

    stages, underfilled_entries = _build_balanced_stages(
        trusted_module,
        uniform_module,
        scenes_per_spawn_point,
        output_dir,
    )

    if not stages:
        unreal.log(
            "[DatasetEngine] Global-balanced pairwise-uniform trusted spawn launcher found no "
            f"underfilled spawn points at target={scenes_per_spawn_point} | output={output_dir}"
        )
        return None

    trusted_module.STAGES = stages
    trusted_module.SCENES_PER_SPAWN_POINT = scenes_per_spawn_point
    trusted_module.DEFAULT_OUTPUT_DIR = output_dir

    additional_scene_target = sum(
        int(entry["remaining_scene_count"]) for entry in underfilled_entries
    )
    prioritized_stage_count = sum(
        1 for entry in underfilled_entries if bool(entry["is_user_priority_location"])
    )
    unreal.log(
        "[DatasetEngine] Starting global-balanced safe-spawn pairwise-uniform priority launcher | "
        f"underfilled_spawn_points={len(stages)} | "
        f"prioritized_new_assetsville_spawns={prioritized_stage_count} | "
        f"target_scenes_per_spawn={scenes_per_spawn_point} | "
        f"additional_scene_target={additional_scene_target} | output={output_dir} | "
        f"histogram={os.environ['STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH']}"
    )

    preview_limit = min(15, len(underfilled_entries))
    for preview_index in range(preview_limit):
        entry = underfilled_entries[preview_index]
        unreal.log(
            "[DatasetEngine] Global-balanced queue preview | "
            f"rank={preview_index + 1}/{len(underfilled_entries)} | "
            f"map={entry['map_key']} | spawn={entry['spawn_key']} | "
            f"current={entry['current_count']} | remaining={entry['remaining_scene_count']} | "
            f"user_priority={bool(entry['is_user_priority_location'])}"
        )

    return trusted_module.run(stages=stages)


if __name__ == "__main__":
    run()
