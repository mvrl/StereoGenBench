import importlib
import json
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
DEFAULT_TRAIN_MAP_DIR = "F:/Stereo_dataset/train/Pairwise_Uniform/SeyeonjeongPavilion"
DEFAULT_IMPORT_LEDGER_PATH = (
    "./_workspace/last_dance/_trajectory_usage_registry/train_split_import_registry.json"
)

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


def _normalize_path(path_value: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(path_value or ""))))


def _read_json(json_path: str):
    with open(json_path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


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


def _load_imported_last_dance_sources(ledger_path: str) -> set[str]:
    normalized_ledger_path = _normalize_path(ledger_path)
    if not os.path.isfile(normalized_ledger_path):
        return set()

    try:
        payload = _read_json(normalized_ledger_path)
    except Exception:
        return set()

    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return set()

    imported_sources = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        if str(record.get("status") or "").strip().lower() != "imported_to_train":
            continue
        if str(record.get("split") or "").strip().lower() != "train":
            continue
        if str(record.get("type_label") or "").strip() != "Pairwise_Uniform":
            continue
        if str(record.get("map_name") or "").strip() != "SeyeonjeongPavilion":
            continue
        source_dir = str(record.get("source_dir") or "").strip()
        if not source_dir:
            continue
        imported_sources.add(_normalize_path(source_dir))
    return imported_sources


def _scan_complete_scene_counts(root_dir: str, *, excluded_scene_dirs: set[str] | None = None):
    normalized_root_dir = _normalize_path(root_dir)
    map_count = 0
    spawn_counts = Counter()
    incomplete_scene_dirs = []

    if not os.path.isdir(normalized_root_dir):
        return map_count, spawn_counts, incomplete_scene_dirs

    excluded_scene_dirs = excluded_scene_dirs or set()
    for current_root, dir_names, file_names in os.walk(normalized_root_dir):
        base_name = os.path.basename(current_root)
        if not str(base_name).lower().startswith("scene_"):
            continue

        normalized_current_root = _normalize_path(current_root)
        if normalized_current_root in excluded_scene_dirs:
            dir_names[:] = []
            continue

        marker_path = os.path.join(current_root, "_scene_complete.json")
        if "_scene_complete.json" not in file_names:
            incomplete_scene_dirs.append(normalized_current_root)
            dir_names[:] = []
            continue

        try:
            marker_payload = _read_json(marker_path)
        except Exception:
            incomplete_scene_dirs.append(normalized_current_root)
            dir_names[:] = []
            continue

        spawn_key = str(marker_payload.get("spawn_key") or "").strip()
        if not spawn_key:
            relative_path = os.path.relpath(current_root, normalized_root_dir)
            path_parts = [part for part in relative_path.split(os.sep) if part]
            if len(path_parts) >= 2:
                spawn_key = str(path_parts[0]).strip()
        if not spawn_key:
            incomplete_scene_dirs.append(normalized_current_root)
            dir_names[:] = []
            continue

        map_count += 1
        spawn_counts[spawn_key] += 1
        dir_names[:] = []

    return map_count, spawn_counts, incomplete_scene_dirs


def _build_underfilled_stages(
    trusted_module,
    *,
    scenes_per_spawn_point: int,
    output_dir: str,
    train_map_dir: str,
    import_ledger_path: str,
):
    stage_class = trusted_module.TrustedSpawnStage
    map_key = _map_output_key_from_map_path(SEYEONJEONG_PAVILION_MAP)
    pending_map_dir = os.path.join(_normalize_path(output_dir), map_key)

    imported_last_dance_sources = _load_imported_last_dance_sources(import_ledger_path)
    train_map_count, train_spawn_counts, _ = _scan_complete_scene_counts(train_map_dir)
    pending_map_count, pending_spawn_counts, pending_incomplete_scene_dirs = _scan_complete_scene_counts(
        pending_map_dir,
        excluded_scene_dirs=imported_last_dance_sources,
    )

    underfilled_entries = []
    for spawn_index, spawn_location in enumerate(SEYEONJEONG_PAVILION_TRUSTED_SPAWN_LOCATIONS_CM):
        spawn_location = tuple(float(value) for value in spawn_location)
        spawn_key = _spawn_key_from_location_cm(spawn_location)
        current_train_count = int(train_spawn_counts.get(spawn_key, 0))
        current_pending_count = int(pending_spawn_counts.get(spawn_key, 0))
        current_combined_count = current_train_count + current_pending_count
        if current_combined_count >= scenes_per_spawn_point:
            continue

        underfilled_entries.append(
            {
                "spawn_index": int(spawn_index),
                "spawn_location": spawn_location,
                "spawn_key": spawn_key,
                "current_train_count": current_train_count,
                "current_pending_count": current_pending_count,
                "current_combined_count": current_combined_count,
                "remaining_scene_count": int(scenes_per_spawn_point - current_combined_count),
            }
        )

    underfilled_entries.sort(
        key=lambda entry: (
            int(entry["current_combined_count"]),
            int(entry["spawn_index"]),
        )
    )

    running_output_map_quota = int(pending_map_count)
    stages = []
    for entry in underfilled_entries:
        running_output_map_quota += int(entry["remaining_scene_count"])
        stages.append(
            stage_class(
                name=(
                    f"SeyeonjeongPavilion_{entry['spawn_key']}"
                    "_pairwise_uniform_train_gap_fill"
                ),
                map_path=SEYEONJEONG_PAVILION_MAP,
                spawn_locations_cm=(entry["spawn_location"],),
                target_scene_count=int(entry["remaining_scene_count"]),
                baseline_mode="pairwise_uniform",
                absolute_map_quota=int(running_output_map_quota),
            )
        )

    return {
        "stages": tuple(stages),
        "underfilled_entries": underfilled_entries,
        "train_map_count": int(train_map_count),
        "pending_map_count": int(pending_map_count),
        "pending_incomplete_scene_count": int(len(pending_incomplete_scene_dirs)),
        "combined_map_count": int(train_map_count + pending_map_count),
        "additional_scene_target": int(
            sum(int(entry["remaining_scene_count"]) for entry in underfilled_entries)
        ),
        "target_map_scene_count": int(
            scenes_per_spawn_point * len(SEYEONJEONG_PAVILION_TRUSTED_SPAWN_LOCATIONS_CM)
        ),
        "pending_map_dir": pending_map_dir,
    }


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
    train_map_dir = _env_str(
        "STEREO_SEYEONJEONG_PAVILION_TRAIN_MAP_DIR",
        DEFAULT_TRAIN_MAP_DIR,
    )
    import_ledger_path = _env_str(
        "STEREO_SEYEONJEONG_PAVILION_IMPORT_LEDGER_PATH",
        DEFAULT_IMPORT_LEDGER_PATH,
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

    build_result = _build_underfilled_stages(
        trusted_module,
        scenes_per_spawn_point=scenes_per_spawn_point,
        output_dir=output_dir,
        train_map_dir=train_map_dir,
        import_ledger_path=import_ledger_path,
    )
    stages = build_result["stages"]
    underfilled_entries = build_result["underfilled_entries"]

    if not stages:
        unreal.log(
            "[DatasetEngine] SeyeonjeongPavilion train-gap trusted-spawn pairwise launcher found no "
            f"underfilled spawn points at target={scenes_per_spawn_point} | "
            f"train_map_count={build_result['train_map_count']} | "
            f"pending_map_count={build_result['pending_map_count']} | "
            f"output={output_dir}"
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

    unreal.log(
        "[DatasetEngine] Starting SeyeonjeongPavilion train-gap trusted-spawn pairwise launcher | "
        f"underfilled_spawn_points={len(stages)} | "
        f"scenes_per_spawn_point={scenes_per_spawn_point} | "
        f"train_map_count={build_result['train_map_count']} | "
        f"pending_map_count={build_result['pending_map_count']} | "
        f"pending_incomplete_scene_count={build_result['pending_incomplete_scene_count']} | "
        f"combined_map_count={build_result['combined_map_count']} | "
        f"additional_scene_target={build_result['additional_scene_target']} | "
        f"target_map_scene_count={build_result['target_map_scene_count']} | "
        f"output={output_dir} | pending_map_dir={build_result['pending_map_dir']} | "
        f"train_map_dir={train_map_dir} | histogram={histogram_path}"
    )

    for preview_index, entry in enumerate(underfilled_entries):
        unreal.log(
            "[DatasetEngine] Train-gap trusted spawn queue preview | "
            f"rank={preview_index + 1}/{len(underfilled_entries)} | "
            f"spawn={entry['spawn_key']} | "
            f"train={entry['current_train_count']} | "
            f"pending={entry['current_pending_count']} | "
            f"combined={entry['current_combined_count']} | "
            f"remaining={entry['remaining_scene_count']}"
        )

    return trusted_module.run(stages=stages)


if __name__ == "__main__":
    run()
