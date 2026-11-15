from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

from depth_archive_utils import (
    DEPTH_CLIPPED_VALUE_COUNT_KEY,
    DEPTH_UNIT_KEY,
    TARGET_DEPTH_UNIT,
    build_uint16_meter_archive,
    decode_depth_payload,
    read_depth_archive_metadata,
)


LOGGER = logging.getLogger("convert_depth_archives_uint16_m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert legacy float32 depth archives in centimeters into uint16 meter archives."
    )
    parser.add_argument("--output-root", required=True, help="Root directory to scan recursively.")
    parser.add_argument(
        "--pattern",
        default="*_depth.npz",
        help="Glob used to discover depth archives under the output root.",
    )
    parser.add_argument(
        "--meters-per-unit",
        type=float,
        default=0.1,
        help="Fixed-point meter scale stored in each uint16 unit. Default 0.1 keeps 10cm precision.",
    )
    parser.add_argument(
        "--replace-original",
        action="store_true",
        help="Overwrite the original *_depth.npz in place. By default the script writes sibling *_uint16_m.npz files.",
    )
    parser.add_argument(
        "--suffix",
        default="_uint16_m",
        help="Suffix appended before .npz when --replace-original is not set.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip writing when the target archive already exists.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-encode archives that are already in uint16 meter format.",
    )
    parser.add_argument(
        "--allow-clipping",
        action="store_true",
        help="Allow values above uint16 range after scaling. By default the script aborts on clipping.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Optional limit for debugging.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=25,
        help="How often to emit progress logs.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path. Defaults to <output-root>/_depth_uint16_m_conversion.log",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and validate convertibility without writing files.",
    )
    return parser.parse_args()


def configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def discover_archives(output_root: Path, pattern: str) -> List[Path]:
    archives = sorted(path for path in output_root.rglob(pattern) if path.is_file())
    return archives


def build_output_path(input_path: Path, replace_original: bool, suffix: str) -> Path:
    if replace_original:
        return input_path
    return input_path.with_name(f"{input_path.stem}{suffix}{input_path.suffix}")


def is_uint16_meter_archive(depth_path: Path) -> bool:
    with np.load(depth_path, allow_pickle=False) as payload:
        metadata = read_depth_archive_metadata(payload)
        return (
            not metadata.get("is_legacy", True)
            and str(metadata.get("storage_unit", "")) == TARGET_DEPTH_UNIT
            and str(payload["depth"].dtype) == "uint16"
        )


def convert_archive(
    input_path: Path,
    output_path: Path,
    *,
    meters_per_unit: float,
    allow_clipping: bool,
    dry_run: bool,
) -> Tuple[int, int]:
    with np.load(input_path, allow_pickle=False) as payload:
        depth_cm, source_metadata = decode_depth_payload(payload, output_unit="cm")
        frame_numbers = payload["frame_numbers"].copy() if "frame_numbers" in payload.files else None

    archive_payload, conversion_stats = build_uint16_meter_archive(
        depth_cm,
        frame_numbers=frame_numbers,
        meters_per_unit=meters_per_unit,
    )
    clipped_value_count = int(conversion_stats["clipped_value_count"])
    invalid_value_count = int(conversion_stats["invalid_value_count"])

    if clipped_value_count > 0 and not allow_clipping:
        raise RuntimeError(
            f"clipping would occur ({clipped_value_count} values) at meters_per_unit={meters_per_unit}"
        )

    LOGGER.info(
        "depth archive prepared | source=%s | output=%s | legacy=%s | meters_per_unit=%.4f | "
        "invalid=%d | clipped=%d | mean_abs_error_cm=%.4f | max_abs_error_cm=%.4f",
        input_path,
        output_path,
        bool(source_metadata.get("is_legacy", False)),
        float(conversion_stats["meters_per_unit"]),
        invalid_value_count,
        clipped_value_count,
        float(conversion_stats["mean_absolute_error_cm"]),
        float(conversion_stats["max_absolute_error_cm"]),
    )

    if dry_run:
        return invalid_value_count, clipped_value_count

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output_path = Path(f"{output_path}.tmp.npz")
    np.savez_compressed(temp_output_path, **archive_payload)
    verify_archive(temp_output_path, expected_shape=archive_payload["depth"].shape, meters_per_unit=meters_per_unit)

    if output_path.exists():
        os.replace(temp_output_path, output_path)
    else:
        temp_output_path.replace(output_path)
    return invalid_value_count, clipped_value_count


def verify_archive(depth_path: Path, *, expected_shape: Tuple[int, ...], meters_per_unit: float) -> None:
    with np.load(depth_path, allow_pickle=False) as payload:
        depth = payload["depth"]
        if tuple(depth.shape) != tuple(expected_shape):
            raise RuntimeError(f"shape mismatch after conversion: {depth.shape} != {expected_shape}")
        if str(payload[DEPTH_UNIT_KEY].item()) != TARGET_DEPTH_UNIT:
            raise RuntimeError(f"converted archive unit mismatch in {depth_path}")
        clipped_value_count = int(payload[DEPTH_CLIPPED_VALUE_COUNT_KEY].item())
        stored_meters_per_unit = float(payload["depth_meters_per_unit"].item())
        if clipped_value_count < 0:
            raise RuntimeError(f"invalid clipped value count in {depth_path}")
        if abs(stored_meters_per_unit - meters_per_unit) > 1e-6:
            raise RuntimeError(
                f"meters_per_unit mismatch after conversion: {stored_meters_per_unit} != {meters_per_unit}"
            )


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    if not output_root.is_dir():
        raise RuntimeError(f"Output root does not exist: {output_root}")

    log_file = Path(args.log_file).resolve() if args.log_file else output_root / "_depth_uint16_m_conversion.log"
    configure_logging(log_file)

    archives = discover_archives(output_root, args.pattern)
    if args.max_files and int(args.max_files) > 0:
        archives = archives[: int(args.max_files)]
    if not archives:
        raise RuntimeError(f"No archives matching {args.pattern} were found under {output_root}")

    converted_count = 0
    skipped_count = 0
    invalid_value_total = 0
    clipped_value_total = 0
    failures: List[Tuple[str, str]] = []
    total_count = len(archives)

    LOGGER.info(
        "conversion started | output_root=%s | archives=%d | replace_original=%s | dry_run=%s | meters_per_unit=%.4f",
        output_root,
        total_count,
        bool(args.replace_original),
        bool(args.dry_run),
        float(args.meters_per_unit),
    )

    for index, input_path in enumerate(archives, start=1):
        try:
            if not args.force and is_uint16_meter_archive(input_path):
                LOGGER.info("skip already converted archive: %s", input_path)
                skipped_count += 1
                continue

            output_path = build_output_path(input_path, args.replace_original, args.suffix)
            if args.skip_existing and output_path.exists() and output_path != input_path:
                LOGGER.info("skip existing converted archive: %s", output_path)
                skipped_count += 1
                continue

            invalid_count, clipped_count = convert_archive(
                input_path,
                output_path,
                meters_per_unit=float(args.meters_per_unit),
                allow_clipping=bool(args.allow_clipping),
                dry_run=bool(args.dry_run),
            )
            invalid_value_total += invalid_count
            clipped_value_total += clipped_count
            converted_count += 1
            if index % max(1, int(args.log_every)) == 0 or index == total_count:
                LOGGER.info(
                    "progress | processed=%d/%d | converted=%d | skipped=%d | failures=%d",
                    index,
                    total_count,
                    converted_count,
                    skipped_count,
                    len(failures),
                )
        except Exception as exc:
            failures.append((str(input_path), str(exc)))
            LOGGER.exception("archive conversion failed: %s", input_path)

    LOGGER.info(
        "conversion complete | converted=%d | skipped=%d | failures=%d | "
        "invalid_values=%d | clipped_values=%d | log=%s",
        converted_count,
        skipped_count,
        len(failures),
        invalid_value_total,
        clipped_value_total,
        log_file,
    )

    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
