"""Expand a scene-pair candidate protocol into frame-level model inputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PurePosixPath

from analysis_core import file_sha256


REQUIRED_COLUMNS = {
    "scene_path",
    "scene_label",
    "scene_index",
    "target_camera_index",
    "baseline_cm",
    "baseline_bin_cm",
}


def _posix_join(*parts: str) -> str:
    return str(PurePosixPath(*(part.replace("\\", "/") for part in parts)))


def _parse_frames(row: dict[str, str], override: tuple[int, ...] | None) -> tuple[int, ...]:
    if override is not None:
        return override
    raw = row.get("analysis_frames", "")
    frames = tuple(int(value) for value in raw.split(";") if value.strip())
    if not frames:
        raise ValueError(
            "Candidate CSV has no analysis_frames column/value; "
            "supply --analysis-frames."
        )
    return frames


def _read_geometry(
    metadata_path: Path,
    *,
    target_index: int,
    candidate_baseline_cm: float,
) -> tuple[float | None, float]:
    """Return fx in pixels when metadata exists and a validated baseline in m."""

    if not metadata_path.is_file():
        return None, candidate_baseline_cm / 100.0
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    intrinsics = metadata["camera_intrinsics"]
    fx_px = (
        1280.0
        * float(intrinsics["focal_length_mm"])
        / float(intrinsics["sensor_width_mm"])
    )
    matches = [
        pair
        for pair in metadata["pairwise_pairs"]
        if int(pair["camera_index_a"]) == 0
        and int(pair["camera_index_b"]) == target_index
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one cam00-to-cam{target_index:02d} pair in {metadata_path}"
        )
    metadata_baseline_cm = float(matches[0]["baseline_cm"])
    if abs(metadata_baseline_cm - candidate_baseline_cm) > 1e-7:
        raise ValueError(
            f"Baseline mismatch for {metadata_path}: "
            f"candidate={candidate_baseline_cm}, metadata={metadata_baseline_cm}"
        )
    return fx_px, metadata_baseline_cm / 100.0


def prepare_manifest(
    candidate_csv: Path,
    dataset_root: Path,
    output_csv: Path,
    summary_json: Path,
    *,
    check_files: bool,
    analysis_frames: tuple[int, ...] | None = None,
) -> dict[str, object]:
    candidate_csv = candidate_csv.resolve()
    dataset_root = dataset_root.resolve()
    output_csv = output_csv.resolve()
    summary_json = summary_json.resolve()

    rows: list[dict[str, str]] = []
    with candidate_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Candidate CSV is missing columns: {sorted(missing)}")
        for source_row in reader:
            scene_path = source_row["scene_path"].replace("\\", "/").strip("/")
            scene_label = source_row["scene_label"].strip()
            target_index = int(source_row["target_camera_index"])
            if target_index <= 0 or target_index > 5:
                raise ValueError(f"Invalid target camera index: {target_index}")
            frames = _parse_frames(source_row, analysis_frames)

            source_relpath = _posix_join(scene_path, "cam_00_rgb.mp4")
            target_relpath = _posix_join(
                scene_path, f"cam_{target_index:02d}_rgb.mp4"
            )
            source_depth_relpath = _posix_join(scene_path, "cam_00_depth.mkv")
            target_depth_relpath = _posix_join(
                scene_path, f"cam_{target_index:02d}_depth.mkv"
            )
            baseline_relpath = _posix_join(scene_path, "baseline.json")
            trajectory_relpath = _posix_join(scene_path, "trajectory.json")

            if check_files:
                for relpath in (
                    source_relpath,
                    target_relpath,
                    source_depth_relpath,
                    target_depth_relpath,
                    baseline_relpath,
                    trajectory_relpath,
                ):
                    local_path = dataset_root.joinpath(*PurePosixPath(relpath).parts)
                    if not local_path.is_file():
                        raise FileNotFoundError(local_path)

            candidate_baseline_cm = float(source_row["baseline_cm"])
            metadata_path = dataset_root.joinpath(
                *PurePosixPath(baseline_relpath).parts
            )
            fx_px, baseline_m = _read_geometry(
                metadata_path,
                target_index=target_index,
                candidate_baseline_cm=candidate_baseline_cm,
            )
            pair_id = f"{scene_label}__c00_c{target_index:02d}"
            for frame_index in frames:
                if frame_index < 0 or frame_index > 80:
                    raise ValueError(f"Frame index outside [0, 80]: {frame_index}")
                sample_id = f"{pair_id}__f{frame_index:03d}"
                rows.append(
                    {
                        "manifest_version": "stereogenbench-paired-frame-v2",
                        "sample_id": sample_id,
                        "pair_id": pair_id,
                        "scene_path": scene_path,
                        "scene_label": scene_label,
                        "scene_index": source_row["scene_index"],
                        "source_camera_index": "0",
                        "target_camera_index": str(target_index),
                        "frame_index": str(frame_index),
                        "baseline_cm": source_row["baseline_cm"],
                        "baseline_m": f"{baseline_m:.12g}",
                        "fx_px": "" if fx_px is None else f"{fx_px:.12g}",
                        "baseline_bin_cm": source_row["baseline_bin_cm"],
                        "scene_bin_coverage": source_row.get(
                            "scene_bin_coverage", ""
                        ),
                        "source_rgb_relpath": source_relpath,
                        "target_rgb_relpath": target_relpath,
                        "source_depth_relpath": source_depth_relpath,
                        "target_depth_relpath": target_depth_relpath,
                        "baseline_relpath": baseline_relpath,
                        "trajectory_relpath": trajectory_relpath,
                        "source_view": "left",
                        "target_view": "right",
                        "width": "1280",
                        "height": "1280",
                        "fps": "15",
                        "conditioning_note": (
                            "G0 disparity may be derived as baseline_m*fx_px/"
                            "decoded_source_depth_m with the canonical decoder"
                        ),
                    }
                )

    if not rows:
        raise ValueError("Candidate CSV produced no frame-level rows")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Frame-level sample_id values are not unique")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    scene_labels = sorted({row["scene_label"] for row in rows})
    pair_keys = {
        (
            row["scene_label"],
            row["target_camera_index"],
            row["baseline_bin_cm"],
        )
        for row in rows
    }
    summary: dict[str, object] = {
        "status": "metadata-only inference manifest; no model predictions",
        "candidate_csv": str(candidate_csv),
        "candidate_csv_sha256": file_sha256(candidate_csv),
        "dataset_root_checked": str(dataset_root) if check_files else None,
        "files_existence_checked": check_files,
        "video_decodability_and_frame_count_checked": False,
        "baseline_pair_and_intrinsics_metadata_checked": check_files,
        "scene_count": len(scene_labels),
        "scene_pair_count": len(pair_keys),
        "frame_sample_count": len(rows),
        "column_count": len(fieldnames),
        "frames": sorted({int(row["frame_index"]) for row in rows}),
        "source_camera_index": 0,
        "g0_conditioning_paths_included": True,
        "directly_compatible_with_current_27_column_video_evaluator": False,
        "output_csv": str(output_csv),
        "output_csv_sha256": file_sha256(output_csv),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--check-files", action="store_true")
    parser.add_argument(
        "--analysis-frames",
        help="Comma-separated zero-based frame indices; overrides CSV analysis_frames.",
    )
    args = parser.parse_args()
    override = None
    if args.analysis_frames:
        override = tuple(
            int(value.strip())
            for value in args.analysis_frames.split(",")
            if value.strip()
        )
        if not override:
            raise ValueError("--analysis-frames produced no indices")
    summary = prepare_manifest(
        args.candidate_csv,
        args.dataset_root,
        args.output_csv,
        args.summary_json,
        check_files=args.check_files,
        analysis_frames=override,
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
