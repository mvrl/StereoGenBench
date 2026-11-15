"""Frame-index aligned access to a released StereoGenBench scene."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .depth import DecodedDepthFrame, read_depth_frame


@dataclass(frozen=True)
class CameraFiles:
    camera_index: int
    output_stem: str
    rgb_path: Path
    depth_path: Path


@dataclass(frozen=True)
class SceneFrame:
    """Synchronized data selected by one trajectory frame index."""

    frame_index: int
    camera_index: int
    rgb: np.ndarray | None
    depth: DecodedDepthFrame
    pose: Mapping[str, Any]


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required scene metadata does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _require_av():
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise ImportError(
            "Reading StereoGenBench RGB videos requires PyAV. Install it with "
            "`python -m pip install av`."
        ) from exc
    return av


def _read_rgb_frame(path: Path, ordinal: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"RGB video does not exist: {path}")
    av = _require_av()
    decoded_count = 0
    with av.open(str(path), mode="r") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in RGB file: {path}")
        stream = container.streams.video[0]
        for decoded_ordinal, frame in enumerate(container.decode(stream)):
            decoded_count += 1
            if decoded_ordinal == ordinal:
                return frame.to_ndarray(format="rgb24")
    raise IndexError(
        f"RGB frame ordinal {ordinal} is out of range; decoded {decoded_count} "
        f"frame(s) from {path}."
    )


class SceneReader:
    """Read RGB, metric depth, and pose from one released scene.

    Alignment is defined by the order of the decoded frames and the matching
    entry in ``trajectory.json``. Presentation timestamps are never used.
    """

    def __init__(self, scene_dir: str | Path):
        self.scene_dir = Path(scene_dir)
        if not self.scene_dir.is_dir():
            raise NotADirectoryError(f"Scene directory does not exist: {self.scene_dir}")

        self.trajectory = _read_json_object(self.scene_dir / "trajectory.json")
        self.baseline = _read_json_object(self.scene_dir / "baseline.json")

        frames = self.trajectory.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError("trajectory.json must contain a non-empty 'frames' list.")

        self._frame_records: dict[int, tuple[int, dict[str, Any]]] = {}
        for ordinal, record in enumerate(frames):
            if not isinstance(record, dict) or not isinstance(record.get("frame"), int):
                raise ValueError(
                    f"trajectory frame at ordinal {ordinal} must contain an integer 'frame'."
                )
            frame_index = int(record["frame"])
            if frame_index in self._frame_records:
                raise ValueError(f"Duplicate trajectory frame index: {frame_index}")
            self._frame_records[frame_index] = (ordinal, record)

        camera_order = self.trajectory.get("camera_order")
        if not isinstance(camera_order, list) or not camera_order:
            raise ValueError("trajectory.json must contain a non-empty 'camera_order' list.")

        self._camera_stems: dict[int, str] = {}
        for record in camera_order:
            if not isinstance(record, dict):
                raise ValueError("Each camera_order entry must be a JSON object.")
            camera_index = record.get("camera_index")
            output_stem = record.get("output_stem")
            if not isinstance(camera_index, int) or not isinstance(output_stem, str):
                raise ValueError(
                    "Each camera_order entry needs integer camera_index and string output_stem."
                )
            if camera_index in self._camera_stems:
                raise ValueError(f"Duplicate camera index in camera_order: {camera_index}")
            self._camera_stems[camera_index] = output_stem

    @property
    def frame_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._frame_records))

    @property
    def camera_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._camera_stems))

    @property
    def frame_count(self) -> int:
        return len(self._frame_records)

    def camera_files(self, camera_index: int) -> CameraFiles:
        try:
            stem = self._camera_stems[camera_index]
        except KeyError as exc:
            raise KeyError(
                f"Unknown camera index {camera_index}; available: {self.camera_indices}"
            ) from exc
        return CameraFiles(
            camera_index=camera_index,
            output_stem=stem,
            rgb_path=self.scene_dir / f"{stem}_rgb.mp4",
            depth_path=self.scene_dir / f"{stem}_depth.mkv",
        )

    def _frame_record(self, frame_index: int) -> tuple[int, dict[str, Any]]:
        try:
            return self._frame_records[frame_index]
        except KeyError as exc:
            raise IndexError(
                f"Unknown trajectory frame {frame_index}; available range is "
                f"{self.frame_indices[0]}..{self.frame_indices[-1]}."
            ) from exc

    @staticmethod
    def _camera_pose(frame_record: Mapping[str, Any], camera_index: int) -> Mapping[str, Any]:
        poses = frame_record.get("camera_poses")
        if not isinstance(poses, list):
            raise ValueError("A trajectory frame is missing its camera_poses list.")
        matches = [
            pose
            for pose in poses
            if isinstance(pose, dict) and pose.get("camera_index") == camera_index
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one pose for camera {camera_index}, found {len(matches)}."
            )
        return matches[0]

    def load_frame(
        self,
        camera_index: int,
        frame_index: int,
        *,
        include_rgb: bool = True,
    ) -> SceneFrame:
        """Load synchronized data for one camera and trajectory frame.

        The trajectory frame's list ordinal selects the corresponding decoded
        RGB and depth frames. This prevents mismatched alignment caused by
        differing container frame-rate or timestamp metadata.
        """

        ordinal, frame_record = self._frame_record(frame_index)
        files = self.camera_files(camera_index)
        depth = read_depth_frame(files.depth_path, ordinal)
        rgb = _read_rgb_frame(files.rgb_path, ordinal) if include_rgb else None
        if rgb is not None and rgb.shape[:2] != depth.meters.shape:
            raise ValueError(
                f"RGB/depth shape mismatch for camera {camera_index}, frame {frame_index}: "
                f"{rgb.shape[:2]} vs {depth.meters.shape}."
            )
        return SceneFrame(
            frame_index=frame_index,
            camera_index=camera_index,
            rgb=rgb,
            depth=depth,
            pose=self._camera_pose(frame_record, camera_index),
        )
