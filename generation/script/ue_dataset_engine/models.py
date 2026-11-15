from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CharacterAnimationSet:
    skeletal_mesh_path: str
    skeletal_mesh: object
    skeleton_path: str
    animation_paths: List[str]
    animation_assets: List[object]


@dataclass
class SpawnedCharacter:
    actor: object
    skeletal_mesh_component: object
    mesh_asset: object
    animation_asset: object
    animation_play_length_seconds: float
    animation_section_end_frame_exclusive: int
    focus_point: object
    animation_playback_mode: str = "fit"
    trusted_ground_height_z: Optional[float] = None


@dataclass
class CameraRigPose:
    frame: int
    location: object
    rotation: object
    focus_point: object


@dataclass
class TrajectoryComparisonPose:
    frame: int
    x_cm: float
    y_cm: float
    z_cm: float
    yaw_deg: float
    pitch_deg: float


@dataclass
class SpawnedCameraRig:
    cameras: List[object]
    camera_names: List[str]
    adjacent_baselines_cm: List[float]
    cumulative_offsets_cm: List[float]
    focal_length_mm: float
    aperture_fstop: float
    max_aperture_fstop: float
    sensor_width_mm: float
    sensor_height_mm: float
    base_poses: List[CameraRigPose]
    poses_by_camera: Dict[str, List[CameraRigPose]]
    trajectory_comparison_poses: List[TrajectoryComparisonPose] = field(default_factory=list)
    spawn_key: str = ""
    trajectory_key: str = ""
    trajectory_source: str = "live"


@dataclass
class BuiltSequenceSet:
    base_sequence: object
    base_sequence_path: str
    camera_sequence_paths: Dict[str, str]
    temporary_asset_paths: List[str] = field(default_factory=list)


@dataclass
class SceneExecutionContext:
    map_path: str
    map_name: str
    scene_index: int
    scene_label: str
    output_directory: str
    spawn_key: str
    trajectory_key: str
    character: SpawnedCharacter
    camera_rig: SpawnedCameraRig
    sequence_set: BuiltSequenceSet

    def iter_spawned_actors(self) -> List[object]:
        return [self.character.actor] + list(self.camera_rig.cameras)
