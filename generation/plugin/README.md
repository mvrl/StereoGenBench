# StereoGenRig: multi-camera generation in your own Unreal project

StereoGenRig packages the StereoGenBench production pipeline as an Unreal
Engine plugin. You supply maps, characters, and animations, describe the
camera rig and clip in one config file, and it renders synchronized RGB and
metric-depth video for every camera in the pipeline's production layout,
which `stereogenbench_io.SceneReader` reads.

![Plugin output for two scenes: six cameras, each with an RGB frame and colour-coded depth](figures/release_assets.jpg)

Two scenes rendered by the plugin with six cameras at 1280 x 1280: frame 40 of
each camera and its depth map (blue near, red far).

```mermaid
flowchart LR
    assets["Your Unreal project<br/>maps, characters, animations"] --> run
    config["Config file<br/>camera rig, clip, spawn points"] --> run["stereogen.py run"]
    run --> editor["Unreal Editor<br/>places the character, plans the camera path,<br/>renders every camera"]
    editor --> scenes["Scene folders<br/>RGB video, depth video, camera poses"]
    scenes --> tools["SceneReader, geometry check,<br/>preview sheet"]
```

## Requirements

- Unreal Engine 5.5 on a machine with a GPU. Rendering runs Movie Render Queue
  inside an editor session.
- An Unreal project with at least one map, one skeletal-mesh character, and
  one animation sequence on that character's skeleton.
- Host Python 3.11 or newer with `numpy`, `OpenEXR`, `av`, and one of
  `opencv-python`, `imageio`, or `Pillow`.
- `ffmpeg` and `ffprobe` on `PATH`.

## Quick start

From this `generation/plugin/` directory:

```bash
python stereogen.py install --project D:/UnrealProjects/MyProject/MyProject.uproject
python stereogen.py doctor --config my_run.toml
python stereogen.py run --config my_run.toml
```

1. `install` copies the plugin into `<project>/Plugins/StereoGenRig`.
2. Copy [`examples/third_person_template.toml`](examples/third_person_template.toml)
   to `my_run.toml`, set `[project] uproject`, and list your assets.
3. `doctor` checks the config, the assets on disk, the editor, the host Python
   packages, and FFmpeg. `run` repeats these checks, opens Unreal Editor,
   renders and postprocesses every scene, closes the editor, and reports the
   result. A rerun with the same output directory resumes after the completed
   scenes. `run` exits with a non-zero code when the run fails or ends
   incomplete; `<output_dir>/_stereogen/run_status.json` holds the details.

To start a run from an editor that is already open, use its Python console:

```python
import stereogen_rig
stereogen_rig.run("D:/configs/my_run.toml")
```

## Config reference

The config is a TOML or JSON file. Relative paths resolve against the config
file's directory.

| Section | Key | Default | Meaning |
| --- | --- | --- | --- |
| `project` | `uproject` | required by the CLI | Path to the `.uproject` file |
| | `engine_root` | from the Epic launcher | Unreal Engine installation folder |
| `assets` | `maps` | required | Map asset paths such as `/Game/Maps/Street` |
| | `characters` | required | Skeletal meshes, or folders searched recursively |
| | `animations` | required | Animation sequences, or folders searched recursively |
| `cameras` | `count` | 6 | Cameras in the rig, 2 or more |
| | `baseline_mode` | `uniform` | `gaussian`, `uniform`, or `pairwise_uniform` |
| | `baseline_range_cm` | by mode | See the baseline modes below |
| | `baseline_mean_cm`, `baseline_std_cm` | 6.38, 0.5 | Spacing distribution in `gaussian` mode |
| | `focal_length_range_mm` | [18, 85] | Focal length, sampled per scene |
| | `sensor_width_mm` | 23.76 | Sensor width; the height follows the resolution aspect |
| | `resolution` | [1280, 1280] | Frame size in pixels |
| `sequence` | `frame_count` | 81 | Frames per clip, 5 or more |
| | `fps` | 15 | Frame rate |
| `run` | `output_dir` | required | Output root |
| | `scenes_per_map` | 15 | Scenes rendered in each map |
| | `total_scenes` | `scenes_per_map` x maps | Total scene budget |
| | `seed` | random | Seed for spawn, animation, and camera sampling |
| | `host_python`, `ffmpeg`, `ffprobe` | `python`, `ffmpeg`, `ffprobe` | Executables used for postprocessing |

Each scene pairs a character mesh with an animation on the same skeleton.
Import FBX characters and animations into the project with the editor first.

### Baseline modes

The rig is a collinear array of parallel cameras spaced along the camera's
right axis.

| Mode | `baseline_range_cm` sets | Default |
| --- | --- | --- |
| `gaussian` | Clamp on each adjacent spacing drawn from N(mean, std) | [4.5, 8.5] |
| `uniform` | Range of each adjacent spacing | [1, 150] |
| `pairwise_uniform` | Range of the distance between every camera pair; spacings are chosen to balance pair distances across scenes | [10, 200] |

![Four rigs on template content: two, three, four, and six cameras with different baseline modes, frame sizes, and clip lengths](figures/camera_rigs.jpg)

Four configs on Unreal template content. Each row is one scene; the caption
gives the camera count, baseline mode, frame size, and clip.

### Spawn points

Each scene places one animated character, and the camera path orbits it. List
the places where a character may stand, per map, in Unreal centimetres:

```toml
[spawn."/Game/Maps/Street"]
points_cm = [[0, 0, 0], [400, -200, 0]]
trusted = false
```

To collect the points in the editor, open the map, place Target Point actors
where characters should stand (or select any actors there), and run this in
the Python console. It prints a block to paste into the config:

```python
import stereogen_rig
print(stereogen_rig.spawn_points_block())
```

Points are projected to the ground and validated. `trusted = true` places the
character exactly at each point. Scenes cycle through the points, and a point
that fails validation ends its map with the run reported as `incomplete`. The
engine renders up to 10 camera trajectories at a spawn point before moving on;
set `max_consecutive_trajectory_renders_per_spawn` under
`[advanced.camera_rig]` to change that.

A map without an entry is searched from above for flat, unobstructed ground,
starting from its `PlayerStart`, `TargetPoint`, and `NavMeshBoundsVolume`
actors. The search suits open ground. In both release environments of the
verified runs it placed the character on a building roof, so list spawn points
for interiors and for maps with buildings.

![The same restaurant map with the automatic search, which stands the character on the roof, and with a configured spawn point inside the room](figures/spawn_points.jpg)

### Advanced settings

`[advanced.<section>]` sets any field of the engine configuration in
[`../script/ue_dataset_engine/config.py`](../script/ue_dataset_engine/config.py).
Sections are `engine` (top-level fields), `sequence`, `camera_rig`, `spawn`,
`render`, `source_import`, and `postprocess`.

```toml
[advanced.camera_rig]
orbit_distance_max_cm = 400.0
orbit_elevation_max_deg = 45.0

[advanced.render]
spatial_sample_count = 4
```

Defaults follow the release launcher `script/run_production_batch.py`: six
cameras, 81 frames at 15 fps, 1280 x 1280. For other clip lengths and frame
rates, clip-length and per-frame motion thresholds rescale from that clip.

By default the camera orbits several metres from the character at elevations
up to 85 degrees. In a room with a low ceiling, lower `orbit_distance_max_cm`
and `orbit_elevation_max_deg` so the path stays clear of ceiling fixtures.

## Output

```text
<output_dir>/<Map>/<spawn>/<trajectory>/scene_000/
  left_rgb.mp4    right_rgb.mp4    cam_02_rgb.mp4    ...   cameras 0, 1, 2, ...
  left_depth.mkv  right_depth.mkv  cam_02_depth.mkv  ...   lossless log-depth codes
  baseline.json     rig spacing, pair distances, intrinsics
  trajectory.json   per-frame pose of every camera
<output_dir>/_stereogen/run_status.json   outcome of the latest run
```

`<Map>` is the map's top-level content folder, such as `Harbor` for
`/Game/Harbor/Maps/Dock`. When the project holds several maps under that
folder, each is named after the map itself, such as `Maps_Street` for
`/Game/Maps/Street`.

Read scenes with the loader in [`../stereogenbench_io/`](../stereogenbench_io/);
[`../docs/depth_format.md`](../docs/depth_format.md) describes the depth codec.

```python
from stereogenbench_io import SceneReader

reader = SceneReader("output/Street/.../scene_000")
sample = reader.load_frame(camera_index=2, frame_index=40)
sample.rgb, sample.depth.meters, sample.pose
```

To look at a few scenes at once, `../tools/preview_sheet.py` draws the sheets
shown on this page, one row per scene. It needs `Pillow`. From `generation/`:

```bash
python tools/preview_sheet.py /path/to/scene_000 /path/to/scene_001 --output preview.jpg
```

## How the plugin is built

The plugin contains Python only. `install` assembles it from this checkout:
the config layer in `StereoGenRig/`, the engine in
`../script/ue_dataset_engine/`, the postprocess scripts in `../script/`, and
the depth codec in `../tools/` and `../stereogenbench_io/`. Run `install`
again after changing any of them; `doctor` reports an installed copy that
differs from the checkout.

A run renders the maps one at a time in config order, each with the seed plus
its position in the list. The plugin opens a map, traces through a sample of
its static-mesh actors every editor frame, and starts the engine once the
number of hits has held steady for ten frames. A large level answers no trace
in the frame it loads; the 6,700-actor AssetsvilleTown level took about 20
frames. A level without static-mesh actors gets the ten-frame wait alone.

During a run the plugin creates temporary Level Sequences under
`/Game/Cinematics/AutonomousDataset` and deletes them after each scene. The
character landmark lookup recognizes Mixamo and Unreal Mannequin bone names.

## Verified runs

These runs used Unreal Engine 5.5.4 and two projects that hold this plugin
plus content:

- The template project holds the Third Person, Top Down, and First Person
  template maps, a copy of the Third Person map in the same content folder,
  and the Manny and Quinn characters with their animations.
- The release-asset project holds two environments of the released dataset,
  AssetsvilleTown and RestaurantScene, with the Mixamo characters and
  animations of the production project.

| Project | Cameras | Baselines | Resolution | Clip | Scenes |
| --- | --- | --- | --- | --- | --- |
| Release assets | 6 | `pairwise_uniform`, 10 to 200 cm | 1280 x 1280 | 81 frames, 15 fps | 4 over two maps, release spawn points with `trusted = true` |
| Release assets | 6 | `uniform`, 1 to 150 cm | 640 x 640 | 81 frames, 15 fps | 4 over two maps, automatic spawn |
| Template | 6 | `pairwise_uniform`, 10 to 100 cm | 320 x 320 | 81 frames, 15 fps | 8 over four maps, automatic spawn, one scene per map added by a resumed run |
| Template | 4 | `uniform`, 5 to 30 cm | 320 x 320 | 81 frames, 15 fps | 1, automatic spawn |
| Template | 3 | `pairwise_uniform`, 10 to 60 cm | 480 x 270 | 41 frames, 30 fps | 3, configured spawn point |
| Template | 2 | `gaussian` | 320 x 320 | 81 frames, 15 fps | 3, automatic spawn, one trajectory per spawn through `[advanced]` |
| Template | 2 | `gaussian` | 320 x 320 | 81 frames, 15 fps | 2, started from the Python console with points from `spawn_points_block()` |

At 1280 x 1280 a six-camera scene took about two minutes to render and encode
on the test machine. A config that pairs a mesh with an animation on another
skeleton ends with status `failed`, the engine's error message, and exit
code 1.

Every scene loads through `SceneReader`. `tools/check_scene_geometry.py`
reprojects depth with the stored poses and intrinsics, between cameras and
between frames of one camera, and counts the pixels whose depth agrees within
1 percent; occluded surfaces and the moving character count as disagreement.
Per scene, over all camera pairs and five frames:

| Project | Lowest cross-camera agreement | Median cross-time agreement |
| --- | --- | --- |
| Template, 17 scenes | 92.0 to 99.7 percent | 89.7 to 100 percent |
| Release assets, 8 scenes | 76.2 to 95.5 percent | 93.9 to 98.8 percent |

The check also flags clips worth a look. In an earlier RestaurantScene clip
the rig passed a ceiling duct around frame 60; the duct filled five of the six
views and the cross-camera agreement there was 0. Run the check on your own
output from `generation/`:

```bash
python plugin/tools/check_scene_geometry.py /path/to/scene_000 --frames 0 20 40 60 80
```

## Tests

From `generation/`:

```bash
python -m pytest plugin/tests
```
